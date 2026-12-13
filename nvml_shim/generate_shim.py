#!/usr/bin/env python3
"""Generate x86_64 assembly trampolines and dlopen symbol resolver for libnvidia-ml.so.1 shim."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def _find_real_nvml() -> str:
    """Locate the real system ``libnvidia-ml.so.1`` shared library path.

    Returns:
        Filesystem path to the real NVIDIA NVML library.
    """
    env_path = os.environ.get("REAL_NVML")
    if env_path:
        return env_path
    for candidate in (
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib64/libnvidia-ml.so.1",
        "/usr/lib/libnvidia-ml.so.1",
    ):
        resolved = os.path.realpath(candidate)
        if os.path.exists(resolved) and "nvml_shim" not in resolved:
            return resolved
    return "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1"


REAL_NVML = _find_real_nvml()

OVERRIDDEN = {
    "nvmlDeviceGetCount",
    "nvmlDeviceGetCount_v2",
    "nvmlDeviceGetHandleByIndex",
    "nvmlDeviceGetHandleByIndex_v2",
    "nvmlDeviceGetHandleByPciBusId",
    "nvmlDeviceGetHandleByPciBusId_v2",
    "nvmlDeviceGetHandleByUUID",
    "nvmlDeviceGetName",
    "nvmlDeviceGetUUID",
    "nvmlDeviceGetIndex",
    "nvmlDeviceGetPciInfo",
    "nvmlDeviceGetPciInfo_v2",
    "nvmlDeviceGetPciInfo_v3",
    "nvmlDeviceGetMemoryInfo",
    "nvmlDeviceGetMemoryInfo_v2",
    "nvmlDeviceGetUtilizationRates",
    "nvmlDeviceGetPersistenceMode",
    "nvmlDeviceGetComputeMode",
    "nvmlDeviceGetDisplayMode",
    "nvmlDeviceGetDisplayActive",
    "nvmlDeviceGetPerformanceState",
    "nvmlDeviceGetBrand",
    "nvmlDeviceGetComputeRunningProcesses",
    "nvmlDeviceGetComputeRunningProcesses_v2",
    "nvmlDeviceGetComputeRunningProcesses_v3",
    "nvmlDeviceGetGraphicsRunningProcesses",
    "nvmlDeviceGetGraphicsRunningProcesses_v2",
    "nvmlDeviceGetGraphicsRunningProcesses_v3",
    "nvmlDeviceGetMPSComputeRunningProcesses",
    "nvmlDeviceGetMPSComputeRunningProcesses_v2",
    "nvmlDeviceGetMPSComputeRunningProcesses_v3",
    "nvmlDeviceIsMigDeviceHandle",
    "nvmlDeviceGetMaxMigDeviceCount",
    "nvmlDeviceValidateInforom",
    "nvmlInternalGetExportTable",
}


def main() -> None:
    """Generate ``sym_init.c`` and ``trampolines.S`` from symbols exported by ``REAL_NVML``."""
    out = subprocess.check_output(["nm", "-D", "--defined-only", REAL_NVML], text=True)
    symbols: list[str] = []
    seen: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        _addr, sym_type, sym = parts[0], parts[1], parts[2]
        if sym_type not in ("T", "W"):
            continue
        if sym in seen or not sym.isidentifier():
            continue
        seen.add(sym)
        symbols.append(sym)

    out_dir = Path(__file__).resolve().parent

    # 1. sym_init.c: resolves all real_* pointers via dlopen
    c_lines = [
        "#define _GNU_SOURCE",
        "#include <dlfcn.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "",
        f'static const char* REAL_NVML_PATH = "{REAL_NVML}";',
        "static void* g_real_nvml = NULL;",
        "",
    ]
    for sym in symbols:
        vis = '__attribute__((visibility("hidden"))) ' if sym not in OVERRIDDEN else ""
        c_lines.append(f"{vis}void* real_{sym} = NULL;")
    c_lines.extend([
        "",
        "__attribute__((constructor))",
        "static void densor_nvml_shim_init(void) {",
        "    if (g_real_nvml) return;",
        "    g_real_nvml = dlopen(REAL_NVML_PATH, RTLD_LAZY | RTLD_LOCAL);",
        "    if (!g_real_nvml) {",
        '        fprintf(stderr, "densor nvml_shim: failed to dlopen %s: %s\\n", REAL_NVML_PATH, dlerror());',
        "        return;",
        "    }",
    ])
    for sym in symbols:
        c_lines.append(f'    real_{sym} = dlsym(g_real_nvml, "{sym}");')
    c_lines.append("}")
    (out_dir / "sym_init.c").write_text("\n".join(c_lines) + "\n")

    # 2. trampolines.S: forwards all non-overridden symbols, guarding fake handle on nvmlDevice*
    asm_lines = [
        "    .text",
        "",
    ]
    for sym in symbols:
        if sym in OVERRIDDEN:
            continue
        asm_lines.append(f"    .globl {sym}")
        asm_lines.append(f"    .type {sym}, @function")
        asm_lines.append(f"{sym}:")
        if sym.startswith("nvmlDevice"):
            asm_lines.append("    movabsq $0xDEADBEEF0001, %rax")
            asm_lines.append("    cmpq %rax, %rdi")
            asm_lines.append(f"    je .L_unsupported_{sym}")
            asm_lines.append("    cmpq %rax, %rsi")
            asm_lines.append(f"    je .L_unsupported_{sym}")
        asm_lines.append(f"    jmp *real_{sym}(%rip)")
        if sym.startswith("nvmlDevice"):
            asm_lines.append(f".L_unsupported_{sym}:")
            asm_lines.append(f"    leaq .L_str_{sym}(%rip), %rdi")
            asm_lines.append("    jmp densor_tramp_unsup@PLT")
        asm_lines.append(f"    .size {sym}, .-{sym}")
        asm_lines.append("")

    asm_lines.append("    .section .rodata")
    for sym in symbols:
        if sym in OVERRIDDEN:
            continue
        if sym.startswith("nvmlDevice"):
            asm_lines.append(f".L_str_{sym}:")
            asm_lines.append(f'    .asciz "{sym}"')
    asm_lines.append("    .text")
    asm_lines.append("")

    asm_lines.extend([
        ".L_exp_unsup:",
        "    movl $3, %eax",
        "    ret",
        "",
    ])
    max_exp = 320
    for i in range(max_exp):
        asm_lines.append(f"export_tramp_{i}:")
        asm_lines.append("    movabsq $0xDEADBEEF0001, %rax")
        asm_lines.append("    cmpq %rax, %rdi")
        asm_lines.append("    je .L_exp_unsup")
        asm_lines.append("    cmpq %rax, %rsi")
        asm_lines.append("    je .L_exp_unsup")
        asm_lines.append(f"    jmp *densor_export_real_ptrs+{i * 8}(%rip)")

    asm_lines.extend([
        "",
        "    .data",
        "    .align 8",
        "    .globl densor_export_real_ptrs",
        "    .hidden densor_export_real_ptrs",
        "densor_export_real_ptrs:",
        f"    .zero {max_exp * 8}",
        "",
        "    .section .data.rel.ro,\"aw\"",
        "    .align 8",
        "    .globl densor_export_tramp_table",
        "    .hidden densor_export_tramp_table",
        "densor_export_tramp_table:",
    ])
    for i in range(max_exp):
        asm_lines.append(f"    .quad export_tramp_{i}")

    asm_lines.append("")
    asm_lines.append('    .section .note.GNU-stack,"",@progbits')
    (out_dir / "trampolines.S").write_text("\n".join(asm_lines) + "\n")
    logger.info("Generated sym_init.c and trampolines.S for %d NVML symbols (%d overridden)", len(symbols), len(OVERRIDDEN))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()

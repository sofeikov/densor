#!/usr/bin/env python3
"""Diagnose Qwen4-35B-A3B-FP8 metadata/tiny-config and real Qwen checkpoints on densor:0."""

from __future__ import annotations

import gc
import importlib
import json
import platform
import resource
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import torch
import typer

import densor
from densor.cli_utils import run_typer_cli
from densor.enums import StrictMode
from densor.logging_utils import configure_logging, get_logger
from densor.protocol import NAME_BY_DTYPE

logger = get_logger("densor.diagnose_qwen")

app = typer.Typer(
    name="diagnose-qwen",
    help="Audit Qwen4-35B-A3B-FP8 requirements and benchmark/profile real Qwen models on densor:0.",
    add_completion=False,
    rich_markup_mode=None,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _import_optional(module_name: str) -> Any:
    """Dynamically import an optional HuggingFace dependency.

    Args:
        module_name: Dotted Python module name (for example ``"transformers"``).

    Returns:
        Imported module object.

    Raises:
        RuntimeError: If the optional dependency is not installed.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"Optional dependency {module_name!r} is required for Qwen diagnostics. "
            "Install transformers, huggingface_hub, safetensors, and accelerate."
        ) from exc


def _resolve_qwen_moe_repo(preferred_repo: str) -> tuple[str, list[str]]:
    """Verify whether ``preferred_repo`` exists on HuggingFace or list matching Qwen MoE repos.

    Args:
        preferred_repo: Candidate HuggingFace repository ID.

    Returns:
        Tuple of ``(resolved_repo_id, candidate_matches)``.
    """
    hf_hub = _import_optional("huggingface_hub")
    api = hf_hub.HfApi()
    candidates: list[str] = []
    try:
        info = api.model_info(preferred_repo)
        return str(info.id), [str(info.id)]
    except Exception:
        pass

    for query in ("Qwen4-35B", "Qwen3.5-35B", "Qwen3-30B-A3B"):
        try:
            for item in api.list_models(search=query, limit=8):
                candidates.append(str(item.id))
        except Exception:
            continue

    # Prefer official Qwen FP8 / A3B releases if found
    for cand in candidates:
        if cand.startswith("Qwen/") and "FP8" in cand:
            return cand, candidates
    for cand in candidates:
        if cand.startswith("Qwen/"):
            return cand, candidates
    return (candidates[0] if candidates else preferred_repo), candidates


def audit_qwen_moe_metadata(repo_id: str) -> dict[str, Any]:
    """Audit ``config.json``, weight index, tiny-config load, and 50/50 capacity fit.

    Downloads only small metadata JSON files (never multi-GB model weights) and tests
    constructing a 2-layer synthetic config on ``densor:0``.

    Args:
        repo_id: Target Qwen MoE HuggingFace repository ID.

    Returns:
        Structured diagnostic dictionary covering architecture, dtypes, and blockers.
    """
    hf_hub = _import_optional("huggingface_hub")
    transformers = _import_optional("transformers")

    resolved_repo, candidates = _resolve_qwen_moe_repo(repo_id)
    logger.info("Auditing Qwen MoE metadata for %s (requested %s)...", resolved_repo, repo_id)

    cfg_path = Path(hf_hub.hf_hub_download(repo_id=resolved_repo, filename="config.json"))
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    index_summary: dict[str, Any] = {"available": False}
    for idx_name in ("model.safetensors.index.json", "model.safetensors"):
        if idx_name == "model.safetensors.index.json":
            try:
                idx_path = Path(hf_hub.hf_hub_download(repo_id=resolved_repo, filename=idx_name))
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                weight_map = idx_data.get("weight_map", {})
                metadata = idx_data.get("metadata", {})
                shard_files = sorted(set(weight_map.values()))
                ple_keys = [k for k in weight_map if "ple" in k.lower() or "ngram" in k.lower() or "engram" in k.lower()]
                expert_keys = [k for k in weight_map if "expert" in k.lower()]
                index_summary = {
                    "available": True,
                    "total_size_bytes": metadata.get("total_size"),
                    "total_size_gb": round(float(metadata.get("total_size", 0)) / 1e9, 2) if metadata.get("total_size") else None,
                    "num_tensors": len(weight_map),
                    "num_shard_files": len(shard_files),
                    "ple_tensor_count": len(ple_keys),
                    "ple_sample_keys": ple_keys[:5],
                    "expert_tensor_count": len(expert_keys),
                }
                break
            except Exception as exc:
                index_summary = {"available": False, "error": str(exc)}

    quant_cfg = cfg_raw.get("quantization_config", {})
    supported_wire_dtypes = sorted(NAME_BY_DTYPE.values())

    # Compute cluster capacity ceiling under deferred #4 (50/50 dim-0 sharding)
    infos = densor.cluster_info()
    per_worker_caps = [
        {
            "name": w["name"],
            "backend": w["backend"],
            "tier0_bytes": int(w.get("total_vram", 0)),
            "tier1_bytes": int(w.get("tier1_total", 0)),
            "combined_bytes": int(w.get("total_vram", 0)) + int(w.get("tier1_total", 0)),
        }
        for w in infos
    ]
    min_worker_total = min(c["combined_bytes"] for c in per_worker_caps) if per_worker_caps else 0
    max_50_50_pool_gb = (2 * min_worker_total) / 1e9 if len(per_worker_caps) >= 2 else (min_worker_total / 1e9)

    # Test FP8 wire/protocol support explicitly
    fp8_probe: dict[str, Any] = {"torch_has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn")}
    if hasattr(torch, "float8_e4m3fn"):
        fp8_probe["in_protocol"] = torch.float8_e4m3fn in NAME_BY_DTYPE
        try:
            _ = torch.empty((4, 4), dtype=torch.float8_e4m3fn, device="densor:0")
            fp8_probe["densor_alloc_ok"] = True
        except Exception as exc:
            fp8_probe["densor_alloc_ok"] = False
            fp8_probe["densor_alloc_error"] = f"{type(exc).__name__}: {exc}"

    # Inspect unshrunk parameter count on meta device (zero RAM)
    meta_probe: dict[str, Any] = {}
    try:
        full_cfg = transformers.AutoConfig.from_pretrained(resolved_repo, trust_remote_code=True)
        with torch.device("meta"):
            meta_model = transformers.AutoModelForCausalLM.from_config(full_cfg, trust_remote_code=True)
            meta_probe = {
                "ok": True,
                "model_class": type(meta_model).__name__,
                "total_params": sum(p.numel() for p in meta_model.parameters()),
            }
            del meta_model
    except Exception as exc:
        meta_probe = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # Attempt genuinely tiny 4-layer (3x linear_attn + 1x full_attn) instantiation from config
    tiny_probe: dict[str, Any] = {"attempted": True}
    try:
        cfg_obj = transformers.AutoConfig.from_pretrained(resolved_repo, trust_remote_code=True)
        tc = cfg_obj.text_config if hasattr(cfg_obj, "text_config") else cfg_obj
        overrides: dict[str, Any] = {
            "vocab_size": 512,
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "hc_lowrank": 32,
            "ple_embed_dim": 256,
            "ple_layer_ids": [1],
            "ngram_vocab_size_base": 512,
            "split_ngram_parts": 4,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "indexer_budget": 128,
            "indexer_head_dim": 32,
            "tie_word_embeddings": False,
        }
        for attr, val in overrides.items():
            if hasattr(tc, attr):
                setattr(tc, attr, val)
        if hasattr(cfg_obj, "tie_word_embeddings"):
            cfg_obj.tie_word_embeddings = False
        tiny_model = transformers.AutoModelForCausalLM.from_config(
            tc,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        tiny_model.eval()
        param_dtypes = sorted({str(p.dtype) for p in tiny_model.parameters()})
        tiny_probe["cpu_build_ok"] = True
        tiny_probe["tiny_params"] = sum(p.numel() for p in tiny_model.parameters())
        tiny_probe["param_dtypes"] = param_dtypes
        try:
            tiny_model = tiny_model.to("densor:0")
            tiny_probe["to_densor_ok"] = True
            sample_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device="densor:0")
            with torch.no_grad(), densor.strict(StrictMode.WARN), densor.profile(print_summary=False) as prof:
                out = tiny_model(input_ids=sample_ids, use_cache=False)
                _ = out.logits.shape
                densor.synchronize()
            tiny_probe["forward_ok"] = True
            tiny_probe["profile"] = prof.result.to_dict()
        except Exception as exc:
            tiny_probe["forward_ok"] = False
            tiny_probe["densor_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            del tiny_model
            gc.collect()
            densor.empty_cache()
            densor.synchronize()
    except Exception as exc:
        tiny_probe["cpu_build_ok"] = False
        tiny_probe["error"] = f"{type(exc).__name__}: {exc}"

    return {
        "requested_repo": repo_id,
        "resolved_repo": resolved_repo,
        "candidate_matches": candidates,
        "model_type": cfg_raw.get("model_type"),
        "architectures": cfg_raw.get("architectures"),
        "num_hidden_layers": cfg_raw.get("num_hidden_layers") or cfg_raw.get("text_config", {}).get("num_hidden_layers"),
        "hidden_size": cfg_raw.get("hidden_size") or cfg_raw.get("text_config", {}).get("hidden_size"),
        "num_experts": cfg_raw.get("num_experts") or cfg_raw.get("text_config", {}).get("num_experts"),
        "quantization_config": {
            k: v for k, v in quant_cfg.items() if k != "modules_to_not_convert"
        } | {"modules_to_not_convert_count": len(quant_cfg.get("modules_to_not_convert", []))},
        "index_summary": index_summary,
        "supported_wire_dtypes": supported_wire_dtypes,
        "fp8_probe": fp8_probe,
        "meta_probe": meta_probe,
        "cluster_50_50_ceiling_gb": round(max_50_50_pool_gb, 2),
        "per_worker_caps": per_worker_caps,
        "tiny_config_probe": tiny_probe,
    }


def _current_rss_bytes() -> int:
    """Return the controller process's current resident set size in bytes.

    Returns:
        Current RSS in bytes (read from ``/proc/self/status`` on Linux or
        ``resource.getrusage`` on other platforms).
    """
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except Exception:
            pass
    usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return usage if sys.platform == "darwin" else usage * 1024


def _peak_rss_bytes() -> int:
    """Return the controller process's peak resident set size in bytes.

    Returns:
        Peak RSS in bytes (``VmHWM`` on Linux or ``ru_maxrss`` elsewhere).
    """
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        except Exception:
            pass
    usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return usage if sys.platform == "darwin" else usage * 1024


def _run_native_cuda_qwen_subprocess(repo_id: str, prompt: str, max_new_tokens: int) -> dict[str, Any]:
    """Benchmark native ``cuda:0`` Qwen inference in a clean subprocess without ``import densor``.

    Args:
        repo_id: HuggingFace model ID.
        prompt: Prompt text.
        max_new_tokens: Number of greedy tokens to decode.

    Returns:
        Dictionary of native load/prefill/decode timings and generated token IDs.
    """
    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "No local CUDA GPU"}

    code = f"""
import json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained({repo_id!r}, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained({repo_id!r}, dtype=torch.bfloat16, trust_remote_code=True).to("cuda:0")
model.eval()
torch.cuda.synchronize()
load_s = time.perf_counter() - t0
enc = tok({prompt!r}, return_tensors="pt").to("cuda:0")
with torch.no_grad():
    t_p0 = time.perf_counter()
    out = model(input_ids=enc["input_ids"], use_cache=False)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_p0) * 1000.0
    ids = enc["input_ids"]
    gen_ids = []
    t_d0 = time.perf_counter()
    for _ in range({max_new_tokens}):
        logits = model(input_ids=ids, use_cache=False).logits[:, -1, :]
        nxt = logits.argmax(dim=-1, keepdim=True)
        gen_ids.append(int(nxt.item()))
        ids = torch.cat([ids, nxt], dim=1)
    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t_d0) * 1000.0
print(json.dumps({{
    "skipped": False,
    "load_s": round(load_s, 3),
    "prefill_ms": round(prefill_ms, 2),
    "decode_total_ms": round(decode_ms, 2),
    "decode_ms_per_tok": round(decode_ms / max({max_new_tokens}, 1), 2),
    "tok_per_s": round({max_new_tokens} / max(decode_ms / 1000.0, 1e-9), 2),
    "generated_ids": gen_ids,
    "decoded_text": tok.decode(gen_ids),
}}))
"""
    raw = subprocess.check_output([sys.executable, "-c", code], text=True, timeout=300.0)
    return json.loads(raw.strip().splitlines()[-1])


def diagnose_real_checkpoint(
    repo_id: str,
    prompt: str,
    max_new_tokens: int,
    *,
    legacy_cpu_load: bool = False,
    local_files_only: bool = False,
    skip_native_baseline: bool = False,
) -> dict[str, Any]:
    """Load a real Qwen checkpoint directly on ``densor:0`` and profile ops.

    Args:
        repo_id: Pretrained HuggingFace Qwen checkpoint ID.
        prompt: Input prompt string.
        max_new_tokens: Greedy decode step count.
        legacy_cpu_load: Force the legacy CPU-materialize-then-``.to()`` load path.
        local_files_only: Restrict HuggingFace resolution to cached files.
        skip_native_baseline: Skip the native ``cuda:0`` baseline subprocess (useful for
            checkpoints larger than a single GPU's VRAM).

    Returns:
        Structured diagnostic report with timings, controller RSS, ``fallback_ops_map``, and leaks check.
    """
    transformers = _import_optional("transformers")
    logger.info("Diagnosing real pretrained Qwen checkpoint %s...", repo_id)

    densor.connect()
    hf_enabled = densor.enable_hf()

    if skip_native_baseline:
        native_baseline = {"skipped": True, "reason": "disabled by --skip-native-baseline"}
    else:
        native_baseline = _run_native_cuda_qwen_subprocess(repo_id, prompt, max_new_tokens)
    logger.info("Native CUDA baseline: %s", native_baseline)

    tok = transformers.AutoTokenizer.from_pretrained(
        repo_id,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    rss_before = _current_rss_bytes()
    peak_before = _peak_rss_bytes()
    device_map_probe: dict[str, Any] = {}
    cpu_load_s = 0.0
    move_s = 0.0
    direct_ok = False
    direct_error: str | None = None
    model: Any = None

    if legacy_cpu_load:
        t0 = time.perf_counter()
        model = transformers.AutoModelForCausalLM.from_pretrained(
            repo_id,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        model.eval()
        cpu_load_s = time.perf_counter() - t0
        t_move0 = time.perf_counter()
        model = model.to("densor:0")
        densor.synchronize()
        move_s = time.perf_counter() - t_move0
        device_map_probe = {"supported": True, "loader": "legacy_cpu_load"}
    else:
        t0 = time.perf_counter()
        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(
                repo_id,
                device_map="densor:0",
                dtype=torch.bfloat16,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            model.eval()
            densor.synchronize()
            cpu_load_s = time.perf_counter() - t0
            direct_ok = True
            device_map_probe = {
                "supported": True,
                "loader": "hf_auto_device_map_direct",
                "enable_hf": bool(hf_enabled),
                "hf_hook_enabled": densor.is_hf_enabled(),
                "accelerate_patched": densor.is_accelerate_enabled(),
                "controller_rss_before_mib": round(rss_before / (1024 * 1024), 1),
                "controller_rss_after_load_mib": round(_current_rss_bytes() / (1024 * 1024), 1),
                "controller_rss_peak_mib": round(max(peak_before, _peak_rss_bytes()) / (1024 * 1024), 1),
                "load_s": round(cpu_load_s, 3),
            }
        except Exception as exc:
            direct_error = f"{type(exc).__name__}: {exc}"
            if skip_native_baseline:
                device_map_probe = {
                    "supported": False,
                    "enable_hf": bool(hf_enabled),
                    "error": direct_error,
                    "fallback": None,
                }
                logger.error("Direct safetensors load failed (--skip-native-baseline prevents CPU fallback): %s", direct_error)
            else:
                device_map_probe = {
                    "supported": False,
                    "enable_hf": bool(hf_enabled),
                    "error": direct_error,
                    "fallback": "legacy_cpu_load",
                }
                logger.warning("Direct safetensors load failed, falling back to CPU load: %s", direct_error)
                t_fb = time.perf_counter()
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    repo_id,
                    dtype=torch.bfloat16,
                    trust_remote_code=True,
                    local_files_only=local_files_only,
                )
                model.eval()
                cpu_load_s = time.perf_counter() - t_fb
                t_move0 = time.perf_counter()
                model = model.to("densor:0")
                densor.synchronize()
                move_s = time.perf_counter() - t_move0
    logger.info("device_map='densor:0' probe: %s", device_map_probe)

    move_error: str | None = None
    densor_result: dict[str, Any] = {}
    try:
        if model is None:
            raise RuntimeError(direct_error or "Direct checkpoint load failed")
        enc = tok(prompt, return_tensors="pt")
        ids_d = enc["input_ids"].to("densor:0")
        gen_ids: list[int] = []

        with torch.no_grad(), densor.strict(StrictMode.WARN), densor.profile(print_summary=False) as prof_prefill:
            t_p0 = time.perf_counter()
            _ = model(input_ids=ids_d, use_cache=False)
            densor.synchronize()
            prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        with torch.no_grad(), densor.strict(StrictMode.WARN), densor.profile(print_summary=False) as prof_decode:
            t_d0 = time.perf_counter()
            cur_ids = ids_d
            for _ in range(max_new_tokens):
                logits = model(input_ids=cur_ids, use_cache=False).logits[:, -1, :]
                nxt = logits.argmax(dim=-1, keepdim=True)
                gen_ids.append(int(nxt.detach().cpu().item()))
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
            densor.synchronize()
            decode_ms = (time.perf_counter() - t_d0) * 1000.0

        prefill_profile = prof_prefill.result.to_dict()
        decode_profile = prof_decode.result.to_dict()
        densor_result = {
            "ok": True,
            "direct_safetensors": direct_ok,
            "cpu_load_s": round(cpu_load_s, 3),
            "move_to_densor_s": round(move_s, 3),
            "prefill_ms": round(prefill_ms, 2),
            "decode_total_ms": round(decode_ms, 2),
            "decode_ms_per_tok": round(decode_ms / max(max_new_tokens, 1), 2),
            "tok_per_s": round(max_new_tokens / max(decode_ms / 1000.0, 1e-9), 2),
            "generated_ids": gen_ids,
            "decoded_text": tok.decode(gen_ids),
            "token_match_with_native_cuda": (
                gen_ids == native_baseline.get("generated_ids") if not native_baseline.get("skipped") else None
            ),
            "prefill_fallbacks": int(prefill_profile.get("fallback_ops", 0)),
            "decode_fallbacks": int(decode_profile.get("fallback_ops", 0)),
            "total_fallbacks": int(prefill_profile.get("fallback_ops", 0)) + int(decode_profile.get("fallback_ops", 0)),
            "prefill_profile": prefill_profile,
            "decode_profile": decode_profile,
        }
        del cur_ids, ids_d, logits, nxt
    except Exception as exc:
        move_error = f"{type(exc).__name__}: {exc}"
        densor_result = {"ok": False, "error": move_error, "direct_safetensors": direct_ok}
    finally:
        if model is not None:
            del model
        gc.collect()
        densor.empty_cache()
        densor.synchronize()
        time.sleep(0.2)

    after_info = densor.cluster_info()
    leaked = [w for w in after_info if int(w.get("num_shards", 0)) != 0]

    return {
        "repo_id": repo_id,
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "device_map_probe": device_map_probe,
        "direct_load_error": direct_error,
        "native_cuda_baseline": native_baseline,
        "densor_run": densor_result,
        "leaked_workers_after_cleanup": leaked,
    }


@app.command()
def run_diagnosis(
    moe_repo: Annotated[str, typer.Option("--moe-repo", help="Qwen MoE repo to audit via metadata.")] = "Qwen/Qwen4-35B-A3B-FP8",
    checkpoint: Annotated[str, typer.Option("--checkpoint", help="Pretrained Qwen checkpoint to run end-to-end.")] = "Qwen/Qwen2.5-0.5B",
    prompt: Annotated[str, typer.Option("--prompt", help="Prompt text for prefill/decode check.")] = "Hello, distributed GPU world!",
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", help="Tokens to decode greedily.")] = 5,
    skip_moe_audit: Annotated[bool, typer.Option("--skip-moe-audit", help="Skip Qwen MoE metadata/tiny-config probe.")] = False,
    skip_checkpoint: Annotated[bool, typer.Option("--skip-checkpoint", help="Skip real pretrained Qwen checkpoint run.")] = False,
    legacy_cpu_load: Annotated[bool, typer.Option("--legacy-cpu-load", help="Force legacy CPU materialization + .to('densor:0') loading.")] = False,
    skip_native_baseline: Annotated[
        bool,
        typer.Option("--skip-native-baseline", help="Skip native cuda:0 baseline (for checkpoints larger than one GPU)."),
    ] = False,
    local_files_only: Annotated[bool, typer.Option("--local-files-only", help="Use only already-cached HuggingFace files.")] = False,
    json_out: Annotated[Path | None, typer.Option("--json-out", help="Optional path to write JSON report.")] = None,
) -> None:
    """Audit Qwen4-35B-A3B-FP8 blockers and profile a real Qwen checkpoint on ``densor:0``.

    Args:
        moe_repo: Candidate Qwen MoE repository ID for metadata/tiny-config audit.
        checkpoint: Pretrained Qwen checkpoint repository ID for end-to-end execution.
        prompt: Prompt string for inference checks.
        max_new_tokens: Number of greedy decode steps.
        skip_moe_audit: Skip Part A metadata audit when ``True``.
        skip_checkpoint: Skip Part B checkpoint execution when ``True``.
        legacy_cpu_load: Force legacy CPU materialization loading when ``True``.
        skip_native_baseline: Skip the native ``cuda:0`` baseline subprocess when ``True``.
        local_files_only: Restrict HuggingFace resolution to cached files.
        json_out: Optional path to persist JSON diagnostics.
    """
    configure_logging()
    densor.connect()

    report: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    }
    if not skip_moe_audit:
        report["qwen_moe_audit"] = audit_qwen_moe_metadata(moe_repo)
    if not skip_checkpoint:
        report["qwen_checkpoint_run"] = diagnose_real_checkpoint(
            checkpoint,
            prompt,
            max_new_tokens,
            legacy_cpu_load=legacy_cpu_load,
            local_files_only=local_files_only,
            skip_native_baseline=skip_native_baseline,
        )

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved Qwen diagnostic JSON to %s", json_out)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/diagnose_qwen.py``.

    Args:
        argv: Optional sequence of CLI arguments. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success).
    """
    return run_typer_cli(app, argv=argv, prog_name="diagnose-qwen")


if __name__ == "__main__":
    raise SystemExit(main())

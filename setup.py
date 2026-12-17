import os
import platform
import subprocess
import sys

if sys.platform == "darwin" and "ARCHFLAGS" not in os.environ:
    arch = platform.machine()
    if arch in ("arm64", "x86_64"):
        os.environ["ARCHFLAGS"] = f"-arch {arch}"

from setuptools import setup, find_packages

skip_ext_build = os.environ.get("DENSOR_SKIP_EXT_BUILD") == "1"

if skip_ext_build:
    ext_modules = []
    cmdclass = {}
else:
    from torch.utils.cpp_extension import BuildExtension, CppExtension, library_paths

    extra_compile_args = ["-O2", "-std=c++20"]
    if os.environ.get("DENSOR_BUILD_DEBUG") != "1":
        extra_compile_args.append("-g0")
    extra_link_args = []

    if sys.platform == "darwin":
        try:
            sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
            if sdk:
                extra_compile_args.extend(["-isysroot", sdk])
                extra_link_args.extend(["-isysroot", sdk])
        except Exception:
            pass
        for p in library_paths():
            extra_link_args.extend(["-Wl,-rpath", p])

    ext_modules = [
        CppExtension(
            name="densor._C",
            sources=["csrc/densor_backend.cpp"],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        ),
    ]
    if sys.platform != "win32":
        ext_modules.append(
            CppExtension(
                name="densor._net",
                sources=["csrc/densor_net.cpp"],
                extra_compile_args=extra_compile_args,
                extra_link_args=extra_link_args,
            )
        )
    cmdclass = {"build_ext": BuildExtension}

setup(
    name="densor",
    version="0.1.0",
    packages=find_packages(include=["densor*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)

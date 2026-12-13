import subprocess
import sys
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CppExtension, library_paths

extra_compile_args = ["-O2", "-std=c++20"]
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

setup(
    name="densor",
    version="0.1.0",
    packages=find_packages(include=["densor*"]),
    ext_modules=[
        CppExtension(
            name="densor._C",
            sources=["csrc/densor_backend.cpp"],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

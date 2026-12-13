#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

python3 generate_shim.py
gcc -shared -fPIC -O2 -Wall -Wextra -Wno-unused-parameter \
    shim_overrides.c sym_init.c trampolines.S \
    -Wl,-soname,libnvidia-ml.so.1 \
    -Wl,-z,noexecstack \
    -ldl \
    -o libnvidia-ml.so.1

ln -sf libnvidia-ml.so.1 libnvidia-ml.so
chmod +x densor-smi
echo "Built $DIR/libnvidia-ml.so.1"

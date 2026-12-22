#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_HOST="${DENSOR_REMOTE:-}"
if [[ -z "$REMOTE_HOST" ]]; then
    echo "Usage: DENSOR_REMOTE=user@gpu-host $0" >&2
    exit 1
fi
REMOTE_IP="${REMOTE_HOST#*@}"
MAC_PORT="${DENSOR_MAC_PORT:-7702}"
CUDA_PORT="${DENSOR_CUDA_PORT:-7701}"

"$ROOT_DIR/scripts/stop_cluster.sh" >/dev/null 2>&1 || true

mkdir -p "$HOME/.densor"

echo "[1/5] Starting local Mac MPS worker on 127.0.0.1:${MAC_PORT}..."
nohup "$ROOT_DIR/.venv/bin/python" -m densor.worker \
    --host 127.0.0.1 --port "$MAC_PORT" --device mps --name mac-mps \
    </dev/null >/tmp/densor_mac_worker.log 2>&1 &
echo $! > "$HOME/.densor/mac_worker.pid"

echo "[2/5] Starting supervised SSH reverse tunnel (${REMOTE_HOST}:${MAC_PORT} -> Mac:${MAC_PORT})..."
nohup "$ROOT_DIR/.venv/bin/python" -m densor tunnel \
    --remote "$REMOTE_HOST" \
    --reverse "${MAC_PORT}:127.0.0.1:${MAC_PORT}" \
    --worker-name mac-mps \
    --worker-port "$MAC_PORT" \
    --rejoin-host "$REMOTE_IP" \
    --pid-file "$HOME/.densor/tunnel.pid" \
    </dev/null >/tmp/densor_tunnel.log 2>&1 &
sleep 1.0

echo "[3/5] Syncing source files to ${REMOTE_HOST}:~/densor..."
rsync -az \
    --exclude '.venv' \
    --exclude 'build' \
    --exclude '*.so' \
    --exclude '*.so.1' \
    --exclude 'nvml_shim/sym_init.c' \
    --exclude 'nvml_shim/trampolines.S' \
    --exclude '__pycache__' \
    --exclude '.git' \
    "$ROOT_DIR/" "${REMOTE_HOST}:~/densor/"

echo "[4/5] Starting Ubuntu CUDA worker (${CUDA_PORT}) and NVML state updater..."
CUDA_BUDGET_FLAGS=""
if [[ -n "${DENSOR_CUDA_VRAM_BUDGET:-}" ]]; then
    CUDA_BUDGET_FLAGS+=" --vram-budget $(printf '%q' "${DENSOR_CUDA_VRAM_BUDGET}")"
fi
if [[ -n "${DENSOR_CUDA_RAM_BUDGET:-}" ]]; then
    CUDA_BUDGET_FLAGS+=" --ram-budget $(printf '%q' "${DENSOR_CUDA_RAM_BUDGET}")"
fi
if [[ -n "${DENSOR_CUDA_RAM_RESERVE:-}" ]]; then
    CUDA_BUDGET_FLAGS+=" --ram-reserve $(printf '%q' "${DENSOR_CUDA_RAM_RESERVE}")"
fi
CUDA_NVME_DIR="${DENSOR_CUDA_NVME_CACHE_DIR:-${DENSOR_NVME_CACHE_DIR:-}}"
CUDA_NVME_BUDGET="${DENSOR_CUDA_NVME_BUDGET:-${DENSOR_NVME_BUDGET:-}}"
if [[ -n "${CUDA_NVME_DIR}" ]]; then
    CUDA_BUDGET_FLAGS+=" --nvme-cache-dir $(printf '%q' "${CUDA_NVME_DIR}")"
fi
if [[ -n "${CUDA_NVME_BUDGET}" ]]; then
    CUDA_BUDGET_FLAGS+=" --nvme-budget $(printf '%q' "${CUDA_NVME_BUDGET}")"
fi
if [[ -n "${DENSOR_ALLOWED_LOAD_ROOTS:-}" ]]; then
    CUDA_BUDGET_FLAGS+=" --allowed-load-roots $(printf '%q' "${DENSOR_ALLOWED_LOAD_ROOTS}")"
fi
if [[ "${DENSOR_ALLOW_UNRESTRICTED_LOAD_ROOTS:-0}" == "1" ]]; then
    CUDA_BUDGET_FLAGS+=" --allow-unrestricted-load-roots"
fi
REMOTE_AUTH_ENV=""
if [[ -n "${DENSOR_AUTH_TOKEN:-}" ]]; then
    REMOTE_AUTH_ENV="DENSOR_AUTH_TOKEN=$(printf '%q' "${DENSOR_AUTH_TOKEN}") "
fi
ssh "$REMOTE_HOST" "bash -lc '
    cd ~/densor
    mkdir -p ~/.densor
    cat > ~/.densor/cluster.json <<EOF
{\"workers\": [
  {\"name\": \"ubuntu-rtx5070ti\", \"host\": \"127.0.0.1\", \"port\": ${CUDA_PORT}},
  {\"name\": \"mac-mps\", \"host\": \"127.0.0.1\", \"port\": ${MAC_PORT}}
]}
EOF
    ${REMOTE_AUTH_ENV}PYTHONPATH=~/densor nohup ~/densor/.venv/bin/python -m densor.worker \
        --host 0.0.0.0 --port ${CUDA_PORT} --device cuda:0 --name ubuntu-rtx5070ti \
        ${CUDA_BUDGET_FLAGS} \
        </dev/null >/tmp/densor_cuda_worker.log 2>&1 &
    echo \$! > ~/.densor/cuda_worker.pid

    ${REMOTE_AUTH_ENV}PYTHONPATH=~/densor nohup ~/densor/.venv/bin/python ~/densor/nvml_shim/state_updater.py \
        --interval 0.35 --timeout 2.0 </dev/null >/tmp/densor_state_updater.log 2>&1 &
    echo \$! > ~/.densor/state_updater.pid
'"

echo "[5/5] Writing local ~/.densor/cluster.json and verifying cluster..."
cat > "$HOME/.densor/cluster.json" <<EOF
{"workers": [
  {"name": "ubuntu-rtx5070ti", "host": "${REMOTE_IP}", "port": ${CUDA_PORT}},
  {"name": "mac-mps", "host": "127.0.0.1", "port": ${MAC_PORT}}
]}
EOF

for i in $(seq 1 20); do
    if "$ROOT_DIR/.venv/bin/python" -c "import densor; infos = densor.cluster_info(); assert len(infos) == 2" 2>/dev/null; then
        break
    fi
    sleep 0.5
done

"$ROOT_DIR/.venv/bin/python" -c "import densor; densor.print_status()"

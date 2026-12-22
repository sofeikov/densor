#!/usr/bin/env bash
set -euo pipefail

REMOTE_HOST="${DENSOR_REMOTE:-}"
MAC_PORT="${DENSOR_MAC_PORT:-7702}"

if [[ -f "$HOME/.densor/mac_worker.pid" ]]; then
    kill "$(cat "$HOME/.densor/mac_worker.pid")" 2>/dev/null || true
    rm -f "$HOME/.densor/mac_worker.pid"
fi
pkill -f "densor\.worker.*--port ${MAC_PORT}" 2>/dev/null || true
if [[ -f "$HOME/.densor/tunnel.pid" ]]; then
    kill "$(cat "$HOME/.densor/tunnel.pid")" 2>/dev/null || true
    rm -f "$HOME/.densor/tunnel.pid"
fi
pkill -f "densor.*tunnel.*--reverse ${MAC_PORT}:127\.0\.0\.1:${MAC_PORT}" 2>/dev/null || true
pkill -f "ssh .* -R ${MAC_PORT}:127\.0\.0\.1:${MAC_PORT}" 2>/dev/null || true

if [[ -n "$REMOTE_HOST" ]]; then
    ssh -o ConnectTimeout=5 "$REMOTE_HOST" "bash -lc '
        for f in ~/.densor/cuda_worker.pid ~/.densor/state_updater.pid; do
            if [[ -f \"\$f\" ]]; then
                kill \"\$(cat \"\$f\")\" 2>/dev/null || true
                rm -f \"\$f\"
            fi
        done
        pkill -f \"densor\\.worker\" 2>/dev/null || true
        pkill -f \"nvml_shim/state_updater\\.py\" 2>/dev/null || true
    '" 2>/dev/null || true
fi

echo "Densor cluster stopped."

#!/usr/bin/env bash
# FlashMoBA varlen demo 运行入口（Mars GPU，GPU1 + 共享锁口径同 run_all.sh）。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
VENV="${MOBA_VENV:-$HOME/venv-moba}"
TORCH_SP="${MOBA_TORCH_SITE_PACKAGES:-${MOBA_TORCH_VENV:-$HOME/fa-venv}/lib/python3.12/site-packages}"
LOCK_FILE="${MOBA_GPU_LOCK_FILE:-$HOME/.gpu-test.lock}"

if command -v flock >/dev/null 2>&1; then
  exec flock -w "${MOBA_GPU_LOCK_WAIT:-7200}" "$LOCK_FILE" \
    env PYTHONPATH="$HERE:$TORCH_SP" "$VENV/bin/python" "$HERE/demo.py"
else
  exec env PYTHONPATH="$HERE:$TORCH_SP" "$VENV/bin/python" "$HERE/demo.py"
fi
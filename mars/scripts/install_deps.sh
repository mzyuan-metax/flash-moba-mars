#!/usr/bin/env bash
# flash-moba-mars 依赖安装（离线感知）。
#
# 用法：
#   bash mars/scripts/install_deps.sh                 # 默认 wheelhouse 口径
#   WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
#   VENV=/path/to/venv bash mars/scripts/install_deps.sh
#
# 真卡机（air-gapped）：pip install --no-index --find-links <wheelhouse>，
# 不触网；联网环境可去掉 --no-index（脚本自动探测：wheelhouse 存在即离线模式）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$HERE/../requirements.txt"
VENV="${VENV:-$HOME/venv-moba}"
WHEELHOUSE="${WHEELHOUSE:-$HOME/wheelhouse}"

if [ ! -x "$VENV/bin/python" ]; then
  echo "ERROR: test venv not found at $VENV (create it first: see mars/ENV.md)" >&2
  exit 1
fi
if [ ! -f "$REQ" ]; then
  echo "ERROR: requirements file not found at $REQ" >&2
  exit 1
fi

PIP_ARGS=(install -r "$REQ")
if [ -d "$WHEELHOUSE" ]; then
  echo "[install_deps] offline mode: --no-index --find-links $WHEELHOUSE"
  PIP_ARGS+=(--no-index --find-links "$WHEELHOUSE")
else
  echo "[install_deps] wheelhouse not found ($WHEELHOUSE) — online mode"
fi

"$VENV/bin/pip" "${PIP_ARGS[@]}"
echo "[install_deps] done."
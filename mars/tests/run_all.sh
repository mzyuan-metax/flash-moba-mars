#!/usr/bin/env bash
# flash-moba-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh            # full suite (GPU required)
#   MOBA_SMOKE=1 bash mars/tests/run_all.sh   # reduced smoke grid
#
# Environment (all overridable):
#   HPCC_PATH               HTHPCC SDK root (default /opt/hpcc) — exported
#                           before torch import (torch keys hpcc integrations
#                           off it)
#   CUDA_VISIBLE_DEVICES    GPU to use (default 1)
#   MOBA_GPU_LOCK_FILE      GPU lock file (default $HOME/.gpu-test.lock)
#   MOBA_GPU_LOCK_WAIT      flock wait seconds (default 7200)
#   MOBA_VENV               test venv root (default $HOME/venv-moba)
#   MOBA_TORCH_VENV         hpcc-torch venv whose site-packages provides
#                           torch (default $HOME/fa-venv) — appended to
#                           PYTHONPATH automatically when the test venv
#                           cannot import torch on its own
#   MOBA_PYTHON             explicit python interpreter (overrides venv)
#   MOBA_PER_FILE_TIMEOUT   per-test-file timeout seconds (default 5400)
#
# The runner takes the shared GPU lock (flock) around the whole suite so it
# never collides with other GPU work on the shared machine. Re-exec under
# flock preserves all arguments ("$@").
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
LOG_DIR="$HERE/logs"
mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/SUMMARY.txt"
: > "$SUMMARY"

# sanity: relative path self-check (runner must sit in <repo>/mars/tests)
if [ ! -f "$REPO_ROOT/setup.py" ]; then
  echo "ERROR: repo root self-check failed (no setup.py at $REPO_ROOT)" >&2
  exit 2
fi

# --------------------------------------------------------------------------
# GPU lock (re-exec under flock; keeps all args)
# --------------------------------------------------------------------------
LOCK_FILE="${MOBA_GPU_LOCK_FILE:-$HOME/.gpu-test.lock}"
LOCK_WAIT="${MOBA_GPU_LOCK_WAIT:-7200}"
if [ "${MOBA_GPU_LOCKED:-0}" != "1" ]; then
  if command -v flock >/dev/null 2>&1; then
    export MOBA_GPU_LOCKED=1
    echo "[run_all] acquiring GPU lock: $LOCK_FILE (wait ${LOCK_WAIT}s)"
    exec flock -w "$LOCK_WAIT" "$LOCK_FILE" bash "$0" "$@"
  else
    echo "[run_all] WARN: flock not available — running without GPU lock"
  fi
fi

# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONDONTWRITEBYTECODE=1
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"

PY="${MOBA_PYTHON:-}"
if [ -z "$PY" ]; then
  VENV="${MOBA_VENV:-$HOME/venv-moba}"
  if [ -x "$VENV/bin/python" ]; then
    PY="$VENV/bin/python"
  else
    PY="python3"
  fi
fi

# torch site-packages: the test venv is created with --system-site-packages
# from the hpcc-torch venv interpreter, but the hpcc torch wheel lives in the
# torch venv's site-packages — not on sys.path automatically.
if [ -z "${MOBA_TORCH_SITE_PACKAGES:-}" ]; then
  for cand in "${MOBA_TORCH_VENV:-$HOME/fa-venv}"/lib/python3.*/site-packages; do
    if [ -d "$cand" ] && [ -e "$cand/torch" ]; then
      export MOBA_TORCH_SITE_PACKAGES="$cand"
      break
    fi
  done
fi
if [ -n "${MOBA_TORCH_SITE_PACKAGES:-}" ]; then
  export PYTHONPATH="$HERE:$MOBA_TORCH_SITE_PACKAGES${PYTHONPATH:+:$PYTHONPATH}"
else
  export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
fi

# smoke mode reduces the grids
if [ "${MOBA_SMOKE:-0}" = "1" ]; then
  export MOBA_ATTN_SMOKE=1 MOBA_TOPK_SMOKE=1 MOBA_POOL_SMOKE=1 MOBA_EXEC_SMOKE=1
fi

echo "[run_all] repo:      $REPO_ROOT"
echo "[run_all] python:    $PY"
echo "[run_all] HPCC_PATH: $HPCC_PATH"
echo "[run_all] GPU:       CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[run_all] torch sp:  ${MOBA_TORCH_SITE_PACKAGES:-<system>}"
echo "[run_all] logs:      $LOG_DIR"

# GPU idle pre-check (informational; the lock serializes actual access)
if command -v ht-smi >/dev/null 2>&1; then
  echo "[run_all] GPU status:"
  ht-smi 2>/dev/null | tail -14 || true
fi

# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
TESTS=(
  test_00_env.py
  test_10_attn_ops.py
  test_20_topk_ops.py
  test_30_api.py
  test_40_exec_model.py
)
PER_FILE_TIMEOUT="${MOBA_PER_FILE_TIMEOUT:-5400}"

declare -a RESULTS
OVERALL_RC=0
for t in "${TESTS[@]}"; do
  log="$LOG_DIR/${t%.py}.log"
  echo ""
  echo "[run_all] === $t (timeout ${PER_FILE_TIMEOUT}s) ==="
  timeout "$PER_FILE_TIMEOUT" "$PY" -m pytest "$HERE/$t" \
    -q --tb=short -p no:cacheprovider --color=no > "$log" 2>&1
  rc=$?
  line="$(grep -E '^[0-9]+ (passed|failed)|passed|failed|error' "$log" | tail -1)"
  [ -z "$line" ] && line="(no summary line; rc=$rc)"
  echo "[run_all] $t -> rc=$rc | $line"
  echo "$t | rc=$rc | $line" >> "$SUMMARY"
  RESULTS+=("$t: rc=$rc")
  if [ $rc -ne 0 ]; then
    OVERALL_RC=1
    echo "[run_all] --- tail of $log ---"
    tail -25 "$log"
  fi
done

echo ""
echo "[run_all] ===== SUMMARY ====="
for r in "${RESULTS[@]}"; do echo "  $r"; done
if [ $OVERALL_RC -eq 0 ]; then
  echo "[run_all] ALL TEST FILES PASSED"
else
  echo "[run_all] FAILURES PRESENT — see $LOG_DIR"
fi
exit $OVERALL_RC
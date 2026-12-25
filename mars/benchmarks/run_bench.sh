#!/usr/bin/env bash
# flash-moba-mars 性能基准一键运行（Mars GPU）。
#
# 两部分（各自 venv，见 mars/ENV.md）：
#   1. MoBA 块稀疏注意力（bench_moba_perf.py，测试 venv）——稀疏/稠密同 kernel 对照；
#   2. HCFLASH 稠密基线（bench_hcflash_baseline.py，fa3 venv）——SDK 同口径第一基线。
#
# 用法：
#   bash mars/benchmarks/run_bench.sh            # 全网格
#   MOBA_BENCH_QUICK=1 bash mars/benchmarks/run_bench.sh   # 缩减网格
#
# 结果原始数据落 mars/benchmarks/results/（入库）；GPU 锁同测试口径。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS="$HERE/results"
mkdir -p "$RESULTS"
STAMP="$(date +%Y%m%d-%H%M%S)"

VENV_MOBA="${MOBA_VENV:-$HOME/venv-moba}"
VENV_FA3="${MOBA_FA3_VENV:-$HOME/venv-fa3-hcflash}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
QUICK=""
[ "${MOBA_BENCH_QUICK:-0}" = "1" ] && QUICK="--quick"

LOCK_FILE="${MOBA_GPU_LOCK_FILE:-$HOME/.gpu-test.lock}"
run_locked() {
  if command -v flock >/dev/null 2>&1 && [ -e "$LOCK_FILE" -o -w "$(dirname "$LOCK_FILE")" ]; then
    flock -w "${MOBA_GPU_LOCK_WAIT:-7200}" "$LOCK_FILE" bash -c "$1"
  else
    bash -c "$1"
  fi
}

echo "[bench] GPU status:"
ht-smi 2>/dev/null | tail -14 || true

echo ""
echo "[bench] 1/2 MoBA sparse attention benchmark ($VENV_MOBA)"
run_locked "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES HPCC_PATH=$HPCC_PATH \
  PYTHONPATH=$HERE/../tests ${VENV_MOBA}/bin/python ${HERE}/bench_moba_perf.py $QUICK \
  --out ${RESULTS}/moba-sparse-${STAMP}.txt" \
  2>&1 | tee "${RESULTS}/moba-sparse-${STAMP}.log"

echo ""
echo "[bench] 2/2 HCFLASH dense baseline ($VENV_FA3)"
# NOTE: --fwd-only — the SDK HCFLASH backward kernel traps (ATU fault in
# flash_bwd_dot_do_o_kernel) at these shapes on this SDK build; the forward
# baseline is recorded, the backward baseline is documented as an SDK-side
# limitation in mars/PERF.md (do not retry bwd here without an SDK fix).
if [ -x "${VENV_FA3}/bin/python" ]; then
  run_locked "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES HPCC_PATH=$HPCC_PATH \
    ${VENV_FA3}/bin/python ${HERE}/bench_hcflash_baseline.py $QUICK --fwd-only \
    --out ${RESULTS}/hcflash-dense-${STAMP}.txt" \
    2>&1 | tee "${RESULTS}/hcflash-dense-${STAMP}.log"
else
  echo "[bench] SKIP: fa3 venv not found at $VENV_FA3 (HCFLASH baseline)"
fi

echo ""
echo "[bench] results in $RESULTS (moba-sparse-${STAMP}.*, hcflash-dense-${STAMP}.*)"
"""MoBA block-sparse attention performance benchmark (Mars GPU).

Measures forward/backward latency and effective TFLOPS of the MoBA sparse
attention kernels across a shape grid, plus the dense (topk = all blocks)
reference of the same kernels to quantify the block-sparse gain.

Run inside the test venv (see mars/ENV.md):

    CUDA_VISIBLE_DEVICES=1 ~/venv-moba/bin/python mars/benchmarks/bench_moba_perf.py

Output: table on stdout; optional --out FILE writes the raw results.
TFLOPS convention (FA2-style): fwd = 4*B*S^2*H*D (QK^T + P@V), causal halves
it; bwd = 2.5x fwd; sparse configs multiply by the selected-block density.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "tests"))
import env_common  # noqa: F401,E402  (HPCC_PATH before torch)  # noqa: E402

import torch  # noqa: E402
from flash_moba import flash_moba_attn_varlen_func, flash_topk_varlen_func  # noqa: E402
from flash_moba.flash_moba_interface import decide_lg_block_m  # noqa: E402

DEVICE = "cuda"
CHUNK = 64


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    ts = sorted(starts[i].elapsed_time(ends[i]) for i in range(iters))
    return ts[len(ts) // 2]  # median ms


def make_inputs(batch, seqlen, nheads, d, dtype):
    torch.manual_seed(0)
    q = torch.randn(batch * seqlen, nheads, d, device=DEVICE, dtype=dtype,
                    requires_grad=True)
    k = torch.randn(batch * seqlen, nheads, d, device=DEVICE, dtype=dtype,
                    requires_grad=True)
    v = torch.randn(batch * seqlen, nheads, d, device=DEVICE, dtype=dtype,
                    requires_grad=True)
    cu = torch.arange(0, (batch + 1) * seqlen, seqlen, device=DEVICE,
                      dtype=torch.int32)
    return q, k, v, cu


def run_config(batch, seqlen, nheads, d, dtype, causal, topk):
    q, k, v, cu = make_inputs(batch, seqlen, nheads, d, dtype)
    col_offsets, col_nnz, indices = flash_topk_varlen_func(
        q, k, cu, cu, seqlen, seqlen, topk, CHUNK, causal=causal)
    lg_block_m = decide_lg_block_m(topk, CHUNK, seqlen, causal)
    n_blocks = (seqlen + CHUNK - 1) // CHUNK
    density = min(1.0, topk / n_blocks)
    if causal:
        density *= 0.5  # causal ~ half the blocks on average

    def fwd():
        return flash_moba_attn_varlen_func(
            q, k, v, cu, cu, seqlen, seqlen, col_offsets, col_nnz, indices,
            lg_block_m, CHUNK, 0.0, causal=causal)

    out = fwd()
    g = torch.randn_like(out)

    def fwd_bwd():
        grads = torch.autograd.grad(out, (q, k, v), g, retain_graph=True)
        return grads

    t_fwd = bench(fwd)
    t_fwd_bwd = bench(fwd_bwd)
    t_bwd = t_fwd_bwd - t_fwd

    flops_fwd = 4 * batch * seqlen * seqlen * nheads * d * (0.5 if causal else 1.0)
    flops_bwd = 2.5 * flops_fwd
    tflops_fwd = flops_fwd * density / (t_fwd / 1e3) / 1e12
    tflops_bwd = flops_bwd * density / (t_bwd / 1e3) / 1e12
    return {
        "seqlen": seqlen, "d": d, "dtype": str(dtype).split(".")[-1],
        "causal": causal, "topk": topk, "density": round(density, 4),
        "fwd_ms": round(t_fwd, 3), "bwd_ms": round(t_bwd, 3),
        "fwd_tflops": round(tflops_fwd, 2), "bwd_tflops": round(tflops_bwd, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="write raw results to FILE")
    ap.add_argument("--quick", action="store_true", help="reduced grid")
    args = ap.parse_args()

    env_common.require_cuda()
    print("device: Mars GPU")  # redacted: device model generalized per repo redline
    print(f"torch: {torch.__version__}")
    print(f"batch=2 chunk={CHUNK} warmup=5 iters=20 (median)")
    print()

    dtypes = [torch.float16] if args.quick else [torch.float16, torch.bfloat16]
    dims = [128] if args.quick else [64, 128]
    seqlens = [2048] if args.quick else [1024, 2048, 4096]
    topks = [4] if args.quick else [4, 8]

    rows = []
    header = (f"{'seqlen':>7} {'d':>4} {'dtype':>6} {'causal':>6} {'topk':>4} "
              f"{'density':>8} {'fwd_ms':>9} {'bwd_ms':>9} {'fwd_TF':>8} {'bwd_TF':>8}")
    print(header)
    print("-" * len(header))
    for seqlen in seqlens:
        for d in dims:
            nheads = 1024 // d
            for dtype in dtypes:
                for causal in (True, False):
                    for topk in topks:
                        r = run_config(2, seqlen, nheads, d, dtype, causal, topk)
                        rows.append(r)
                        print(f"{r['seqlen']:>7} {r['d']:>4} {r['dtype']:>6} "
                              f"{str(r['causal']):>6} {r['topk']:>4} "
                              f"{r['density']:>8} {r['fwd_ms']:>9} {r['bwd_ms']:>9} "
                              f"{r['fwd_tflops']:>8} {r['bwd_tflops']:>8}")

    # dense reference of the same kernels (topk = all blocks) — sparsity gain
    print()
    print("dense reference (topk = all blocks, same kernels):")
    print(header)
    dense_rows = []
    for seqlen in seqlens:
        for d in dims:
            nheads = 1024 // d
            for dtype in dtypes:
                for causal in (True, False):
                    n_blocks = (seqlen + CHUNK - 1) // CHUNK
                    r = run_config(2, seqlen, nheads, d, dtype, causal, n_blocks)
                    dense_rows.append(r)
                    print(f"{r['seqlen']:>7} {r['d']:>4} {r['dtype']:>6} "
                          f"{str(r['causal']):>6} {r['topk']:>4} "
                          f"{r['density']:>8} {r['fwd_ms']:>9} {r['bwd_ms']:>9} "
                          f"{r['fwd_tflops']:>8} {r['bwd_tflops']:>8}")

    if args.out:
        with open(args.out, "w") as f:
            f.write("## sparse\n")
            for r in rows:
                f.write(repr(r) + "\n")
            f.write("## dense\n")
            for r in dense_rows:
                f.write(repr(r) + "\n")
        print(f"\nraw results written to {args.out}")


if __name__ == "__main__":
    main()
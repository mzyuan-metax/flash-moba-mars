"""SDK same-caliber baseline: HCFLASH dense attention (Mars GPU).

First baseline reference per mars-hpcc-github §6A.15: the Mars SDK native
attention library (HCFLASH via libhcFlashAttn.so, reached through the
flash_attn_3 ctypes binding) measured at the SAME shapes / dtype / causal as
the MoBA sparse benchmark — dense attention on Mars is the platform's own
reference point for the block-sparse library.

Run inside the fa3 venv (HCFLASH binding):

    CUDA_VISIBLE_DEVICES=1 ~/venv-fa3-hcflash/bin/python \
        mars/benchmarks/bench_hcflash_baseline.py

Output: table on stdout; optional --out FILE writes the raw results.
TFLOPS convention identical to bench_moba_perf.py (fwd = 4*B*S^2*H*D,
causal halves; bwd = 2.5x fwd).
"""

import argparse
import os
import sys

import torch
from flash_attn_3 import flash_attn_varlen_func

DEVICE = "cuda"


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
    return ts[len(ts) // 2]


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


def run_config(batch, seqlen, nheads, d, dtype, causal, fwd_only=False):
    q, k, v, cu = make_inputs(batch, seqlen, nheads, d, dtype)

    def fwd():
        return flash_attn_varlen_func(
            q, k, v, cu, cu, seqlen, seqlen, causal=causal)

    out = fwd()
    t_fwd = bench(fwd)

    flops_fwd = 4 * batch * seqlen * seqlen * nheads * d * (0.5 if causal else 1.0)
    row = {
        "seqlen": seqlen, "d": d, "dtype": str(dtype).split(".")[-1],
        "causal": causal,
        "fwd_ms": round(t_fwd, 3),
        "fwd_tflops": round(flops_fwd / (t_fwd / 1e3) / 1e12, 2),
    }
    if fwd_only:
        row["bwd_ms"] = None
        row["bwd_tflops"] = None
        return row

    g = torch.randn_like(out)

    def fwd_bwd():
        return torch.autograd.grad(out, (q, k, v), g, retain_graph=True)

    t_fwd_bwd = bench(fwd_bwd)
    t_bwd = t_fwd_bwd - t_fwd
    flops_bwd = 2.5 * flops_fwd
    row["bwd_ms"] = round(t_bwd, 3)
    row["bwd_tflops"] = round(flops_bwd / (t_bwd / 1e3) / 1e12, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="write raw results to FILE")
    ap.add_argument("--quick", action="store_true", help="reduced grid")
    ap.add_argument("--fwd-only", action="store_true", help=(
        "forward only — the SDK HCFLASH backward kernel traps (ATU fault in "
        "flash_bwd_dot_do_o_kernel) at these shapes on this SDK; record the "
        "forward baseline only"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA not available"
    print("device: Mars GPU")  # redacted: device model generalized per repo redline
    print(f"torch: {torch.__version__}")
    import flash_attn_3
    print(f"flash_attn_3 (HCFLASH binding): {getattr(flash_attn_3, '__version__', '?')}")
    mode = "FORWARD ONLY (bwd: SDK kernel traps, see --fwd-only)" if args.fwd_only \
        else "batch=2 warmup=5 iters=20 (median), DENSE attention"
    print(mode)
    print()

    dtypes = [torch.float16] if args.quick else [torch.float16, torch.bfloat16]
    dims = [128] if args.quick else [64, 128]
    seqlens = [2048] if args.quick else [1024, 2048, 4096]

    header = (f"{'seqlen':>7} {'d':>4} {'dtype':>6} {'causal':>6} "
              f"{'fwd_ms':>9} {'bwd_ms':>9} {'fwd_TF':>8} {'bwd_TF':>8}")
    print(header)
    print("-" * len(header))
    rows = []
    for seqlen in seqlens:
        for d in dims:
            nheads = 1024 // d
            for dtype in dtypes:
                for causal in (True, False):
                    r = run_config(2, seqlen, nheads, d, dtype, causal,
                                   fwd_only=args.fwd_only)
                    rows.append(r)
                    bwd_ms = r["bwd_ms"] if r["bwd_ms"] is not None else "-"
                    bwd_tf = r["bwd_tflops"] if r["bwd_tflops"] is not None else "-"
                    print(f"{r['seqlen']:>7} {r['d']:>4} {r['dtype']:>6} "
                          f"{str(r['causal']):>6} {r['fwd_ms']:>9} {str(bwd_ms):>9} "
                          f"{r['fwd_tflops']:>8} {str(bwd_tf):>8}")

    if args.out:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(repr(r) + "\n")
        print(f"\nraw results written to {args.out}")


if __name__ == "__main__":
    main()
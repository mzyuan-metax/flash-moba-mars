"""Probe 2: (a) hdim boundary for bwd dQ correctness; (b) CSR col_offsets
layout dump; (c) softmax_scale None vs 0.0 in raw vs public path.
Diagnostic only — not part of the gate suite.
"""
import env_common  # noqa: F401

import math

import torch
from flash_moba import flash_moba_attn_varlen_func, flash_topk_varlen_func
from flash_moba.moba_test_utils import (
    attention_moba_sparse_ref,
    generate_moba_params_from_sparse_mask,
    generate_moba_sparse_mask_topk,
    prepare_moba_ref_mask,
)

DEVICE = "cuda"
LG_BLOCK_N = 64


def attn_case(d, causal=False, batch=2, nheads=4, seqlen_q=256, seqlen_k=512):
    torch.random.manual_seed(0)
    q = torch.randn(batch, seqlen_q, nheads, d, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    k = torch.randn(batch, seqlen_k, nheads, d, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    v = torch.randn(batch, seqlen_k, nheads, d, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    from flash_moba.moba_test_utils import generate_qkv, generate_random_padding_mask
    qm = generate_random_padding_mask(seqlen_q, batch, DEVICE, mode="random")
    km = generate_random_padding_mask(seqlen_k, batch, DEVICE, mode="random")
    (q_u, k_u, v_u, cu_q, cu_k, msq, msk, q_p, k_p, v_p,
     out_pad, dq_pad, dk_pad) = generate_qkv(q, k, v, qm, km, kvpacked=False)
    mask = generate_moba_sparse_mask_topk(cu_q, cu_k, msq, msk, LG_BLOCK_N, nheads,
                                          top_k=4, causal=causal)
    co, cn, ri = generate_moba_params_from_sparse_mask(mask, cu_q, cu_k, LG_BLOCK_N, msk)
    mask_ref = prepare_moba_ref_mask(mask, LG_BLOCK_N, seqlen_q, seqlen_k)
    out_u = flash_moba_attn_varlen_func(
        q_u, k_u, v_u, cu_q, cu_k, msq, msk, co, cn, ri, 128, LG_BLOCK_N, 0.0,
        causal=causal)
    out = out_pad(out_u)
    out_ref, _ = attention_moba_sparse_ref(q, k, v, mask_ref, LG_BLOCK_N, qm, km,
                                           None, 0.0, None, causal=causal)
    from flash_moba.bert_padding import unpad_input
    g_p = torch.randn_like(out)                       # padded domain
    g_u, _, _, _, _ = unpad_input(g_p, qm)            # kernel domain (same order)
    dq, dk, dv = torch.autograd.grad(out_u, (q_u, k_u, v_u), g_u)
    dq_r, dk_r, dv_r = torch.autograd.grad(out_ref, (q, k, v), g_p)
    dq, dk, dv = dq_pad(dq), dk_pad(dk), dk_pad(dv)  # kernel grads -> padded
    return {
        "fwd": (out - out_ref).abs().max().item(),
        "dQ": (dq - dq_r).abs().max().item(),
        "dK": (dk - dk_r).abs().max().item(),
        "dV": (dv - dv_r).abs().max().item(),
    }


if __name__ == "__main__":
    env_common.require_cuda()
    print("=== (a) hdim boundary (fwd/bwd maxdiff vs fp32 sparse ref) ===")
    for d in [128, 160, 192, 224, 256]:
        for causal in (False, True):
            m = attn_case(d, causal)
            print(f"  d={d} causal={causal}: fwd={m['fwd']:.5f} dQ={m['dQ']:.5f} "
                  f"dK={m['dK']:.5f} dV={m['dV']:.5f}")

    print("=== (b) CSR col_offsets layout dump (batch=2 heads=4 seqlen=256 "
          "chunk=32 topk=4) ===")
    torch.manual_seed(0)
    q = torch.randn(512, 4, 64, device=DEVICE, dtype=torch.float16)
    k = torch.randn(512, 4, 64, device=DEVICE, dtype=torch.float16)
    cu = torch.tensor([0, 256, 512], device=DEVICE, dtype=torch.int32)
    co, cn, idx = flash_topk_varlen_func(q, k, cu, cu, 256, 256, 4, 32, causal=False)
    print("  col_offsets shape:", tuple(co.shape), "dtype:", co.dtype)
    print("  col_offsets[0,0]:", co[0, 0].tolist())
    print("  col_offsets[0,1]:", co[0, 1].tolist())
    print("  col_offsets[1,0]:", co[1, 0].tolist())
    print("  col_nnz[0,0]:", cn[0, 0].tolist())
    print("  col_nnz sum:", int(cn.sum()), "indices numel:", idx.numel())
    print("  indices[:16]:", idx[:16].tolist())

    print("=== (c) softmax_scale None vs 0.0 (raw vs public) ===")
    torch.manual_seed(0)
    q = torch.randn(256, 4, 64, device=DEVICE, dtype=torch.float16)
    k = torch.randn(256, 4, 64, device=DEVICE, dtype=torch.float16)
    v = torch.randn(256, 4, 64, device=DEVICE, dtype=torch.float16)
    cu = torch.tensor([0, 256], device=DEVICE, dtype=torch.int32)
    import flash_moba_cuda
    co2 = torch.zeros(1, 4, 4, dtype=torch.int64, device=DEVICE)
    cn2 = torch.full((1, 4, 4), 256, dtype=torch.int32, device=DEVICE)
    ri2 = torch.arange(256, dtype=torch.int32, device=DEVICE).repeat(16)
    off = torch.arange(16, dtype=torch.int64, device=DEVICE) * 256
    co2 = off.view(1, 4, 4)
    out_pub = flash_moba_attn_varlen_func(
        q, k, v, cu, cu, 256, 256, co2, cn2, ri2, 128, 64, 0.0, causal=False)
    out_raw0, _, _, _ = flash_moba_cuda.moba_varlen_fwd(
        q, k, v, None, co2, cn2, ri2, cu, cu, None, None, None,
        256, 256, 0.0, 0.0, False, False, 0.0, False, 128, 64, None)
    out_raw_def, _, _, _ = flash_moba_cuda.moba_varlen_fwd(
        q, k, v, None, co2, cn2, ri2, cu, cu, None, None, None,
        256, 256, 0.0, 1.0 / 8.0, False, False, 0.0, False, 128, 64, None)
    print("  pub == raw(scale=0.0):", torch.equal(out_pub, out_raw0))
    print("  pub == raw(scale=1/sqrt(d)):", torch.equal(out_pub, out_raw_def))
    print("  raw0 == rawdef:", torch.equal(out_raw0, out_raw_def))
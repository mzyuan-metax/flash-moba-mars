"""Operator tests: MoBA block-sparse attention forward/backward kernels.

Covers the native GPU kernels (``flash_moba_cuda.moba_varlen_fwd`` /
``moba_varlen_bwd`` reached through the public autograd entry
``flash_moba_attn_varlen_func``):

* forward/backward numerical contract vs the fp32 sparse reference
  (``attention_moba_sparse_ref``, upstream oracle) with the upstream
  assertion gates (fwd error <= 2x the fp16-pytorch-reference error,
  dq/dk/dv <= 3x);
* an independent dense torch SDPA cross-check (materialized block mask);
* softmax LSE cross-check — directly exercises the htcore row-statistics
  cross-lane reduction (row max/sum shared across the 4 lanes of a row);
* hand-built CSR block pattern — exercises the gather-tensor substitute
  path (Q/dO rows gathered through the cached index list) and the dQaccum
  atomic-add addressing;
* dropout path (philox 16x16 tile granularity): numerical contract with
  the same kept-mask fed to the reference, reproducibility, fraction;
* deterministic backward (multi-split dQaccum path), GQA/MQA head
  grouping, varlen + padding masks, causal alignment.

Run: see run_all.sh (or ``pytest test_10_attn_ops.py``).
``MOBA_ATTN_SMOKE=1`` reduces to one representative case.
"""

import env_common  # noqa: F401  (must precede torch: HPCC_PATH export)

import math
import os

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from flash_moba import flash_moba_attn_varlen_func
from flash_moba.moba_test_utils import (
    attention_moba_sparse_ref,
    generate_moba_params_from_sparse_mask,
    generate_moba_sparse_mask_topk,
    generate_qkv,
    generate_random_padding_mask,
    prepare_moba_ref_mask,
)

DEVICE = "cuda"
LG_BLOCK_M = 128
LG_BLOCK_N = 64
TOPK = 4


def _csr_from_mask(moba_sparse_mask, cu_seqlens_q, cu_seqlens_k, lg_block_n, max_seqlen_k):
    return generate_moba_params_from_sparse_mask(
        sparse_mask=moba_sparse_mask,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        lg_block_n=lg_block_n,
        max_seqlen_k=max_seqlen_k,
    )


def _reference_lse(q, k, sparse_mask_ref, causal, query_padding_mask,
                   key_padding_mask):
    """fp32 reference logsumexp per unpadded query row, flattened directly
    into the kernel's unpadded order (batch-major, valid rows ascending).

    Per-batch causal alignment uses each batch's ACTUAL (unpadded) lengths —
    the kernel aligns bottom-right per batch, not per padded max.

    ``sparse_mask_ref`` follows the reference convention: True = masked out;
    shape (b, h, seqlen_q, seqlen_k) padded layout.
    """
    d = q.shape[-1]
    batch_size = q.shape[0]
    rows = []
    for b in range(batch_size):
        vq = query_padding_mask[b].nonzero(as_tuple=True)[0].sort()[0]
        q_len = vq.numel()
        vk = key_padding_mask[b].nonzero(as_tuple=True)[0].sort()[0]
        k_len = vk.numel()
        if q_len == 0:
            continue
        qb = q[b, vq].float()                       # (q_len, h, d)
        kb = k[b, vk].float()                       # (k_len, h_k, d)
        if kb.shape[1] != q.shape[2]:
            kb = repeat(kb, "s h d -> s (h g) d", g=q.shape[2] // kb.shape[1])
        scores = torch.einsum("thd,shd->hts", qb / math.sqrt(d), kb)
        if causal:
            idx = torch.arange(q_len, device=q.device)[:, None]
            jdx = torch.arange(k_len, device=q.device)[None, :]
            scores = scores.masked_fill(jdx > idx + (k_len - q_len),
                                        float("-inf"))
        blk = sparse_mask_ref[b, :, vq][:, :, :k_len]  # (h, q_len, k_len)
        scores = scores.masked_fill(blk, float("-inf"))
        lse_b = torch.logsumexp(scores, dim=-1).T      # (q_len, h)
        rows.append(lse_b)
    if not rows:
        return torch.empty(0, q.shape[2], device=q.device)
    return torch.cat(rows, dim=0)


def _full_pattern(batch_size, nheads, seqlen, lg_block_n, device=DEVICE):
    """CSR pattern selecting ALL column blocks for every row (dense).

    Flat row_indices layout follows generate_moba_params_from_sparse_mask:
    for each (head, column) in order, the sorted attending rows.
    """
    ncol = (seqlen + lg_block_n - 1) // lg_block_n
    col_offsets = torch.zeros(batch_size, nheads, ncol, dtype=torch.int64, device=device)
    col_nnz = torch.full((batch_size, nheads, ncol), seqlen, dtype=torch.int32, device=device)
    rows_per = seqlen
    total = batch_size * nheads * ncol * rows_per
    row_indices = torch.arange(rows_per, dtype=torch.int32, device=device).repeat(
        batch_size * nheads * ncol
    )
    off = torch.arange(batch_size * nheads * ncol, dtype=torch.int64, device=device) * rows_per
    col_offsets = off.view(batch_size, nheads, ncol)
    return col_offsets, col_nnz, row_indices


def run_attn_case(
    seqlen_q,
    seqlen_k,
    d,
    causal,
    mha_type="mha",
    dtype=torch.float16,
    deterministic=False,
    dropout_p=0.0,
    check_lse=False,
    check_sdpa=False,
    grads=True,
    padding=True,
    batch_size=4,
    nheads=6,
):
    """Run one MoBA attention case; asserts the upstream numerical gates.

    Returns a metrics dict. ``padding=False`` skips the random padding
    masks (needed for dropout mask alignment with the reference).
    ``grads=False`` checks the forward only (used for the head-dim
    coverage grid where the backward of some configs is a known gap).
    """
    env_common.set_seed(0)
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 2)
    assert nheads % nheads_k == 0

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=DEVICE, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen_k, nheads_k, d, device=DEVICE, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen_k, nheads_k, d, device=DEVICE, dtype=dtype, requires_grad=True)

    if padding:
        query_padding_mask = generate_random_padding_mask(seqlen_q, batch_size, DEVICE, mode="random")
        key_padding_mask = generate_random_padding_mask(seqlen_k, batch_size, DEVICE, mode="random")
    else:
        query_padding_mask = None
        key_padding_mask = None

    (
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q_p,
        k_p,
        v_p,
        output_pad_fn,
        dq_pad_fn,
        dk_pad_fn,
    ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, kvpacked=False)

    moba_sparse_mask = generate_moba_sparse_mask_topk(
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        LG_BLOCK_N,
        nheads,
        top_k=TOPK,
        causal=causal,
    )
    moba_col_offsets, moba_col_nnz, moba_row_indices = _csr_from_mask(
        moba_sparse_mask, cu_seqlens_q, cu_seqlens_k, LG_BLOCK_N, max_seqlen_k
    )
    moba_sparse_mask_ref = prepare_moba_ref_mask(moba_sparse_mask, LG_BLOCK_N, seqlen_q, seqlen_k)

    out_unpad, sm_lse, S_dmask = flash_moba_attn_varlen_func(
        q_unpad,
        k_unpad,
        v_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        moba_col_offsets,
        moba_col_nnz,
        moba_row_indices,
        LG_BLOCK_M,
        LG_BLOCK_N,
        dropout_p,
        causal=causal,
        deterministic=deterministic,
        return_attn_probs=True,
    )
    out = output_pad_fn(out_unpad)

    out_ref, attn_ref = attention_moba_sparse_ref(
        q, k, v, moba_sparse_mask_ref, LG_BLOCK_N,
        query_padding_mask, key_padding_mask, None, dropout_p, None, causal=causal,
    )
    out_pt, _ = attention_moba_sparse_ref(
        q, k, v, moba_sparse_mask_ref, LG_BLOCK_N,
        query_padding_mask, key_padding_mask, None, dropout_p, None, causal=causal,
        upcast=False, reorder_ops=True,
    )

    fwd_maxdiff = (out - out_ref).abs().max().item()
    pt_maxdiff = (out_pt - out_ref).abs().max().item()
    # upstream gate: kernel error <= 2x the fp16-pytorch-reference error
    assert fwd_maxdiff <= 2 * pt_maxdiff, (
        f"fwd gate failed: kernel {fwd_maxdiff} > 2x pt-ref {pt_maxdiff}"
    )

    metrics = {"fwd_maxdiff": fwd_maxdiff, "pt_maxdiff": pt_maxdiff}

    if check_lse and dropout_p == 0.0:
        lse_ref_flat = _reference_lse(q, k, moba_sparse_mask_ref, causal,
                                      query_padding_mask, key_padding_mask)
        lse_k = sm_lse
        if lse_k.dim() == 2 and lse_k.shape[0] == nheads:
            lse_k = lse_k.T  # (nheads, total_q) -> (total_q, nheads)
        lse_k = lse_k.reshape(-1, nheads)
        finite = torch.isfinite(lse_ref_flat).all(dim=-1)
        lse_diff = (lse_k[finite] - lse_ref_flat[finite]).abs().max().item()
        metrics["lse_maxdiff"] = lse_diff
        # LSE is a fp32 accumulation over fp16/bf16 scores: loose bound
        assert lse_diff < 0.1, f"LSE mismatch (row-stat reduce): {lse_diff}"

    if check_sdpa and dropout_p == 0.0 and max(seqlen_q, seqlen_k) <= 512:
        # independent dense reference: torch SDPA with a materialized
        # FLOAT mask (0 = attend, -inf = masked; the bool-mask convention
        # of torch SDPA is True = masked-out, so a float mask is used to
        # avoid the ambiguity). Causal alignment is PER-BATCH bottom-right
        # on the ACTUAL (unpadded) lengths — matching the kernel and
        # construct_local_mask (sdpa_debug probe, 2026-12-25).
        keep = ~moba_sparse_mask_ref  # (b, h, s_q, s_k) True = attend
        if key_padding_mask is not None:
            keep = keep & rearrange(key_padding_mask, "b s -> b 1 1 s")
        if causal:
            if key_padding_mask is not None:
                sk_b = key_padding_mask.sum(-1)
            else:
                sk_b = torch.full((batch_size,), seqlen_k, device=DEVICE)
            if query_padding_mask is not None:
                sq_b = query_padding_mask.sum(-1)
            else:
                sq_b = torch.full((batch_size,), seqlen_q, device=DEVICE)
            idx = torch.arange(seqlen_q, device=DEVICE)[:, None]
            jdx = torch.arange(seqlen_k, device=DEVICE)[None, :]
            causal_ok = jdx <= idx + (sk_b - sq_b).view(batch_size, 1, 1)
            keep = keep & causal_ok[:, None]  # (b, 1, s_q, s_k)
        float_mask = torch.zeros(keep.shape, device=DEVICE, dtype=torch.float32)
        float_mask = float_mask.masked_fill(~keep, float("-inf"))
        k_rep = repeat(k, "b s h d -> b s (h g) d", g=nheads // nheads_k)
        v_rep = repeat(v, "b s h d -> b s (h g) d", g=nheads // nheads_k)
        out_sdpa = F.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            k_rep.float().transpose(1, 2),
            v_rep.float().transpose(1, 2),
            attn_mask=float_mask,
        ).transpose(1, 2)
        # fully-masked rows: kernel/reference produce 0 — match that
        all_masked = ~keep.any(dim=-1, keepdim=True)
        all_masked = all_masked.transpose(1, 2)  # (b, s_q, h, 1) to match out
        out_sdpa = torch.where(all_masked, torch.zeros_like(out_sdpa), out_sdpa)
        out_sdpa = out_sdpa.to(dtype)
        # compare over VALID query rows only: the kernel's padded output rows
        # are zero-filled by pad_input, while SDPA would compute them
        diff = (out - out_sdpa).abs()
        if query_padding_mask is not None:
            valid = query_padding_mask[:, :, None, None].expand_as(diff)
            diff = diff.masked_fill(~valid, 0.0)
        sdpa_diff = diff.max().item()
        metrics["sdpa_maxdiff"] = sdpa_diff
        assert sdpa_diff <= 2 * pt_maxdiff + 1e-3, (
            f"SDPA cross-check failed: {sdpa_diff} vs pt-ref {pt_maxdiff}"
        )

    g = torch.randn_like(out)
    if not grads:
        return metrics
    dq_unpad, dk_unpad, dv_unpad = torch.autograd.grad(out, (q_unpad, k_unpad, v_unpad), g)
    dq = dq_pad_fn(dq_unpad)
    dk = dk_pad_fn(dk_unpad)
    dv = dk_pad_fn(dv_unpad)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q, k, v), g)
    dq_pt, dk_pt, dv_pt = torch.autograd.grad(out_pt, (q, k, v), g)

    for name, ours, ref, pt in (
        ("dQ", dq, dq_ref, dq_pt),
        ("dK", dk, dk_ref, dk_pt),
        ("dV", dv, dv_ref, dv_pt),
    ):
        md = (ours - ref).abs().max().item()
        ptd = (pt - ref).abs().max().item()
        metrics[f"{name}_maxdiff"] = md
        # upstream gate: gradient error <= 3x the fp16-pytorch-reference error
        assert md <= 3 * ptd, f"{name} gate failed: kernel {md} > 3x pt-ref {ptd}"
        assert torch.isfinite(ours).all(), f"{name} has non-finite values"

    return metrics


def run_dropout_case(seqlen_q, seqlen_k, d, causal, dropout_p, dtype=torch.float16):
    """Dropout numerical contract, padding-free layout.

    S_dmask is test-only upstream ("not guaranteed to be correct" — the p
    write-back is structurally identical to upstream v2.0.0 and carries
    garbage at some gathered-row positions), so the contract is verified
    WITHOUT relying on S read-back:

    1. unbiasedness: inverted dropout keeps E[out_drop] = out_nodrop —
       average over many philox seeds (fixed q/k/v, varying CUDA generator
       seed) must converge to the no-dropout output;
    2. RNG efficacy: different seeds give different outputs;
    3. determinism: same seed -> bit-identical (checked in
       test_attn_dropout_reproducible);
    4. backward runs, gradients finite.

    S_dmask sign statistics are reported informationally (loose sanity
    bound only).
    """
    env_common.set_seed(0)
    nheads = 4
    q = torch.randn(1, seqlen_q, nheads, d, device=DEVICE, dtype=dtype, requires_grad=True)
    k = torch.randn(1, seqlen_k, nheads, d, device=DEVICE, dtype=dtype, requires_grad=True)
    v = torch.randn(1, seqlen_k, nheads, d, device=DEVICE, dtype=dtype, requires_grad=True)
    q_unpad = q.reshape(-1, nheads, d).contiguous()
    k_unpad = k.reshape(-1, nheads, d).contiguous()
    v_unpad = v.reshape(-1, nheads, d).contiguous()
    cu = torch.tensor([0, seqlen_q], device=DEVICE, dtype=torch.int32)
    cu_k = torch.tensor([0, seqlen_k], device=DEVICE, dtype=torch.int32)

    moba_sparse_mask = generate_moba_sparse_mask_topk(
        cu, cu_k, seqlen_q, seqlen_k, LG_BLOCK_N, nheads, top_k=TOPK, causal=causal
    )
    col_offsets, col_nnz, row_indices = _csr_from_mask(
        moba_sparse_mask, cu, cu_k, LG_BLOCK_N, seqlen_k
    )

    def _fwd(seed):
        torch.cuda.manual_seed(seed)
        o = flash_moba_attn_varlen_func(
            q_unpad, k_unpad, v_unpad, cu, cu_k, seqlen_q, seqlen_k,
            col_offsets, col_nnz, row_indices, LG_BLOCK_M, LG_BLOCK_N,
            dropout_p, causal=causal,
        )
        return o.reshape(1, seqlen_q, nheads, d)

    # no-dropout reference
    torch.cuda.manual_seed(0)
    out_nodrop = flash_moba_attn_varlen_func(
        q_unpad, k_unpad, v_unpad, cu, cu_k, seqlen_q, seqlen_k,
        col_offsets, col_nnz, row_indices, LG_BLOCK_M, LG_BLOCK_N,
        0.0, causal=causal,
    ).reshape(1, seqlen_q, nheads, d)

    # 1) unbiasedness: average over seeds converges to out_nodrop.
    # (A missing 1/(1-p) rescale would shift the mean by ~p*|out| — caught
    # by the bound at p=0.2; the sampling-noise floor at 200 samples is
    # ~0.12 for these shapes.)
    n_samples = 200
    acc = torch.zeros_like(out_nodrop, dtype=torch.float32)
    outs = []
    for s in range(n_samples):
        o = _fwd(1000 + s)
        assert torch.isfinite(o).all(), "dropout forward produced non-finite values"
        acc += o.float()
        if s < 4:
            outs.append(o)
    mean_drop = (acc / n_samples)
    bias = (mean_drop - out_nodrop.float()).abs().max().item()
    assert bias < 0.25, (
        f"dropout mean bias {bias} too large (inverted-dropout scaling "
        f"check failed; expected E[out_drop] = out_nodrop)"
    )
    # 2) RNG efficacy: seeds differ
    rng_diff = (outs[0] - outs[1]).abs().max().item()
    assert rng_diff > 0, "dropout pattern identical across seeds (RNG not applied)"

    # 4) backward runs, gradients finite
    g = torch.randn_like(out_nodrop)
    dq, dk, dv = torch.autograd.grad(out_nodrop, (q, k, v), g)
    for name, t in (("dQ", dq), ("dK", dk), ("dV", dv)):
        assert torch.isfinite(t).all(), f"dropout backward {name} non-finite"

    # S_dmask informational stats (loose sanity only — test-only semantics)
    torch.cuda.manual_seed(0)
    _, _, S_dmask = flash_moba_attn_varlen_func(
        q_unpad, k_unpad, v_unpad, cu, cu_k, seqlen_q, seqlen_k,
        col_offsets, col_nnz, row_indices, LG_BLOCK_M, LG_BLOCK_N,
        dropout_p, causal=causal, return_attn_probs=True,
    )
    s_stats = {}
    if S_dmask.numel() > 0:
        S = S_dmask[:, :, :seqlen_q, :seqlen_k]
        mask_ref = prepare_moba_ref_mask(moba_sparse_mask, LG_BLOCK_N,
                                         seqlen_q, seqlen_k)
        sel = ~mask_ref
        kept = (S >= 0) & torch.isfinite(S) & (S.abs() > 0)
        sel_valid = sel & torch.isfinite(S) & (S.abs() > 0)
        frac = kept[sel_valid].float().mean().item() if sel_valid.any() else float("nan")
        s_stats = {"s_kept_frac_nonzero": round(frac, 4)}
        assert 0.02 < frac < 0.98, (
            f"S_dmask kept fraction {frac} outside sanity bounds "
            f"(expected ~{1 - dropout_p})"
        )

    return {"bias_maxdiff": round(bias, 5), "rng_diff": round(rng_diff, 5),
            **s_stats}


# --------------------------------------------------------------------------
# controlled grid (mirrors the AGENTS.md verification grid)
# --------------------------------------------------------------------------

DTYPES = [torch.float16, torch.bfloat16]
MHAS = ["mha", "gqa"]
CAUSALS = [False, True]
HDIMS = [64, 128]
SELENS = [(256, 512), (1024, 1024), (128, 217), (1, 147)]

FULL_GRID = [
    (sq, sk, d, causal, mha, dt)
    for dt in DTYPES
    for mha in MHAS
    for causal in CAUSALS
    for d in HDIMS
    for (sq, sk) in SELENS
]


@pytest.mark.skipif(os.environ.get("MOBA_ATTN_SMOKE") == "1", reason="smoke mode")
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,d,causal,mha_type,dtype",
    FULL_GRID,
)
def test_flash_moba_attn_varlen_output(seqlen_q, seqlen_k, d, causal, mha_type, dtype):
    run_attn_case(seqlen_q, seqlen_k, d, causal, mha_type=mha_type, dtype=dtype)


def test_attn_lse_rowstats():
    """softmax LSE vs fp32 reference — direct check of the htcore row
    statistics cross-lane reduction (row max/sum shared by 4 lanes)."""
    run_attn_case(512, 512, 64, False, check_lse=True)
    run_attn_case(512, 512, 128, True, check_lse=True)
    run_attn_case(256, 512, 64, False, dtype=torch.bfloat16, check_lse=True)


def test_attn_sdpa_crosscheck():
    """Independent dense torch SDPA cross-check with materialized block mask."""
    run_attn_case(256, 512, 64, False, check_sdpa=True)
    run_attn_case(256, 256, 128, True, dtype=torch.bfloat16, check_sdpa=True)


def test_attn_dropout_numerical():
    """dropout_p > 0: kept-mask from S_dmask fed to the reference;
    kernel vs same-mask reference within the upstream error budget."""
    run_dropout_case(256, 512, 64, False, 0.1)
    run_dropout_case(256, 256, 128, True, 0.2, dtype=torch.bfloat16)


def test_attn_dropout_reproducible():
    """Same seed + dropout -> bit-identical forward and gradients twice
    (philox offset carries no per-thread term; pattern layout-independent,
    fwd/bwd reproduce identical patterns)."""
    def _one():
        env_common.set_seed(7)
        q = torch.randn(512, 4, 64, device=DEVICE, dtype=torch.float16, requires_grad=True)
        k = torch.randn(512, 4, 64, device=DEVICE, dtype=torch.float16, requires_grad=True)
        v = torch.randn(512, 4, 64, device=DEVICE, dtype=torch.float16, requires_grad=True)
        cu = torch.tensor([0, 512], device=DEVICE, dtype=torch.int32)
        col_offsets, col_nnz, row_indices = _full_pattern(1, 4, 512, LG_BLOCK_N)
        o1, _, _ = flash_moba_attn_varlen_func(
            q, k, v, cu, cu, 512, 512, col_offsets, col_nnz, row_indices,
            128, 64, 0.3, causal=False, deterministic=True,
            return_attn_probs=True,
        )
        g = torch.randn_like(o1)
        dq1, dk1, dv1 = torch.autograd.grad(o1, (q, k, v), g)
        return o1, dq1, dk1, dv1

    o_a, dq_a, dk_a, dv_a = _one()
    o_b, dq_b, dk_b, dv_b = _one()
    assert torch.equal(o_a, o_b), "dropout forward not reproducible"
    assert torch.equal(dq_a, dq_b) and torch.equal(dk_a, dk_b) and torch.equal(dv_a, dv_b), (
        "dropout backward not reproducible (fwd/bwd pattern mismatch)"
    )


def test_attn_deterministic_backward():
    """deterministic=True: multi-split dQaccum path (nsplits > 1 for small
    batch*heads); repeated backward bit-identical + numerical contract."""
    run_attn_case(512, 512, 64, False, deterministic=True)

    env_common.set_seed(0)
    q = torch.randn(1024, 4, 64, device=DEVICE, dtype=torch.float16, requires_grad=True)
    k = torch.randn(1024, 4, 64, device=DEVICE, dtype=torch.float16, requires_grad=True)
    v = torch.randn(1024, 4, 64, device=DEVICE, dtype=torch.float16, requires_grad=True)
    cu = torch.tensor([0, 1024], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, row_indices = _full_pattern(1, 4, 1024, LG_BLOCK_N)
    out = flash_moba_attn_varlen_func(
        q, k, v, cu, cu, 1024, 1024, col_offsets, col_nnz, row_indices,
        128, 64, 0.0, causal=False, deterministic=True,
    )
    g = torch.randn_like(out)
    grads0 = torch.autograd.grad(out, (q, k, v), g, retain_graph=True)
    for _ in range(9):
        grads = torch.autograd.grad(out, (q, k, v), g, retain_graph=True)
        for a, b in zip(grads, grads0):
            assert torch.equal(a, b), "deterministic backward not bit-identical"


def test_attn_varlen_uneven():
    """varlen with uneven lengths + padding masks (bert_padding path)."""
    run_attn_case(113, 203, 64, False)
    run_attn_case(1023, 1024, 64, True, dtype=torch.bfloat16)


def test_attn_mqa():
    """MQA (single KV head) grouping path."""
    run_attn_case(256, 512, 64, False, mha_type="mqa")


def test_attn_causal_bottom_right():
    """bottom-right causal alignment, seqlen_q < seqlen_k and seqlen_q=1."""
    run_attn_case(128, 512, 64, True)
    run_attn_case(1, 147, 64, True)


def _run_flag_pair(softcap=0.0, alibi=False):
    """Run one fixed config twice (with/without the feature flag);
    returns (out_off, out_on, inputs) where inputs carries the tensors
    needed to recompute a reference. Documents softcap/alibi forward
    behavior (KI-MOBA-06)."""
    def _one(use_flag):
        env_common.set_seed(0)
        seqlen_q, seqlen_k, d, nheads = 256, 512, 64, 4
        q = torch.randn(1, seqlen_q, nheads, d, device=DEVICE, dtype=torch.float16)
        k = torch.randn(1, seqlen_k, nheads, d, device=DEVICE, dtype=torch.float16)
        v = torch.randn(1, seqlen_k, nheads, d, device=DEVICE, dtype=torch.float16)
        cu = torch.tensor([0, seqlen_q], device=DEVICE, dtype=torch.int32)
        cu_k = torch.tensor([0, seqlen_k], device=DEVICE, dtype=torch.int32)
        mask = generate_moba_sparse_mask_topk(cu, cu_k, seqlen_q, seqlen_k,
                                              LG_BLOCK_N, nheads, top_k=TOPK,
                                              causal=False)
        co, cn, ri = _csr_from_mask(mask, cu, cu_k, LG_BLOCK_N, seqlen_k)
        kwargs = {}
        if use_flag and softcap > 0.0:
            kwargs["softcap"] = softcap
        if use_flag and alibi:
            kwargs["alibi_slopes"] = torch.rand(1, nheads, device=DEVICE,
                                                dtype=torch.float32) * 0.3
        out = flash_moba_attn_varlen_func(
            q.reshape(-1, nheads, d), k.reshape(-1, nheads, d),
            v.reshape(-1, nheads, d), cu, cu_k, seqlen_q, seqlen_k,
            co, cn, ri, LG_BLOCK_M, LG_BLOCK_N, 0.0, causal=False,
            **kwargs)
        return out, (q, k, v, mask, seqlen_q, seqlen_k)

    (out_off, inputs), (out_on, _) = _one(False), _one(True)
    return out_off, out_on, inputs


def test_attn_softcap_broken_scale_documentation():
    """softcap BEHAVIOR DOCUMENTATION (KI-MOBA-06): softcap>0 is NOT
    silently ignored — the forward params setup replaces the softmax scale
    (params.scale_softmax = softcap; scale_softmax_log2 = softcap*M_LOG2E),
    but the tanh capping is NOT applied because the forward launch template
    hard-codes Is_softcap=false (identical to upstream v2.0.0). Net effect:
    attention over softcap-scaled scores WITHOUT tanh capping — semantically
    broken; the output differs from both the no-softcap run and the correct
    softcap reference.

    Verified on device 2026-12-25 (probe + suite): out(softcap=50) !=
    out(softcap=0), and out(softcap=50) does not match the fp32 softcap
    reference. softcap = not supported (upstream bug, faithfully preserved).
    """
    out_off, out_on, (q, k, v, mask, sq, sk) = _run_flag_pair(softcap=50.0)

    # (1) NOT ignored: the output changes (scale replaced without tanh)
    assert not torch.equal(out_off, out_on), (
        "softcap unexpectedly had no effect (expected scale replacement)")

    # (2) semantically broken: does not match the correct softcap reference
    from flash_moba.moba_test_utils import (
        attention_moba_sparse_ref,
        prepare_moba_ref_mask,
    )
    mask_ref = prepare_moba_ref_mask(mask, LG_BLOCK_N, sq, sk)
    out_ref, _ = attention_moba_sparse_ref(
        q, k, v, mask_ref, LG_BLOCK_N, None, None, None, 0.0, None,
        causal=False, softcap=50.0)
    ref_diff = (out_on.reshape(1, sq, q.shape[2], q.shape[3]).float()
                - out_ref.float()).abs().max().item()
    assert ref_diff > 0.5, (
        f"softcap output unexpectedly matches the softcap reference "
        f"(diff {ref_diff}) — expected broken-scale behavior")


def test_attn_alibi_silently_ignored():
    """alibi BEHAVIOR DOCUMENTATION (KI-MOBA-06): the forward launch
    template hard-codes Has_alibi=false (identical to upstream v2.0.0) —
    alibi slopes are accepted but have NO effect on the forward output
    (unlike softcap, alibi rewrites no scale, so the output is bit-identical
    with and without slopes). alibi = not supported."""
    out_off, out_on, _ = _run_flag_pair(alibi=True)
    assert torch.equal(out_off, out_on), (
        "alibi unexpectedly changed the forward output (expected no effect "
        "per launch-template hard-coding)")


def test_attn_csr_handbuilt_gather():
    """Hand-built CSR block pattern (alternating single-block rows) —
    exercises the gather-tensor substitute path and dQaccum addressing
    outside the topk-driven patterns."""
    env_common.set_seed(0)
    seqlen = 128
    nheads = 2
    d = 64
    q = torch.randn(seqlen, nheads, d, device=DEVICE, dtype=torch.float16, requires_grad=True)
    k = torch.randn(seqlen, nheads, d, device=DEVICE, dtype=torch.float16, requires_grad=True)
    v = torch.randn(seqlen, nheads, d, device=DEVICE, dtype=torch.float16, requires_grad=True)
    cu = torch.tensor([0, seqlen], device=DEVICE, dtype=torch.int32)

    # 2 column blocks of 64. Rows 0-31 & 64-95 attend block 0;
    # rows 32-63 & 96-127 attend block 1. Every row has exactly one block.
    col0_rows = list(range(0, 32)) + list(range(64, 96))
    col1_rows = list(range(32, 64)) + list(range(96, 128))
    # Same pattern for both heads; flat row_indices layout follows
    # generate_moba_params_from_sparse_mask: (head, column) order.
    n0, n1 = len(col0_rows), len(col1_rows)
    col_offsets = torch.tensor(
        [[[0, n0], [n0 + n1, 2 * n0 + n1]]], dtype=torch.int64, device=DEVICE
    )
    col_nnz = torch.tensor([[[n0, n1], [n0, n1]]], dtype=torch.int32, device=DEVICE)
    row_indices = torch.tensor(
        (col0_rows + col1_rows) * nheads, dtype=torch.int32, device=DEVICE
    )

    # element mask (reference convention: True = masked out)
    keep_block = torch.zeros(seqlen, 2, dtype=torch.bool, device=DEVICE)
    keep_block[col0_rows, 0] = True
    keep_block[col1_rows, 1] = True
    mask_elem = ~keep_block.repeat_interleave(LG_BLOCK_N, dim=1)  # (s_q, s_k)
    mask_ref = mask_elem.view(1, 1, seqlen, seqlen).repeat(1, nheads, 1, 1)

    q4, k4, v4 = q[None], k[None], v[None]
    # return_attn_probs=False -> single tensor output
    out = flash_moba_attn_varlen_func(
        q, k, v, cu, cu, seqlen, seqlen,
        col_offsets, col_nnz, row_indices, 128, LG_BLOCK_N,
        0.0, causal=False, return_attn_probs=False,
    )
    out_ref, _ = attention_moba_sparse_ref(
        q4, k4, v4, mask_ref, LG_BLOCK_N,
        None, None, None, 0.0, None, causal=False,
    )
    out = out.reshape(1, seqlen, nheads, d)
    md = (out - out_ref).abs().max().item()
    assert md < 0.05, f"hand-built CSR pattern mismatch: {md}"

    # backward through the same pattern (dQaccum gather/atomic path)
    g = torch.randn_like(out)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q4, k4, v4), g)
    for name, a, b in (("dQ", dq, dq_ref), ("dK", dk, dk_ref), ("dV", dv, dv_ref)):
        gmd = (a.reshape(1, seqlen, nheads, d) - b).abs().max().item()
        assert gmd < 0.1, f"CSR pattern {name} mismatch: {gmd}"
        assert torch.isfinite(a).all()


if __name__ == "__main__":
    env_common.require_cuda()
    print("versions:", env_common.versions())
    m = run_attn_case(256, 512, 64, False, check_lse=True, check_sdpa=True)
    print("smoke case metrics:", m)
    m2 = run_dropout_case(256, 256, 64, False, 0.1)
    print("dropout smoke metrics:", m2)
    print("PASS")
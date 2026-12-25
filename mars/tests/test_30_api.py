"""Function API tests: the public ``flash_moba`` surface.

Covered API items:

* package exports & version (``flash_moba_attn_varlen_func``,
  ``flash_moba_varlen_func``, ``flash_topk_varlen_func``);
* helpers: ``round_multiple``, ``decide_lg_block_m``, ``maybe_contiguous``;
* ``FlashMobaAttnVarlenFunc`` autograd.Function;
* ``flash_moba.bert_padding`` utilities (unpad/pad round-trip);
* torch.library custom ops (``flash_moba::_moba_fused_topk``,
  ``flash_moba::_varlen_sort``,
  ``flash_moba::_flash_moba_attn_varlen_forward``,
  ``flash_moba::_flash_moba_attn_varlen_backward``) — registration +
  fake/meta dispatch (shape contracts without touching the GPU);
* raw CUDA ops (``flash_moba_cuda.moba_varlen_fwd``) direct invocation
  matching the public path bit-exactly;
* composition equivalence: ``flash_moba_varlen_func`` ==
  ``flash_topk_varlen_func`` + ``flash_moba_attn_varlen_func``;
* output contracts: dtypes/shapes of the topk triple, return_attn_probs;
* error contracts: dropout+softcap combination gate, dropout_p < 1, fp32
  input rejection. (softcap / alibi are NOT gated in this build — they are
  functionally verified in test_10; the FLASHMOBA_DISABLE_* compile macros
  are off in setup.py.)

Run: see run_all.sh (or ``pytest test_30_api.py``).
"""

import env_common  # noqa: F401  (must precede torch: HPCC_PATH export)

import pytest
import torch

import flash_moba
import flash_moba_cuda
from flash_moba import (
    flash_moba_attn_varlen_func,
    flash_moba_varlen_func,
    flash_topk_varlen_func,
)
from flash_moba.flash_moba_interface import (
    FlashMobaAttnVarlenFunc,
    decide_lg_block_m,
    maybe_contiguous,
    round_multiple,
)
from flash_moba.triton_mean_pool import flash_topk_mean_pool

DEVICE = "cuda"
LG_BLOCK_M = 128
LG_BLOCK_N = 64


def _dense_pattern(batch, nheads, seqlen, lg_block_n=LG_BLOCK_N, device=DEVICE):
    ncol = (seqlen + lg_block_n - 1) // lg_block_n
    col_offsets = torch.zeros(batch, nheads, ncol, dtype=torch.int64, device=device)
    col_nnz = torch.full((batch, nheads, ncol), seqlen, dtype=torch.int32, device=device)
    row_indices = torch.arange(seqlen, dtype=torch.int32, device=device).repeat(
        batch * nheads * ncol
    )
    off = torch.arange(batch * nheads * ncol, dtype=torch.int64, device=device) * seqlen
    col_offsets = off.view(batch, nheads, ncol)
    return col_offsets, col_nnz, row_indices


# --------------------------------------------------------------------------
# exports & helpers
# --------------------------------------------------------------------------

def test_package_exports():
    assert flash_moba.__version__ == "2.0.0"
    for name in ("flash_moba_attn_varlen_func", "flash_moba_varlen_func",
                 "flash_topk_varlen_func"):
        assert callable(getattr(flash_moba, name)), name
    # raw extension module
    for op in ("moba_varlen_fwd", "moba_varlen_bwd", "moba_fused_topk",
               "varlen_sort"):
        assert hasattr(flash_moba_cuda, op), op


def test_helpers():
    assert round_multiple(0, 128) == 0
    assert round_multiple(1, 128) == 128
    assert round_multiple(128, 128) == 128
    assert round_multiple(129, 128) == 256
    assert round_multiple(255, 64) == 256
    # decide_lg_block_m: sparsity-threshold table (<=0.5 -> 128, <=0.7 ->
    # 256, <=0.8 -> 512, <=0.9 -> 768, else 1024)
    # non-causal: density = topk*chunk/seqlen
    assert decide_lg_block_m(4, 64, 1024, causal=False) == 512   # sparsity .75
    assert decide_lg_block_m(2, 64, 1024, causal=False) == 768   # sparsity .875
    assert decide_lg_block_m(1, 64, 1024, causal=False) == 1024  # sparsity .9375
    assert decide_lg_block_m(64, 64, 128, causal=False) == 128   # sparsity < 0
    # causal: density = (2*budget*seqlen - budget^2)/seqlen^2
    assert decide_lg_block_m(4, 64, 1024, causal=True) == 256    # sparsity .5625
    x = torch.randn(8, 4, requires_grad=False)
    assert maybe_contiguous(x) is x
    xt = torch.randn(8, 8).t()
    assert maybe_contiguous(xt).stride(-1) == 1


def test_autograd_function_class():
    assert issubclass(FlashMobaAttnVarlenFunc, torch.autograd.Function)
    assert hasattr(FlashMobaAttnVarlenFunc, "forward")
    assert hasattr(FlashMobaAttnVarlenFunc, "backward")


def test_bert_padding_roundtrip():
    from flash_moba.bert_padding import pad_input, unpad_input

    x = torch.randn(3, 16, 4, 8, device=DEVICE)
    mask = torch.ones(3, 16, dtype=torch.bool, device=DEVICE)
    mask[0, 10:] = False
    mask[1, :4] = False
    mask[2, 15:] = False
    xu, idx, cu, mx, _ = unpad_input(x, mask)
    assert cu.tolist() == [0, 10, 10 + 12, 10 + 12 + 15]
    assert mx == 15
    xp = pad_input(xu, idx, 3, 16)
    assert xp.shape == x.shape
    keep = mask
    assert torch.equal(xp[keep], x[keep])
    assert (xp[~keep] == 0).all()


# --------------------------------------------------------------------------
# torch.library custom ops: registration + fake/meta dispatch
# --------------------------------------------------------------------------

def _meta(shape, dtype, device="meta"):
    return torch.empty(shape, dtype=dtype, device=device)


def test_custom_op_registration():
    for opname in ("_moba_fused_topk", "_varlen_sort",
                   "_flash_moba_attn_varlen_forward",
                   "_flash_moba_attn_varlen_backward"):
        op = getattr(torch.ops.flash_moba, opname)
        assert op is not None, opname
        # default (overload) exists
        assert op.default is not None


def test_custom_op_fake_topk():
    batch, nheads, total_q, hs, chunk, topk = 2, 4, 64, 64, 32, 4
    msq, msk = 32, 32
    q = _meta((total_q, nheads, hs), torch.float16)
    # km rows = ceil(seqlen/chunk) per batch item
    km = _meta((2 * ((msq + chunk - 1) // chunk), nheads, hs), torch.float16)
    cu_q = _meta((batch + 1,), torch.int32)
    cu_k = _meta((batch + 1,), torch.int32)
    cu_km = _meta((batch + 1,), torch.int32)
    col_offsets, col_nnz, indices = torch.ops.flash_moba._moba_fused_topk(
        q, km, cu_q, cu_k, cu_km, msq, msk, topk, chunk, False)
    ncol = (msk + chunk - 1) // chunk
    assert col_offsets.shape == (batch, nheads, ncol)
    assert col_offsets.dtype == torch.int64
    assert col_nnz.dtype == torch.int32
    assert indices.shape == (total_q * nheads * topk,)
    assert indices.dtype == torch.int32
    assert col_offsets.device.type == "meta"


def test_custom_op_fake_varlen_sort():
    col_offsets = _meta((2, 4, 8), torch.int64)
    col_nnz = _meta((2, 4, 8), torch.int32)
    indices = _meta((2 * 4 * 8 * 16,), torch.int32)
    out = torch.ops.flash_moba._varlen_sort(col_offsets, col_nnz, indices)
    assert out.shape == indices.shape
    assert out.device.type == "meta"


def test_custom_op_fake_forward():
    batch, nheads, total_q, hs = 2, 4, 96, 64
    msq, msk = 64, 64
    q = _meta((total_q, nheads, hs), torch.float16)
    k = _meta((total_q, nheads, hs), torch.float16)
    v = _meta((total_q, nheads, hs), torch.float16)
    cu_q = _meta((batch + 1,), torch.int32)
    cu_k = _meta((batch + 1,), torch.int32)
    col_offsets = _meta((batch, nheads, 2), torch.int64)
    col_nnz = _meta((batch, nheads, 2), torch.int32)
    row_indices = _meta((total_q * 2,), torch.int32)
    out, lse, p, rng = torch.ops.flash_moba._flash_moba_attn_varlen_forward(
        q, k, v, cu_q, cu_k, msq, msk,
        col_offsets, col_nnz, row_indices,
        128, 64, 0.0, 0.125, False, 0.0, None, False, None, None, False)
    assert out.shape == q.shape
    assert lse.shape == (nheads, total_q)
    assert lse.dtype == torch.float32
    assert p.numel() == 0  # return_softmax=False
    assert rng.shape == (2,)
    # with return_softmax
    out, lse, p, rng = torch.ops.flash_moba._flash_moba_attn_varlen_forward(
        q, k, v, cu_q, cu_k, msq, msk,
        col_offsets, col_nnz, row_indices,
        128, 64, 0.1, 0.125, False, 0.0, None, True, None, None, False)
    rm = lambda x: ((x + 127) // 128) * 128
    assert p.shape == (batch, nheads, rm(msq), rm(msk))


def test_custom_op_fake_backward():
    batch, nheads, total_q, hs = 2, 4, 96, 64
    msq, msk = 64, 64
    dout = _meta((total_q, nheads, hs), torch.float16)
    q = _meta((total_q, nheads, hs), torch.float16)
    k = _meta((total_q, nheads, hs), torch.float16)
    v = _meta((total_q, nheads, hs), torch.float16)
    out = _meta((total_q, nheads, hs), torch.float16)
    lse = _meta((nheads, total_q), torch.float32)
    cu_q = _meta((batch + 1,), torch.int32)
    cu_k = _meta((batch + 1,), torch.int32)
    col_offsets = _meta((batch, nheads, 2), torch.int64)
    col_nnz = _meta((batch, nheads, 2), torch.int32)
    row_indices = _meta((total_q * 2,), torch.int32)
    softmax_d = torch.ops.flash_moba._flash_moba_attn_varlen_backward(
        dout, q, k, v, out, lse, None, None, None,
        cu_q, cu_k, msq, msk,
        col_offsets, col_nnz, row_indices,
        128, 64, 0.0, 0.125, False, 0.0, None, False, None, False)
    assert softmax_d.shape == (nheads, total_q + 128 * batch)
    assert softmax_d.dtype == torch.float32
    assert softmax_d.device.type == "meta"


# --------------------------------------------------------------------------
# public function contracts on real GPU
# --------------------------------------------------------------------------

def test_topk_func_contract():
    torch.manual_seed(0)
    batch, nheads, seqlen, hs, chunk, topk = 2, 4, 256, 64, 32, 4
    q = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    k = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    cu = torch.tensor([0, seqlen, 2 * seqlen], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, indices = flash_topk_varlen_func(
        q, k, cu, cu, seqlen, seqlen, topk, chunk, causal=False)
    ncol = (seqlen + chunk - 1) // chunk
    assert col_offsets.shape == (batch, nheads, ncol)
    assert col_offsets.dtype == torch.int64
    assert col_nnz.dtype == torch.int32
    assert indices.dtype == torch.int32
    # CSR invariants (probe-verified layout): col_offsets are GLOBAL flat
    # offsets in (batch, head, column) lexicographic order — each (b, h)
    # region starts at col_offsets[b, h, 0] and its columns are contiguous
    # from there; the global nnz sum equals the flat indices length.
    assert int(col_nnz.sum()) == indices.numel()
    for b in range(batch):
        for h in range(nheads):
            offs = col_offsets[b, h].tolist()
            nnzs = col_nnz[b, h].tolist()
            pos = offs[0]
            for o, n in zip(offs, nnzs):
                assert o == pos
                pos += n


def test_topk_func_headsize_padding():
    """head_size not a multiple of 8 is padded internally (q/k only)."""
    torch.manual_seed(0)
    q = torch.randn(128, 2, 60, device=DEVICE, dtype=torch.float16)
    k = torch.randn(128, 2, 60, device=DEVICE, dtype=torch.float16)
    cu = torch.tensor([0, 128], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, indices = flash_topk_varlen_func(
        q, k, cu, cu, 128, 128, 2, 32, causal=False)
    assert int(col_nnz.sum()) == indices.numel()


def test_attn_func_contract_and_lse():
    torch.manual_seed(0)
    batch, nheads, seqlen, hs = 2, 4, 256, 64
    q = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    k = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    v = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    cu = torch.tensor([0, seqlen, 2 * seqlen], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, row_indices = _dense_pattern(batch, nheads, seqlen)
    out, lse, S = flash_moba_attn_varlen_func(
        q, k, v, cu, cu, seqlen, seqlen,
        col_offsets, col_nnz, row_indices, LG_BLOCK_M, LG_BLOCK_N,
        0.0, causal=False, return_attn_probs=True)
    assert out.shape == q.shape
    assert lse.shape == (nheads, batch * seqlen)
    assert lse.dtype == torch.float32
    assert S.numel() == 0  # dropout_p == 0 -> no softmax matrix
    g = torch.randn_like(out)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()


def test_composition_equivalence():
    """flash_moba_varlen_func == flash_topk_varlen_func +
    flash_moba_attn_varlen_func (bit-exact: same kernels, same inputs).

    NOTE: moba_chunk_size (lg_block_n) must be a multiple of 64 — the
    attention kernel TORCH_CHECKs "n_lg_block_dim must be a multiple of
    64" (chunk=32 is rejected; documented as an API constraint below).
    """
    for causal in (True, False):
        torch.manual_seed(0)
        batch, nheads, seqlen, hs = 2, 4, 512, 64
        chunk, topk = 64, 4
        q = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
        k = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
        v = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
        cu = torch.tensor([0, seqlen, 2 * seqlen], device=DEVICE, dtype=torch.int32)
        out_full = flash_moba_varlen_func(
            q, k, v, cu, cu, seqlen, seqlen, chunk, topk, causal=causal)
        col_offsets, col_nnz, indices = flash_topk_varlen_func(
            q, k, cu, cu, seqlen, seqlen, topk, chunk, causal=causal)
        lg_block_m = decide_lg_block_m(topk, chunk, seqlen, causal)
        out_part = flash_moba_attn_varlen_func(
            q, k, v, cu, cu, seqlen, seqlen,
            col_offsets, col_nnz, indices, lg_block_m, chunk,
            dropout_p=0.0, causal=causal)
        assert torch.equal(out_full, out_part), f"composition mismatch (causal={causal})"


def test_raw_bwd_op_matches_autograd():
    """flash_moba_cuda.moba_varlen_bwd direct call == autograd grads
    (bit-exact under deterministic=True — the atomic-free path; closes
    the raw-op coverage for the backward path)."""
    torch.manual_seed(0)
    batch, nheads, seqlen, hs = 1, 4, 256, 64
    q = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    k = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    v = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16,
                    requires_grad=True)
    cu = torch.tensor([0, seqlen], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, row_indices = _dense_pattern(1, nheads, seqlen)
    scale = 1.0 / (hs ** 0.5)
    out, lse, _ = flash_moba_attn_varlen_func(
        q, k, v, cu, cu, seqlen, seqlen,
        col_offsets, col_nnz, row_indices, 128, 64, 0.0,
        causal=False, deterministic=True, return_attn_probs=True)
    g = torch.randn_like(out)
    dq_ag, dk_ag, dv_ag = torch.autograd.grad(out, (q, k, v), g)
    dq_raw, dk_raw, dv_raw, softmax_d = flash_moba_cuda.moba_varlen_bwd(
        g, q, k, v, out, lse, None, None, None,
        col_offsets, col_nnz, row_indices, cu, cu, None,
        seqlen, seqlen, 0.0, scale, False, False, 0.0, True,
        128, 64, None, None)
    assert torch.equal(dq_ag, dq_raw)
    assert torch.equal(dk_ag, dk_raw)
    assert torch.equal(dv_ag, dv_raw)
    assert softmax_d.shape == (nheads, batch * seqlen + 128 * batch)


def test_chunk_size_multiple_of_64_constraint():
    """API constraint (documented): moba_chunk_size / lg_block_n must be a
    multiple of 64 for the attention kernel; chunk=32 is rejected."""
    torch.manual_seed(0)
    seqlen, nheads, hs = 256, 2, 64
    q = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    k = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    v = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    cu = torch.tensor([0, seqlen], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, indices = flash_topk_varlen_func(
        q, k, cu, cu, seqlen, seqlen, 2, 32, causal=False)  # topk accepts 32
    with pytest.raises(RuntimeError, match="multiple of 64"):
        flash_moba_attn_varlen_func(
            q, k, v, cu, cu, seqlen, seqlen,
            col_offsets, col_nnz, indices, 128, 32, 0.0, causal=False)


def test_gqa_mqa_api():
    """GQA/MQA through the public API (fewer KV heads)."""
    for nheads_k in (1, 2):
        torch.manual_seed(0)
        batch, nheads, seqlen, hs = 1, 4, 256, 64
        q = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16,
                        requires_grad=True)
        k = torch.randn(batch * seqlen, nheads_k, hs, device=DEVICE, dtype=torch.float16,
                        requires_grad=True)
        v = torch.randn(batch * seqlen, nheads_k, hs, device=DEVICE, dtype=torch.float16,
                        requires_grad=True)
        cu = torch.tensor([0, seqlen], device=DEVICE, dtype=torch.int32)
        col_offsets = torch.zeros(1, nheads, (seqlen + 63) // 64,
                                  dtype=torch.int64, device=DEVICE)
        col_nnz = torch.full((1, nheads, (seqlen + 63) // 64), seqlen,
                             dtype=torch.int32, device=DEVICE)
        row_indices = torch.arange(seqlen, dtype=torch.int32,
                                   device=DEVICE).repeat(nheads * ((seqlen + 63) // 64))
        out = flash_moba_attn_varlen_func(
            q, k, v, cu, cu, seqlen, seqlen,
            col_offsets, col_nnz, row_indices, 128, 64, 0.0, causal=False)
        g = torch.randn_like(out)
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
        assert dk.shape == k.shape and dv.shape == v.shape
        assert torch.isfinite(dk).all() and torch.isfinite(dv).all()


def test_raw_fwd_op_matches_public_path():
    """flash_moba_cuda.moba_varlen_fwd direct call == public path output
    (bit-exact). NOTE: the public path maps softmax_scale=None to
    1/sqrt(headdim); the raw op takes the scale literally (0.0 is NOT a
    "use default" sentinel here), so pass the explicit default scale."""
    torch.manual_seed(0)
    batch, nheads, seqlen, hs = 1, 4, 256, 64
    q = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    k = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    v = torch.randn(batch * seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    cu = torch.tensor([0, seqlen], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, row_indices = _dense_pattern(1, nheads, seqlen)
    out_pub = flash_moba_attn_varlen_func(
        q, k, v, cu, cu, seqlen, seqlen,
        col_offsets, col_nnz, row_indices, 128, 64, 0.0, causal=False)
    out_raw, lse_raw, _, _ = flash_moba_cuda.moba_varlen_fwd(
        q, k, v, None,
        col_offsets, col_nnz, row_indices,
        cu, cu, None, None, None,
        seqlen, seqlen, 0.0, 1.0 / (hs ** 0.5), False, False, 0.0, False,
        128, 64, None)
    assert torch.equal(out_pub, out_raw)


# --------------------------------------------------------------------------
# error contracts
#
# NOTE: softcap / alibi are NOT gated in this build — the
# FLASHMOBA_DISABLE_SOFTCAP / FLASHMOBA_DISABLE_ALIBI compile macros are
# off in setup.py, so both paths compile and are functionally verified in
# test_10 (softcap/alibi functional tests). The unconditional gate is the
# dropout+softcap combination.
# --------------------------------------------------------------------------

def test_dropout_softcap_combo_gated():
    """dropout_p > 0 together with softcap > 0 is rejected (unconditional
    TORCH_CHECK in the fwd/bwd params setup)."""
    torch.manual_seed(0)
    seqlen, nheads, hs = 128, 2, 64
    q = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    k = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    v = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    cu = torch.tensor([0, seqlen], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, row_indices = _dense_pattern(1, nheads, seqlen)
    with pytest.raises(RuntimeError, match="[Ss]oftcap"):
        flash_moba_attn_varlen_func(
            q, k, v, cu, cu, seqlen, seqlen,
            col_offsets, col_nnz, row_indices, 128, 64, 0.1,
            causal=False, softcap=50.0)


def test_dropout_p_lt_one():
    """dropout_p == 1.0 rejected (TORCH_CHECK p_dropout < 1)."""
    torch.manual_seed(0)
    seqlen, nheads, hs = 128, 2, 64
    q = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    k = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    v = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float16)
    cu = torch.tensor([0, seqlen], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, row_indices = _dense_pattern(1, nheads, seqlen)
    with pytest.raises(RuntimeError):
        flash_moba_attn_varlen_func(
            q, k, v, cu, cu, seqlen, seqlen,
            col_offsets, col_nnz, row_indices, 128, 64, 1.0, causal=False)


def test_dtype_gate():
    """fp32 input rejected (fp16/bf16 only)."""
    seqlen, nheads, hs = 128, 2, 64
    q = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float32)
    k = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float32)
    v = torch.randn(seqlen, nheads, hs, device=DEVICE, dtype=torch.float32)
    cu = torch.tensor([0, seqlen], device=DEVICE, dtype=torch.int32)
    col_offsets, col_nnz, row_indices = _dense_pattern(1, nheads, seqlen)
    with pytest.raises(RuntimeError):
        flash_moba_cuda.moba_varlen_fwd(
            q, k, v, None, col_offsets, col_nnz, row_indices,
            cu, cu, None, None, None, seqlen, seqlen, 0.0, 0.0, False,
            False, 0.0, False, 128, 64, None)


if __name__ == "__main__":
    env_common.require_cuda()
    print("versions:", env_common.versions())
    test_package_exports()
    test_helpers()
    test_custom_op_registration()
    test_custom_op_fake_topk()
    test_topk_func_contract()
    test_composition_equivalence()
    test_chunk_size_multiple_of_64_constraint()
    test_raw_fwd_op_matches_public_path()
    test_raw_bwd_op_matches_autograd()
    test_dropout_softcap_combo_gated()
    test_dtype_gate()
    print("PASS")
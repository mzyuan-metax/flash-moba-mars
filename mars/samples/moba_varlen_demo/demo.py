"""FlashMoBA varlen demo: MoBA block-sparse attention end-to-end (Mars GPU).

One-case demo for mars/samples/: variable-length packed batch -> MoBA block
selection -> block-sparse attention -> backward, with (a) a data-driven
top-k selection statistics view and (b) a fixed-pattern numerical contract
check against the fp32 sparse reference.

Run:  bash mars/samples/moba_varlen_demo/run.sh
Deps: test venv (flash_moba wheel + triton + einops), see mars/ENV.md.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "tests"))
import env_common  # noqa: F401,E402  (HPCC_PATH before torch)

from flash_moba import (
    flash_moba_attn_varlen_func,
    flash_moba_varlen_func,
    flash_topk_varlen_func,
)
from flash_moba.flash_moba_interface import decide_lg_block_m
from flash_moba.moba_test_utils import (
    attention_moba_sparse_ref,
    generate_moba_params_from_sparse_mask,
    generate_moba_sparse_mask_topk,
    generate_qkv,
    prepare_moba_ref_mask,
)

torch.manual_seed(0)

BATCH, SEQLen, NHEADS, D = 2, 512, 4, 64
CHUNK, TOPK = 64, 4
DTYPE = torch.float16
DEVICE = "cuda"

print("== FlashMoBA varlen demo ==")
print(f"batch={BATCH} seqlen={SEQLen} nheads={NHEADS} headdim={D} "
      f"dtype={DTYPE} chunk={CHUNK} topk={TOPK} causal=True")

# 1) random varlen batch with padding masks
q = torch.randn(BATCH, SEQLen, NHEADS, D, device=DEVICE, dtype=DTYPE,
                requires_grad=True)
k = torch.randn(BATCH, SEQLen, NHEADS, D, device=DEVICE, dtype=DTYPE,
                requires_grad=True)
v = torch.randn(BATCH, SEQLen, NHEADS, D, device=DEVICE, dtype=DTYPE,
                requires_grad=True)
query_mask = torch.ones(BATCH, SEQLen, dtype=torch.bool, device=DEVICE)
key_mask = torch.ones(BATCH, SEQLen, dtype=torch.bool, device=DEVICE)
query_mask[0, 400:] = False   # sequence 0: 400 valid tokens
key_mask[1, 300:] = False     # sequence 1: 300 valid tokens
print(f"valid lengths: q={[int(query_mask[b].sum()) for b in range(BATCH)]}, "
      f"k={[int(key_mask[b].sum()) for b in range(BATCH)]}")

(q_u, k_u, v_u, cu_q, cu_k, msq, msk,
 q_p, k_p, v_p, out_pad, dq_pad, dk_pad) = generate_qkv(
    q, k, v, query_mask, key_mask, kvpacked=False)

# 2) data-driven MoBA block selection (mean-pool gate -> chunk-causal mask
#    -> stable top-k -> CSR epilogue); statistics only — selection follows
#    the actual q/k block scores.
col_offsets, col_nnz, indices = flash_topk_varlen_func(
    q_u, k_u, cu_q, cu_k, msq, msk, TOPK, CHUNK, causal=True)
n_blocks = (msk + CHUNK - 1) // CHUNK
selected = int(col_nnz.sum())
total_slots = BATCH * NHEADS * msq * n_blocks
print(f"[data-driven topk] {selected} (row, block) pairs over {total_slots} "
      f"possible -> density {selected / total_slots:.3f}")

# 3) numerical contract with a FIXED pattern (same mask to kernel and
#    reference): block-sparse attention + backward vs fp32 sparse reference.
torch.manual_seed(1234)
fixed_mask = generate_moba_sparse_mask_topk(
    cu_q, cu_k, msq, msk, CHUNK, NHEADS, top_k=TOPK, causal=True)
f_col_offsets, f_col_nnz, f_row_indices = generate_moba_params_from_sparse_mask(
    fixed_mask, cu_q, cu_k, CHUNK, msk)
mask_ref = prepare_moba_ref_mask(fixed_mask, CHUNK, SEQLen, SEQLen)

out_u = flash_moba_attn_varlen_func(
    q_u, k_u, v_u, cu_q, cu_k, msq, msk,
    f_col_offsets, f_col_nnz, f_row_indices, 128, CHUNK, 0.0, causal=True)
out = out_pad(out_u)
# NOTE: generate_qkv returns the unpadded tensors as DETACHED leaves
# (upstream semantics: `q_unpad.detach().requires_grad_()`), so gradients
# are taken w.r.t. those leaves (through the padded output) and then
# padded back — grads never flow to the original padded q/k/v here.
g = torch.randn_like(out)
dq_u, dk_u, dv_u = torch.autograd.grad(out, (q_u, k_u, v_u), g)
dq, dk, dv = dq_pad(dq_u), dk_pad(dk_u), dk_pad(dv_u)
print(f"attention out: shape={tuple(out.shape)} "
      f"finite={bool(torch.isfinite(out).all())}")
print(f"grads finite: dq={bool(torch.isfinite(dq).all())} "
      f"dk={bool(torch.isfinite(dk).all())} dv={bool(torch.isfinite(dv).all())}")

out_ref, _ = attention_moba_sparse_ref(
    q, k, v, mask_ref, CHUNK, query_mask, key_mask, None, 0.0, None,
    causal=True)
maxdiff = (out - out_ref).abs().max().item()
print(f"vs fp32 sparse reference (fixed pattern): maxdiff={maxdiff:.6f} "
      f"({'PASS' if maxdiff < 0.05 else 'CHECK'})")

# 4) dense attention comparison (shows the sparsity effect: the sparse run
#    ignores unselected blocks, so outputs differ on random data by design)
scores = torch.einsum("bthd,bshd->bhts", q.float() / (D ** 0.5), k.float())
idx = torch.arange(SEQLen, device=DEVICE)[:, None]
jdx = torch.arange(SEQLen, device=DEVICE)[None, :]
scores = scores.masked_fill(jdx > idx, float("-inf"))  # bottom-right causal
attn_dense = torch.softmax(scores, dim=-1)  # keep fp32 for the einsum
out_dense = torch.einsum("bhts,bshd->bthd", attn_dense, v.float()).to(DTYPE)
dense_diff = (out - out_dense).abs().max().item()
print(f"vs dense attention: maxdiff={dense_diff:.6f} "
      f"(sparse pattern keeps ~{int(f_col_nnz.sum()) / total_slots:.0%} of "
      f"(row, block) slots)")

# 5) combined entry point equivalence (bit-exact, data-driven pattern)
out_combined = flash_moba_varlen_func(
    q_u, k_u, v_u, cu_q, cu_k, msq, msk, CHUNK, TOPK, causal=True)
out_data = flash_moba_attn_varlen_func(
    q_u, k_u, v_u, cu_q, cu_k, msq, msk,
    col_offsets, col_nnz, indices,
    decide_lg_block_m(TOPK, CHUNK, msk, True),
    CHUNK, 0.0, causal=True)
print(f"flash_moba_varlen_func == topk+attn composition: "
      f"{bool(torch.equal(out_combined, out_data))}")

ok = (bool(torch.isfinite(out).all()) and maxdiff < 0.05
      and bool(torch.isfinite(dq).all()) and bool(torch.isfinite(dk).all())
      and bool(torch.isfinite(dv).all()))
print("== DEMO", "PASS" if ok else "FAIL", "==")
sys.exit(0 if ok else 1)
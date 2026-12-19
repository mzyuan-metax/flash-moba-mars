# flash-moba-mars 构建与验证（HPCC 栈）

Upstream [mit-han-lab/flash-moba](https://github.com/mit-han-lab/flash-moba)
**2.0.0** source (FlashMoBA — Mixture of Block Attention kernels, FlashAttention-2-derived
cute/cutlass code + fused block top-k + triton mean-pool), ported to run natively on
**Mars HTHPCC (hpcc)** GPUs. Built against HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12.


> **Mars 版本**：`flash-moba2.0.0-hpcc3.10.2.6`。

## Why this is more than a rename

Mars htcore GPUs execute warps of **64 lanes** with a native **16x16x16** MMA unit,
while the upstream kernels are written for NVIDIA SM80 (32-lane warps, 16x8x16 MMA).
The port therefore adapts the execution model, not just identifiers:

- **MMA atoms**: `SM80_16x8x16_F32F16F16F32_TN` / `..._BF16...` →
  `HPCC_16x16x16_F32F16F16F32` / `HPCC_16x16x16_F32BF16BF16F32`
  (SDK cute atoms, `ThrID = 64`, both in `csrc/flash_moba` and `csrc/flash_topk` traits).
  ALayout == BLayout == CLayout, so the QK^T accumulator fragment is directly usable as
  the P@V A-operand — the m16n8 register reshapes are gone
  (`convert_layout_acc_Aregs` is the identity; the bwd `(4,1,2)->(4,2,1)` dQaccum reshape
  was removed).
- **Thread model**: `kNThreads = kNWarps * 64`; all warp-relative indexing updated
  (`tidx / 32` → `tidx / 64`, mask row `lane % 16`, column segment `lane / 16`,
  dropout blocks 16x32 → 16x16 tile granularity).
- **Row statistics**: MoBA softmax row max/sum reduce across the lanes sharing a row
  (`{r, r+16, r+32, r+48}`, `Partialreduce64`) instead of the NVIDIA quad pattern;
  all shuffle masks widened to 64-bit. The smem row-stats layout stores a single slot
  per row (the NVIDIA layout kept 4 per-lane partial slots, one per quad lane); because
  a single slot cannot hold 4 distinct partials, `reduce_sum` was upgraded from
  upstream's thread-local partial to a full cross-lane reduce (Partialreduce64), and the
  epilogue's second `quad_allreduce_` over `row_sum` was removed (it would multiply the
  already-reduced sum by 4). All 4 lanes sharing a row now hold the identical reduced
  max/sum, which also halves the smem cost of the stats.
- **Gather tensors**: the SDK's cute lacks `make_gather_tensor`/`IndexedGather`
  (a CUTLASS 3.5+ feature). The MoBA kernels gather Q/dO/Otmp/dQaccum rows through a
  cached index list; replaced by portable `gather_copy_to`/`gather_copy_from` helpers
  (per-chunk gmem addressing via the partitioned identity tensor, upstream predication
  semantics preserved). The dQaccum `atomicAdd`s are addressed through the dQ MMA's own
  `partition_C` of the identity tensor (layout-exact for the 16x16 atoms), skipping rows
  outside the block's index list (their accum slots are padding, never read).
- **Smem copies**: LDSM (`ldmatrix`) atoms replaced by `DefaultCopy` — the SDK's LDSM
  emulation only serves lanes < 32 of a 64-lane warp; the transposed V/K/PdS operands
  use atom-based transposed smem views; the `warpcontiguousN` copy helpers (which
  hardcode the m16n8 ValLayout=2 assumption) replaced by plain `make_tiled_copy_B/C`.
- **cp.async**: `Has_cp_async = false` (the SDK emulates cp.async synchronously); the
  `cp_async_fence/wait` calls degrade to no-ops.
- **Shared-memory re-tiling**: X201 allows only 64KB smem per block (measured
  `shared_memory_per_block = shared_memory_per_block_optin = 65536`). All fwd/bwd/topk
  tiles re-chosen per head dim to fit (fwd: hdim32 `(128,64,4)`, hdim64 `(64,{64,128},4)`,
  hdim96 `(64,64,4)`, hdim128 `(64,32,4)`, hdim192 `(32,32,2)`, hdim256 `(16,32,1)`;
  bwd: hdim32 `(128,64,4)`, hdim64 `(64,64,4)`, hdim96 `(64,32,2)`, hdim128 `(64,32,4)`,
  hdim192 `(32,32,2)`, hdim256 `(16,32,1)` — all with V-in-regs and no double buffer;
  hdim32 bwd keeps `kBlockM=128` because `kBlockM=64` degenerates the gmem-copy atom to
  a single M-pass (ATOM_M=1) and yields wrong backward gradients on htcore).
- **dQaccum/Oaccum gmem-copy grids**: the NVIDIA fixed 8/16-thread enumerations are
  parameterized by `kNThreads` (column count `kBlockKSmem/4`, so one copy pass covers
  exactly one swizzle atom width) — the gcd-based variant broke swizzle compatibility
  of `partition_S` on the swizzled smem Otmp tile and was reverted.
- **Dropout**: element-wise philox application keyed by each element's 16x16 tile and
  column-within-tile position — layout-independent, so forward and backward reproduce
  identical patterns (the philox `offset` carries no per-thread term).
- **PTX portability** (htcore-unsupported instructions → portable C++):
  `mul.wide.u32` with the `'=l'` asm constraint (philox `mulhilo32`) replaced by a
  64-bit C++ multiply; `cvt.rn.relu.*.f32` replaced by per-element ReLU + convert.
- **`__grid_constant__`**: unsupported by htcc → kernel params passed by value
  (`KERNEL_PARAM_MODIFIER` emptied).
- **cutlass → hctlass** (SDK CUTLASS port, `/opt/hpcc/include`); the bundled
  `csrc/cutlass` submodule is unused.
- **SDK cute API differences**: `TiledMMA::tile_size_mnk<>()` does not exist →
  `TiledShape_MNK` member used instead.
- `setup.py`: `FLASH_MOBA_FORCE_BUILD=TRUE` skips the GitHub prebuilt-wheel download;
  the CUDA >= 11.7 gate, `-gencode` arch flags and the htcc-rejected nvcc options
  (`--expt-relaxed-constexpr`, `--expt-extended-lambda`, `--use_fast_math`, `--threads`)
  are dropped under `HPCC_PATH`; the cutlass submodule requirement is skipped.

## Build

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export FLASH_MOBA_FORCE_BUILD=TRUE
export FLASH_MOBA_LOCAL_VERSION=mars3.10.2.6   # optional: +local version suffix

python setup.py bdist_wheel -d dist
# → dist/flash_moba-2.0.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
```

Runtime (tests) need triton (for `flash_moba/triton_mean_pool.py`) and einops on top of
the hpcc torch wheel; install them into an isolated venv (do NOT mutate the shared
build venv): `python -m venv --system-site-packages ~/venv-moba` + offline
`pip install --no-index` of the triton/einops wheels, then run with
`PYTHONPATH=<hpcc-torch-venv>/lib/python3.12/site-packages` and `HPCC_PATH=/opt/hpcc`
exported (torch keys its hpcc integrations off `HPCC_PATH`).

## Real-card verification (Mars X201)

Verified on 2x Mars X201 (HPCC SDK 3.10.2.6, torch 2.13, Python 3.12,
`CUDA_VISIBLE_DEVICES` pinned per run), wheel
`flash_moba-2.0.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`.

### MoBA attention fwd+bwd — repo's own test functions

Ran `tests/test_moba_attn.py::test_flash_moba_attn_varlen_output` (the upstream test
code with its upstream assertion gates: fwd error ≤ 2x the fp16-pytorch-reference
error, dq/dk/dv ≤ 3x) on a controlled grid:

| axis | values |
|---|---|
| dtype | float16, bfloat16 |
| mha_type | mha, gqa |
| causal | False, True |
| head dim | 32, 64, 96, 128, 160 |
| (seqlen_q, seqlen_k) | (256,512), (1024,1024), (1023,1024), (128,217), (113,203), (1,147) |

**54/54 passed.** Measured margins are comfortable — e.g. 512x512 topk=4 sparse:
fwd fp16 maxdiff 0.00098-0.00195 vs pytorch-ref 0.44-0.79 (the kernel lands ~250-800x
closer to the fp32 sparse reference than the fp16 pytorch reference itself); bf16
0.0049-0.0156. Backward dQ/dK/dV same order (e.g. dV bf16 0.031 vs 0.535).
2048x1024 causal fwd 0.00195 (pt-ref 0.79); deterministic backward passed; varlen
padding + uneven lengths passed.

A separate hand-built CSR block-causal probe (128x128, two column blocks) matches
`attention_moba_sparse_ref` to fp16 rounding (0 rows over a 0.05 threshold).

Note: under one specific random padding-mask seed, the 113x203 config can produce a
degenerate error budget (the fp16 pytorch reference and the fp32 sparse reference come
out bit-identical, making the 2x gate zero); the kernel error there is 0.00146 (fp16
noise level) and the repo test itself passes for that config under its own data.

### fused topk

Ran `tests/test_fused_topk.py::test_moba_fused_topk` (upstream test code, exact
topk value/index comparison against the torch reference) on a controlled grid:
(batch_size, num_heads, seqlen) ∈ {(1,4,128), (2,8,256)} x fp16/bf16 x head_size
{64, 128} x causal {True, False} x chunk_size {16, 32} x topk {4, 16, 32, 33}
(incl. the non-power-of-2 topk=33 case). **128/128 passed.**

### triton mean-pool

`tests/test_triton_mean_pool.py::test_mean_pool` (+ the all-zero-seqlen edge case)
against the torch reference, using the official `triton-3.6.0+mars` wheel:
**fp16 all passed** (incl. zero-length sequences). **bf16 fails inside the triton
compiler** ("Internal Triton translate mlir to llir error") — the triton kernel source
is byte-identical to upstream, so this is an hcTriton bf16 codegen limitation of the
toolchain, not a porting issue; the fp16 mean-pool path (the MoBA topk pipeline
default) is unaffected.

## Known limitations

- **triton mean-pool bf16**: fails in hcTriton codegen (MLIR→LLIR), toolchain-side;
  fp16 works (see verification). The MoBA topk pipeline's mean-pool step therefore
  requires fp16 on this toolchain.
- `softcap`, `alibi`, `local` attention and paged-KV paths exist upstream but are not
  the primary MoBA path; they compile with the same trait adaptations but were not part
  of the hardware test grid (upstream tests disable them for this build: softcap/alibi
  are gated off in `flash_moba_api.cpp` for this release line).
- hdim256 fwd/bwd tiles use 1–2 warps on X201 (64KB smem); performance is not tuned.
- The deterministic bwd path shares the dQaccum atomic-add code (verified via the
  `deterministic=True` smoke case); the multi-split `dq_accum_split_stride` grid path
  was not separately exercised.

## License

Preserves the upstream license — see [`LICENSE`](LICENSE).
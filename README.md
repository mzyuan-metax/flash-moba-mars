# flash-moba-mars

[中文版](README_CN.md)

## 1. Overview

1. **What FlashMoBA is**: Mixture of Block Attention — a memory-efficient
   sparse attention mechanism for long-sequence training and inference; each
   query block selects its top-k most relevant key blocks (fused mean-pool
   gate + block top-k) and runs FlashAttention-2-style kernels only on the
   selected blocks.
2. **What this repo is**: a deep port of the official
   [mit-han-lab/flash-moba](https://github.com/mit-han-lab/flash-moba) 2.0.0
   implementation to the **Mars HTHPCC** stack — the upstream 32-lane warp /
   16x8x16 MMA execution model is rewritten for the htcore model (64-lane
   warp, 16x16x16 MMA).
3. **Key adaptations**: row-statistics cross-lane reduction, a gather-tensor
   substitute (SDK cute lacks `make_gather_tensor`), and per-head-dim
   shared-memory re-tiling under the 64 KB smem-per-block limit.

> Upstream source: [mit-han-lab/flash-moba](https://github.com/mit-han-lab/flash-moba) (BSD-3-Clause).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 2.0.0 | Full MoBA attention port: varlen fwd/bwd kernels, fused block top-k, CSR block-selection pipeline, triton mean-pool (fp16); fp16/bf16, causal, MHA/GQA/MQA, dropout |

> Version lines and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md) and the tags; this section records upstream versions
> only.

## 2. Features

**Supported**:
- MoBA block-sparse attention forward/backward kernels (varlen, CSR block
  patterns), fp16 & bf16 — upstream 2.0.0 capability, verified on Mars GPU;
- Fused block top-k (mean-pool key gate + chunk-causal mask + stable top-k +
  CSR epilogue), fp16 & bf16 — exact value/index match vs torch reference;
- Variable-length sequences with padding masks (`bert_padding` unpad/pad);
- Causal attention (bottom-right alignment), MHA / GQA / MQA head grouping;
- Head dims 1–192 fully verified (incl. non-multiple-of-8/32 dims such as
  59/80/111/160, dispatched to compiled tiles 32/64/96/128/192 with
  predication); head dims 224/256: forward/dK/dV verified, backward dQ is a
  known gap (see below);
- Dropout (`dropout_p > 0`, philox at 16x16 tile granularity, fwd/bwd pattern
  consistent, unbiasedness verified), deterministic backward (multi-split
  dQaccum, bit-identical repeats);
- torch.library custom ops with fake/meta registration (torch.compile-ready
  op surface).

**Not supported / known limitations**:
- triton mean-pool **bf16**: fails in the hcTriton compiler (MLIR→LLIR
  codegen gap, toolchain-side; kernel source identical to upstream) — use
  fp16 for the block-selection pipeline (its default); see
  [mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md) KI-MOBA-01;
- **softcap / alibi**: not functional — softcap replaces the softmax scale
  without applying tanh capping (broken semantics; the output changes and
  does not match softcap semantics), alibi has no effect on the forward
  output (both hard-coded off in the forward launch template — identical to
  upstream v2.0.0; verified on device); KI-MOBA-06;
- **head dims 224/256 backward dQ**: numerically wrong (forward/dK/dV fine;
  initial-judged-unsupported, pending investigation; upstream's active test
  grid also caps at 160); KI-MOBA-07;
- `chunk_size` / `lg_block_n` must be a multiple of 64 for the attention
  kernel (top-k stage accepts any chunk); KI-MOBA-08;
- local/window attention is not exposed by the public API (same as upstream
  2.0.0); paged-KV is an internal parameter (same as upstream);
- head dims 192/256 tiles use 1–2 warps (64 KB shared memory per block) —
  performance not tuned (KI-MOBA-02).

## 3. Functionality

- **MoBA block-sparse attention**: `flash_moba_varlen_func` (combined
  entry: block selection + attention), `flash_topk_varlen_func` (block
  selection only — inspectable/reusable CSR pattern),
  `flash_moba_attn_varlen_func` (attention with a pre-computed pattern);
- **Block-selection pipeline**: mean-pool block gate → chunk-causal mask →
  stable top-k → CSR epilogue (varlen sort), all fused on GPU;
- **Long-sequence efficiency**: attention cost scales with selected blocks
  (top-k × chunk size) instead of full seqlen² — see
  [mars/PERF.md](mars/PERF.md) for measured block-sparse gains;
- **Training-ready**: full backward (dQ/dK/dV), dropout, deterministic mode.

**Test coverage** (on-device, Mars GPU):

| Category | Coverage | Checklist |
|---|---|---|
| Operators | 10/13 (76.9%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 18/23 (78.3%) | [api-coverage.md](mars/reports/api-coverage.md) |

Functional test suite (on-device): **293 passed / 1 skipped / 2 xfailed**
across 5 test files ([mars/tests/](mars/tests/)); skip = bf16 mean-pool gap
(KI-MOBA-01), xfail = hdim 224/256 backward dQ gap (KI-MOBA-07).

> Unsupported items and reasons (toolchain gap / intentional trim / upstream
> parity) are listed per item in the checklist files. Reproduce with
> `bash mars/tests/run_all.sh` (runner-reproducible gate).

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints in
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify flash-moba (MoBA block attention) on a Mars HTHPCC
machine, step by step, reporting each result and stopping on failure:
1. Check the runtime environment (GPU driver / HTHPCC SDK in place);
2. Get the source: git clone https://github.com/mzyuan-metax/flash-moba-mars.git;
3. Build the wheel offline (HPCC_PATH set, FLASH_MOBA_FORCE_BUILD=TRUE,
   cu-bridge toolchain — see mars/QUICK_START.md);
4. Install into an isolated venv (pip install --no-index);
5. Run the demo and verify: bash mars/tests/run_all.sh &&
   bash mars/samples/moba_varlen_demo/run.sh.
```

## 5. Build

```bash
export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=16
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export FLASH_MOBA_FORCE_BUILD=TRUE
python setup.py bdist_wheel -d dist
```

> Detailed steps, environment and pitfalls: [mars/QUICK_START.md](mars/QUICK_START.md);
> dependencies: section 8.

## 6. Verify

```bash
ht-smi | tail -12                      # check the target GPU is idle
bash mars/tests/run_all.sh             # full functional suite (GPU lock auto)
MOBA_SMOKE=1 bash mars/tests/run_all.sh   # reduced smoke grid
```

> Detailed verification conditions: [mars/QUICK_START.md](mars/QUICK_START.md);
> per-item checklists: [mars/docs/](mars/docs/).

## 7. Run (Demo)

```bash
bash mars/samples/moba_varlen_demo/run.sh
```

> Detailed run instructions: [mars/QUICK_START.md](mars/QUICK_START.md);
> demo cases: [mars/samples/](mars/samples/).

## 8. Requirements

1. **Hardware**: Mars GPU (verified on a 2-GPU Mars HTHPCC machine; 64 GB
   memory per GPU recommended for long-sequence reference checks).
2. **Software baseline**: HTHPCC SDK ≥ 3.10.2 (exact build version see
   [AGENTS.md](AGENTS.md)); Linux + Mars GPU driver in place.
3. **Key dependencies** (exact pinned versions in the dependency file;
   install via `mars/scripts/install_deps.sh`):

| Dependency | Version | Purpose |
|---|---|---|
| torch (hpcc build) | 2.13 | framework runtime |
| triton (hcTriton) | 3.6 | mean-pool kernel |
| einops | 0.8.2 | test utilities |
| pytest | 9.2 | test runner |

Dependency file: [mars/requirements.txt](mars/requirements.txt).

## 9. Release

1. **Release model**: each version line ships as a git tag with a prebuilt
   wheel attachment — see the [Releases](../../releases) page.
2. **License**: BSD-3-Clause (upstream license preserved), see
   [LICENSE](LICENSE).
3. **Citation**: if this work helps your research, please cite the original
   paper:

```bibtex
@inproceedings{xiao2025optimizing,
  title={Optimizing Mixture of Block Attention},
  author={Xiao, Guangxuan and Guo, Junxian and Mazaheri, Kasra and Han, Song},
  booktitle={},
  year={2025}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.

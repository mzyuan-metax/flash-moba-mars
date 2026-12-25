# 性能基准与优化台账（PERF）

## 测量条件（2026-12-25 首测）

- 设备：Mars GPU（GPU1 钉卡，`CUDA_VISIBLE_DEVICES=1`，测前 ht-smi 确认空闲、
  flock 共享锁串行）；
- 软件：HPCC SDK 3.10.2.6 + torch 2.13（hpcc build）+ wheel
  `flash_moba-2.0.0+mars3.10.2.6`；HCFLASH 基线经 `flash_attn_3` 3.0.0（ctypes 直绑
  libhcFlashAttn.so，venv-fa3-hcflash）；
- 方法：batch=2、warmup=5、iters=20、**中位数**；TFLOPS 口径 = FA2 风格
  （fwd = 4·B·S²·H·D，causal 减半；bwd = 2.5×fwd；稀疏配置乘密度 density）；
- 复现：`bash mars/benchmarks/run_bench.sh`（原始数据落
  `mars/benchmarks/results/<stamp>.{log,txt}`，入库可复核）。

## 一、SDK 同口径第一基线：HCFLASH dense 前向

Mars 平台自有稠密注意力参照（同 shape/dtype/causal）。**仅前向**——SDK HCFLASH
反向内核 `flash_bwd_dot_do_o_kernel` 在 seqlen≥1024 dense 形状 ATU fault
（illegal memory access，Xnack 0x8；与 split-KV ATU trap 家族同型），反向基线
缺位，如实记 SDK 侧限制（不重试，待 SDK 修复）。

| seqlen | d | dtype | causal | fwd ms | fwd TFLOPS |
|---|---|---|---|---|---|
| 1024 | 64 | fp16 | T/F | 0.404 / 0.440 | 10.62 / 19.53 |
| 1024 | 128 | fp16 | T/F | 0.414 / 0.443 | 10.38 / 19.41 |
| 2048 | 64 | fp16 | T/F | 0.519 / 0.671 | 33.07 / 51.21 |
| 2048 | 128 | fp16 | T/F | 0.494 / 0.556 | 34.79 / 61.79 |
| 4096 | 64 | fp16 | T/F | 0.920 / 1.530 | 74.71 / 89.81 |
| 4096 | 128 | fp16 | T/F | 0.764 / 1.226 | 89.90 / 112.08 |

（bf16 与 fp16 同量级，全表见 `results/hcflash-dense-20261225-000552.txt`。）

## 二、MoBA 块稀疏绝对值 + 稠密同 kernel 对照（块稀疏收益如实记）

fp16 关键档（全表见 `results/moba-sparse-20261225-000552.txt`；密度 = topk·chunk/seqlen，
causal 再减半）：

| seqlen | d | causal | topk | density | fwd ms | fwd TF（有效） | bwd ms |
|---|---|---|---|---|---|---|---|
| 2048 | 64 | T | 4 | 0.0625 | 1.184 | 0.91 | 4.629 |
| 2048 | 64 | F | 8 | 0.25 | 1.761 | 4.88 | 6.403 |
| 2048 | 128 | F | 8 | 0.25 | 1.366 | 6.29 | 5.343 |
| 4096 | 64 | T | 4 | 0.0312 | 2.080 | 1.03 | 8.613 |
| 4096 | 64 | F | 8 | 0.125 | 3.099 | 5.54 | 13.258 |
| 4096 | 128 | T | 4 | 0.0312 | 1.469 | 1.46 | 6.042 |
| 4096 | 128 | F | 8 | 0.125 | 2.304 | 7.46 | 11.033 |

稠密同 kernel 对照（topk=全部块，同代码路径）：

| seqlen | d | causal | density | fwd ms | fwd TF（有效） |
|---|---|---|---|---|---|
| 2048 | 64 | F | 1.0 | 3.738 | 9.19 |
| 4096 | 64 | T | 0.5 | 10.465 | 3.28 |
| 4096 | 64 | F | 1.0 | 15.001 | 9.16 |
| 4096 | 128 | F | 1.0 | 11.932 | 11.52 |

**块稀疏收益（如实记）**：

- **墙钟加速 vs 自身稠密**：4096 d64 causal topk=4 → 10.47ms vs 2.08ms ≈ **5.0×**；
  4096 d128 non-causal topk=8 → 11.93ms vs 2.30ms ≈ **5.2×**。收益随 density 下降
  而增长（稀疏跳过未选块计算），符合块稀疏设计预期。
- **有效 TFLOPS 在低密度下偏低**（0.9–7.5 TF vs 自身稠密 9–11.5 TF）：低 density 时
  每块 gather/索引固定开销占比上升 + 小 tile MMA 效率低——块稀疏的收益体现在
  **墙钟与显存**（只算被选块），不是原始 MMA 效率。
- **vs SDK HCFLASH dense**：seqlen ≤ 4096 时 HCFLASH dense 仍更快（4096 d128 F：
  1.23ms vs MoBA 稀疏 2.30ms）——MoBA 的稀疏收益在 ≤4096 尚未覆盖其 kernel 效率差；
  收益拐点在更长 seqlen（dense O(S²) 增长 vs 稀疏 O(S·topk·chunk)）与更低密度。
  **诚实结论：当前基线下 MoBA 不以稠密效率见长，价值在长序列块稀疏的墙钟/显存。**

## 三、平台特性性能优化台账（基线不是上限）

**判断：优化空间大，本轮（功能测试会话）未实施优化，登记计划与回退条件。**

依据：MoBA 稠密同 kernel 有效 TFLOPS（9–11.5 TF）比 SDK HCFLASH dense（33–112 TF）
低 **6–10×**——移植 tile 表为功能正确性基线（64KB smem 约束下的保守选择），未做
任何性能调优。可评估的优化方向（依托 Mars 平台特性）：

| 优化项 | 依托平台特性 | 预期 | 回退条件 |
|---|---|---|---|
| host dispatch config selector + per-shape tile 表 | 预生成多 tile config（同 flash-attention-mars MHA_FWD_CFG 经验：前向 +38% 级） | 稠密/稀疏 fwd 显著 | 数值对拍回归（mars/tests 全量）失败即回退 |
| grid layout 默认档调优 | grid 维度顺序（同族经验均值 +9%） | 中 | 同上 |
| lg_block_m 策略（decide_lg_block_m 阈值/tile 联动） | 稀疏度自适应 tile | 低密度段 | 同上 |
| hdim192/256 tile 重估（V-in-regs 进一步压 smem） | 64KB smem 约束下提 warp 数 | 大 hdim 段 | 同上 |
| 低密度 gather 开销（索引列表缓存/合并） | gather_copy helper 路径 | 低 density 段 | 同上 |

通用可复用经验按规范反哺平台技能（`mars-hpcc-gpu-specs` host dispatch 模式 /
`mars-hpcc-flash-attention` 调优经验）；本台账与 `docs/PORT-HISTORY.md`
「性能优化项」互链。

## 四、原始数据与复现

- 脚本：`mars/benchmarks/bench_moba_perf.py`（MoBA 稀疏/稠密）、
  `bench_hcflash_baseline.py`（HCFLASH dense，`--fwd-only`）、`run_bench.sh`（编排）；
- 原始结果：`results/moba-sparse-20261225-000552.{log,txt}`、
  `results/hcflash-dense-20261225-000552.{log,txt}`（repr 行可机读）；
- 复现命令：`bash mars/benchmarks/run_bench.sh`（GPU 锁自动；`MOBA_BENCH_QUICK=1`
  缩减网格）。
# 已知问题与规避（KNOWN-ISSUES）

集中记录「现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态」。与「不支持项」
（能力缺口，见 `mars/reports/` 四态清单）分开记录。

## KI-MOBA-01 triton mean-pool bf16 编译失败（hcTriton 工具链缺口）

- **现象**：`flash_topk_mean_pool`（`flash_moba/triton_mean_pool.py`）在 bf16 输入下
  编译失败："Internal Triton translate mlir to llir error"。fp16 全部通过（含
  全零 seqlen 边界）。
- **根因**：hcTriton 工具链 bf16 tile reduce 的 MLIR→LLIR codegen 缺口；triton kernel
  源码与上游逐字节一致——**非移植问题**，工具链侧。
- **规避**：MoBA topk 管线的 mean-pool 步骤使用 fp16（管线默认精度）；bf16 端到端
  注意力路径不受影响（mean-pool 仅在 topk 块选择阶段使用）。
- **影响版本**：main（SDK 3.10.2.6 / triton 3.6.0+mars 批次）。
- **是否上游缺陷**：否（上游 NVIDIA triton 下 bf16 正常）。
- **状态**：待深挖（工具链修复后重测；测试条件注释见
  `mars/tests/test_20_topk_ops.py::test_mean_pool_bf16_known_gap`）。

## KI-MOBA-02 hdim192/256 tile 为 1–2 warp（性能未调优）

- **现象**：head dim 192/256 的前向/反向 tile 受 64KB smem/块约束只能使用 1–2 个
  warp（fwd hdim256 `(16,32,1)`、bwd hdim256 `(16,32,1)`、hdim192 `(32,32,2)`）。
- **根因**：htcore 64KB smem/块硬约束（NVIDIA SM80 为 100KB+）；大 hdim 的
  K/V/Q tile + 行统计 smem 无法在更多 warp 下放下。
- **规避**：功能正确（覆盖网格全过）；性能敏感场景优先 hdim ≤ 128 配置。
- **影响版本**：main。
- **是否上游缺陷**：否（平台约束）。
- **状态**：已知限制（基线不是上限——后续可评估 V-in-regs 进一步压缩 smem 的空间，
  见 `mars/PERF.md` 优化台账）。

## KI-MOBA-03 hdim32 bwd 必须 kBlockM=128（kBlockM=64 梯度错误）

- **现象**：hdim32 反向若取 `kBlockM=64`，gmem-copy atom 退化为单 M-pass
  （ATOM_M=1），htcore 上产生错误反向梯度。
- **根因**：htcore 16x16x16 MMA 与 64-lane 线程模型下，小 tile 的 gmem copy
  partition 退化（上游 SM80 无此约束）。
- **规避**：hdim32 bwd 固定 `kBlockM=128`（已在 launch 模板落地，测试覆盖）。
- **影响版本**：main。
- **是否上游缺陷**：否（平台执行模型差异）。
- **状态**：已规避。

## KI-MOBA-04 deterministic bwd 的多 split 路径依赖 batch×heads 规模

- **现象**：`deterministic=True` 时 dQaccum 按 `nsplits = ceil(num_SMs / (batch*heads))`
  多 split 分配；batch×heads 较大时 nsplits=1（退化为单 split）。
- **根因**：上游设计（确定性 = 每 split 独立累加避免原子竞争）。
- **规避/覆盖**：测试以 batch=4×heads=6（nsplits=5）与 batch=1×heads=4（nsplits=26）
  两档覆盖多 split 路径 + 10 次重复反向位一致（`test_attn_deterministic_backward`）。
- **影响版本**：main。
- **是否上游缺陷**：否。
- **状态**：已覆盖（旧版 AGENTS「multi-split 路径未单独 exercise」已消除）。

## KI-MOBA-05 cuBLAS context 警告（非错误）

- **现象**：反向段出现 UserWarning "Attempting to run cuBLAS, but there was no current
  CUDA context! Attempting to set the primary context..."。
- **根因**：hpcc torch 在首次 cuBLAS 调用时的 primary context 懒初始化提示。
- **规避**：无需处理（警告非错误，结果正确；测试断言不受影响）。
- **影响版本**：main（torch 2.13 hpcc build）。
- **是否上游缺陷**：平台 torch 构建行为。
- **状态**：已知噪音（记录备查）。

## KI-MOBA-06 softcap 前向语义破坏 / alibi 前向无效果（与上游一致）

- **现象**（真机取证 2026-12-25）：
  - **softcap > 0**：输出**改变**且与正确 softcap 语义不符——params 设置把
    softmax 尺度替换为 softcap（`params.scale_softmax = softcap`、
    `scale_softmax_log2 = softcap*M_LOG2E`），但 tanh 限幅**未应用**（前向 launch
    模板硬编码 `Is_softcap=false`）→ 实为「无 tanh 限幅的 softcap 倍尺度注意力」，
    语义破坏（out(softcap=50) != out(softcap=0)，且不匹配 fp32 softcap 参考）。
  - **alibi_slopes**：输出**逐位不变**（前向 launch 模板硬编码 `Has_alibi=false`，
    alibi 不改写任何尺度 → 参数无效果）。
- **根因**：前向 launch 模板硬编码（`flash_fwd_launch_template.h`）——**上游 v2.0.0
  同样硬编码**（逐行核对一致），非移植缺口；上游测试亦以 parametrize 关闭二者。
  注意反向 launch 模板确实按参数分派（`SOFTCAP_SWITCH`/`ALIBI_SWITCH`），但前向
  语义已破坏/无效果，组合无意义。API 层 `TORCH_CHECK` 门控为编译期宏
  （`FLASHMOBA_DISABLE_SOFTCAP/ALIBI`，setup.py 未定义 → 不报错、静默）。
- **规避**：不要使用 softcap/alibi（softcap 会破坏结果而非报错；alibi 静默无效）。
- **影响版本**：main（上游 v2.0.0 行为保持）。
- **是否上游缺陷**：是（上游行为；本移植忠实保持）。
- **状态**：已定界（行为文档化：`test_attn_softcap_broken_scale_documentation` /
  `test_attn_alibi_silently_ignored`）。

## KI-MOBA-07 head dim 224/256 反向 dQ 数值错误（初判不支持，待深挖）

- **现象**：head dim 224/256 时前向输出、dK、dV 均正确（vs fp32 稀疏参考
  ~5e-4），但 **dQ 错误**（maxdiff 0.75–1.17，超容差 ~1000 倍）；causal 与否
  均现。d ≤ 192（含非 8/32 倍数 59/80/111/160）前向/反向全部正确。
  真机定界（2026-12-25，probe2）：d=128/160/192 全对；d=224/256 仅 dQ 错。
- **根因（假设，待深挖）**：hdim256 bwd tile `(16,32,1)`（64KB smem 约束下
  1 warp）的 dQaccum 路径——dQaccum gmem-copy grid 以 kNThreads 参数化
  （适配点 8）在 kNWarps=1 时的列覆盖/swizzle 兼容性，或 d=224 predication
  （224→256 tile）与 dQaccum padding 行的交互。
- **上游对照**：上游活动测试网格 head dim 止于 160（192/224/256 行被上游注释
  掉）——该区间上游亦未验证；是移植缺口还是上游缺陷待内核级调试定界。
- **规避**：head dim ≤ 192 全功能可用；>192 仅前向/dK/dV 可用，避免依赖 dQ。
- **影响版本**：main。
- **是否上游缺陷**：待定界（上游未测区间）。
- **状态**：**初判不支持（待深挖）**——登记于 `mars/reports/` 四态清单「初判不
  支持」节；测试以 xfail 文档化（`test_hdim_bwd_dq_gap`，XPASS ⇒ 走转支持流程）；
  调研方向：hdim256 bwd dQaccum copy grid 的 kNThreads=64 列覆盖探针 +
  与 flash-attention-mars 同 hdim 反向对照。

## KI-MOBA-08 chunk_size（lg_block_n）须为 64 的倍数

- **现象**：`moba_chunk_size` / `lg_block_n` 非 64 倍数时注意力内核报错
  "n_lg_block_dim must be a multiple of 64"（topk 内核本身接受任意 chunk）。
- **根因**：注意力内核 MMA tile 对齐约束（上游行为）。
- **规避**：块选择（`flash_topk_varlen_func`）可用任意 chunk；进入注意力计算
  时 chunk 取 64 的倍数（`flash_moba_varlen_func` 组合同样受约束）。
- **影响版本**：main（上游行为）。
- **是否上游缺陷**：否（设计约束）。
- **状态**：已定界（`test_chunk_size_multiple_of_64_constraint` 文档化）。

## 审计与反哺记录

审计记录见根目录 `AGENTS.md`「审计记录」小节与 `mars/docs/PORT-HISTORY.md`
（反哺去向表）；README 不承载审计内容（规范 §6）。
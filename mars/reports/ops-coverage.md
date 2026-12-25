# 算子覆盖清单（四态）

flash-moba-mars 算子级覆盖。**覆盖率 = (支持 + 转支持) / (支持 + 转支持 + 不支持) =
10/13 = 76.9%**（「初判不支持」不计入分母，单列待深挖）。

验证方式：Mars GPU 真卡（`mars/tests/run_all.sh` 一键复现；对拍参考 = fp32 稀疏参考
`attention_moba_sparse_ref` + 上游断言门控 fwd ≤ 2×pt-ref 误差、dq/dk/dv ≤ 3×）。

## 支持（✅，10 项）

| # | 算子/路径 | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | MoBA 注意力前向内核（`moba_varlen_fwd`：CSR 块 gather + FA2 风格分块注意力） | fp16/bf16、causal（右下对齐）、MHA/GQA/MQA、变长+padding | 64 例受控网格（dtype×mha×causal×hdim×seqlen）全过上游门控；512² topk=4 稀疏 fwd maxdiff 0.00098–0.00195（fp16）vs pt-ref 0.44–0.79；LSE 行统计对拍 < 0.1；SDPA 独立对拍过 |
| 2 | MoBA 注意力反向内核（`moba_varlen_bwd`：dQ/dK/dV） | hdim ≤ 192 全功能；dQaccum gather/atomicAdd 路径 | 同网格梯度门控 ≤ 3×pt-ref 全过（如 dV bf16 0.031 vs 0.535）；varlen  uneven/1023×1024 causal 过 |
| 3 | bwd preprocess / dQaccum 路径 | delta 计算 + dQaccum 经 dQ MMA partition_C 寻址（skip 索引外 padding 行） | 随反向门控覆盖；deterministic 多 split（nsplits=5/26）10 次重复位一致 |
| 4 | fused block top-k 内核（`moba_fused_topk`：mean-pool 块门控 + chunk-causal 掩码 + stable top-k） | fp16/bf16、topk 含非 2 幂（33）、chunk {16,32} | 128 例网格精确值/索引对拍（mismatch < 0.5% 门控，实测全 < 0.5%）；head_size {8,32,64,128,256} 补充 |
| 5 | varlen sort 内核（`varlen_sort`，分段基排序） | 段数 {1,17,128,1024}、INT32 极值 | vs CPU 分段排序逐位一致 |
| 6 | CSR epilogue（topk 行列表整理） | col_offsets/col_nnz/flat_indices 契约 | vs CPU 线程池参考逐位一致（上游 epilogue 测试语义） |
| 7 | triton mean-pool（`flash_topk_mean_pool`，fp16） | 块池化 + 变长 cu_seqlens、零 seqlen 边界 | 48 例网格 vs torch 参考（atol 1e-2）全过；全零 seqlen 边界过 |
| 8 | dropout 路径（philox 16x16 tile 粒度，fwd/bwd 模式一致） | dropout_p ∈ {0.1, 0.2, 0.3}、fp16/bf16 | 无偏性（200 seed 均值收敛到 no-dropout，bias 门控）+ 同 seed 位一致重复 + S_dmask 保持率 sane 界 |
| 9 | deterministic 反向（多 split dQaccum，无原子竞争） | deterministic=True | 10 次重复反向位一致 + 数值门控 |
| 10 | head dim 分派（HEADDIM_SWITCH 上取整 {32,64,96,128,192,256} + predication） | d ∈ {32,59,64,80,96,111,128,160,192} 前向+反向；{224,256} 前向/dK/dV | 覆盖网格全过（含非 8/32 倍数 d 的 predication tile） |

## 不支持（❌，3 项）

| # | 算子/路径 | 不支持原因（具体） |
|---|---|---|
| 1 | triton mean-pool **bf16** | hcTriton 工具链 bf16 tile reduce 的 MLIR→LLIR codegen 缺口（"Internal Triton translate mlir to llir error"）；kernel 源码与上游逐字节一致——工具链侧缺口，非移植问题。规避：fp16（MoBA topk 管线默认精度）。KI-MOBA-01；测试条件注释跳过（`test_mean_pool_bf16_known_gap`） |
| 2 | softcap 注意力路径 | 前向 launch 模板硬编码 `Is_softcap=false`（上游 v2.0.0 同款），但 params 把 softmax 尺度替换为 softcap → tanh 限幅缺失、语义破坏（输出改变且不匹配正确 softcap 参考）。API 不报错（门控为编译期宏，未定义）。KI-MOBA-06；行为文档化测试 `test_attn_softcap_broken_scale_documentation` |
| 3 | alibi 注意力路径 | 前向 launch 模板硬编码 `Has_alibi=false`（上游 v2.0.0 同款）→ alibi slopes 对前向输出无效果（逐位不变）。KI-MOBA-06；行为文档化测试 `test_attn_alibi_silently_ignored` |

## 初判不支持（⏳ 待深挖，1 项，不计入分母）

| # | 算子/路径 | 初判依据 | 疑似原因 | 调研方向 |
|---|---|---|---|---|
| 1 | head dim 224/256 **反向 dQ** | 真机定界（2026-12-25 probe2）：d=224/256 前向/dK/dV 正确（~5e-4），dQ maxdiff 0.75–1.17（超容差 ~1000×）；causal 与否均现；d ≤ 192 全对 | hdim256 bwd tile `(16,32,1)`（64KB smem 下 1 warp）的 dQaccum 路径：kNThreads 参数化 copy grid 在 kNWarps=1 的列覆盖/swizzle 兼容性，或 d=224 predication（224→256 tile）与 dQaccum padding 行交互 | hdim256 bwd dQaccum copy grid kNThreads=64 列覆盖探针；与 flash-attention-mars 同 hdim 反向对照。上游活动测试网格亦止于 160（192–256 行被上游注释）——移植缺口 vs 上游缺陷待定界。KI-MOBA-07；测试 xfail 文档化（`test_hdim_bwd_dq_gap`，XPASS ⇒ 转支持流程） |

## 转支持（⬆️，0 项）

（暂无——机制见 `mars-hpcc-github` §5A；PORT-HISTORY「转支持记录」表联动。）

## 关联

- 测试代码：`mars/tests/test_10_attn_ops.py`（注意力 fwd/bwd）、`test_20_topk_ops.py`
  （topk/sort/epilogue/mean-pool）、`test_40_exec_model.py`（hdim 覆盖 + 执行模型探针）；
- 一键复现：`bash mars/tests/run_all.sh`；
- 已知问题详情：`mars/docs/KNOWN-ISSUES.md`；移植差异：`mars/docs/PORT-DIFF.md`。
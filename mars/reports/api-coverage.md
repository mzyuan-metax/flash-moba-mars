# 函数 API 覆盖清单（四态）

flash-moba-mars 公开 API 面覆盖。**覆盖率 = (支持 + 转支持) / (支持 + 转支持 + 不支持)
= 18/23 = 78.3%**（「初判不支持」不计入分母，单列待深挖）。

验证方式：Mars GPU 真卡（`mars/tests/run_all.sh` 一键复现；test_30_api.py 为主，
test_10/20 覆盖功能语义）。

## 支持（✅，18 项）

| # | API | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | `flash_moba_attn_varlen_func` | 主注意力入口（autograd，CSR 块模式） | 全网格 fwd/bwd 门控；输出/LSE/S_dmask 契约 |
| 2 | `flash_moba_varlen_func` | 组合入口（块选择 + 注意力） | 与 topk+attn 组合**位一致**（causal T/F） |
| 3 | `flash_topk_varlen_func` | 块选择入口（CSR 三元组） | 128 例 topk 网格；CSR 不变量（全局偏移连续、nnz 和 = indices 长度） |
| 4 | `flash_moba_cuda.moba_varlen_fwd`（原始 op） | 前向原始调用 | 与公开路径**位一致**（softmax_scale 显式 1/√d） |
| 5 | `flash_moba_cuda.moba_varlen_bwd`（原始 op） | 反向原始调用 | deterministic 双路与 autograd **位一致** |
| 6 | `flash_moba_cuda.moba_fused_topk`（原始 op） | topk 原始调用 | 128 例网格精确对拍 |
| 7 | `flash_moba_cuda.varlen_sort`（原始 op） | 排序原始调用 | vs CPU 分段排序逐位一致 |
| 8 | `flash_topk_mean_pool`（triton，fp16） | 块池化 | 48 例网格 vs torch 参考 |
| 9 | torch.library 自定义 op ×4（`_moba_fused_topk`/`_varlen_sort`/`_flash_moba_attn_varlen_forward`/`_flash_moba_attn_varlen_backward`） | 注册 + fake/meta 分派（torch.compile 就绪） | meta 设备调用：输出形状/dtype/device 契约全对 |
| 10 | 助手函数（`round_multiple`/`decide_lg_block_m`/`maybe_contiguous`） | 工具 | 阈值表逐档断言（含 causal 密度公式） |
| 11 | `FlashMobaAttnVarlenFunc`（autograd.Function，模块路径可达） | 自动微分包装 | 类契约 + 全网格反向 |
| 12 | `flash_moba.bert_padding`（`unpad_input`/`pad_input`） | 变长打包工具 | 往返一致性断言 |
| 13 | `causal=True` | 因果掩码（右下对齐） | 网格 causal 档全过；seqlen_q<seqlen_k、seqlen_q=1 边界 |
| 14 | GQA/MQA（`nheads_k < nheads`） | 头分组 | mha/gqa/mqa 三档全过（dk/dv 形状 + 有限性） |
| 15 | 变长 + padding 掩码 | `bert_padding` 路径 | uneven seqlen（113×203、1023×1024）全过 |
| 16 | `dropout_p > 0` | dropout | 无偏性 + 位一致重复 + 数值门控 |
| 17 | `return_attn_probs=True` | 返回 LSE/S_dmask | LSE 形状/数值对拍；S_dmask test-only 语义注记（上游文档） |
| 18 | head dim 1–192（含非 8/32 倍数） | 维度覆盖 | {32,59,64,80,96,111,128,160,192} 前向+反向全过 |

## 不支持（❌，5 项）

| # | API | 不支持原因（具体） |
|---|---|---|
| 1 | `flash_topk_mean_pool` bf16 | hcTriton bf16 tile reduce MLIR→LLIR codegen 缺口（工具链侧；kernel 源码与上游一致）。规避 fp16。KI-MOBA-01 |
| 2 | `softcap` 参数 | 前向 softmax 尺度被替换为 softcap 但 tanh 限幅缺失（launch 模板硬编码 `Is_softcap=false`，上游 v2.0.0 同款）→ 语义破坏、API 不报错。KI-MOBA-06 |
| 3 | `alibi_slopes` 参数 | 前向 launch 模板硬编码 `Has_alibi=false` → 参数无效果（逐位不变）。KI-MOBA-06 |
| 4 | local/window 注意力 | 公共 API 不暴露 `window_size`（上游 2.0.0 同款；docstring 残留描述，内部 window 固定全窗）。有意裁剪/上游对齐 |
| 5 | paged-KV | `page_block_size` 为内部参数，公共 API 不暴露（上游 2.0.0 同款）。上游对齐 |

## 初判不支持（⏳ 待深挖，1 项，不计入分母）

| # | API | 初判依据 | 疑似原因 | 调研方向 |
|---|---|---|---|---|
| 1 | head dim 224/256 反向（dQ） | 同算子清单：dQ maxdiff 0.75–1.17（前向/dK/dV 正确） | hdim256 bwd tile dQaccum 路径 | 同算子清单 KI-MOBA-07 |

## 错误契约与输入边界（已验证行为，不计入覆盖率）

| # | 行为 | 验证 |
|---|---|---|
| 1 | fp32 输入拒绝（仅 fp16/bf16，上游一致） | `test_dtype_gate` RuntimeError |
| 2 | `dropout_p == 1.0` 拒绝（`p_dropout < 1`，上游一致） | `test_dropout_p_lt_one` RuntimeError |
| 3 | softcap+dropout 组合拒绝（"Softcapping does not support dropout for now"，无条件门控） | `test_dropout_softcap_combo_gated` RuntimeError |
| 4 | `chunk_size`/`lg_block_n` 须 64 倍数（注意力内核；topk 阶段接受任意 chunk，上游一致） | `test_chunk_size_multiple_of_64_constraint` RuntimeError |
| 5 | `softmax_scale=None` → 1/√headdim（公开路径）；原始 op 按字面取值（0.0 非默认哨兵） | `test_raw_fwd_op_matches_public_path` 位一致 |

## 转支持（⬆️，0 项）

（暂无；机制见 `mars-hpcc-github` §5A。）

## 关联

- 测试代码：`mars/tests/test_30_api.py`（API 面主体）、`test_10_attn_ops.py`/`test_20_topk_ops.py`（功能语义）；
- 一键复现：`bash mars/tests/run_all.sh`；
- API 与上游对照取证：`mars/docs/PORT-DIFF.md` 第二节。
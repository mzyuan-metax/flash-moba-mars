# mars/docs/ 文档索引

| 文档 | 内容 |
|---|---|
| `PORT-DIFF.md` | 相对上游 v2.0.0 的差异清单：htcore 执行模型适配 14 项（MMA atoms / 64-lane 线程模型 / 行统计跨 lane 归约 / gather tensor 替代 / smem 重切分 …）+ API 面与上游对照取证 + 上游 main 领先项取舍 |
| `PORT-HISTORY.md` | 版本移植记录（表格化：日期/上游基线/SDK/适配改动/性能优化/真卡结论/分支 tag）+ 转支持记录 + 反哺去向 |
| `KNOWN-ISSUES.md` | 已知问题与规避（现象→根因→规避→影响版本→是否上游缺陷→状态）：mean-pool bf16 hcTriton 缺口、hdim192/256 tile 限制等 |
| `UPSTREAM-TRACK.md` | 上游 main/tag 同步追踪（commit 级记录 + 同步取舍 + 对拍结论） |
| `../reports/ops-coverage.md` | 算子覆盖清单（四态：支持/不支持/初判不支持/转支持） |
| `../reports/api-coverage.md` | 函数 API 覆盖清单（四态） |
| `../tests/README.md` | 测试脚本用法（一键运行、判读、维护约定） |

## 项目用法（超出根 README 代码块的专题）

- **MoBA 块稀疏注意力用法**：块选择（`flash_topk_varlen_func`：mean-pool 块门控 →
  chunk-causal 掩码 → stable top-k → CSR epilogue）与注意力计算
  （`flash_moba_attn_varlen_func`：CSR 块模式 + gather 行 + FA2 风格分块注意力）
  两步分离，模式可检视/复用；`flash_moba_varlen_func` 为二者的组合入口
  （`lg_block_m` 由 `decide_lg_block_m` 按稀疏度自动选择：128/256/512/768/1024）。
- **变长打包**：`flash_moba.bert_padding` 的 `unpad_input`/`pad_input` 处理 padding
  mask → 变长打包（cu_seqlens）；测试与 demo 均经此路径。
- **CSR 块模式契约**：`moba_col_offsets`（int64，(batch, heads, max_cols)，每列在
  flat 行列表中的起始偏移）、`moba_col_nnz`（int32，每列行数）、`moba_row_indices`
  （int32，flat 行列表，按 (head, column) 序、列内行升序）——手工构造 CSR 的
  gather 路径验证见 `mars/tests/test_10_attn_ops.py::test_attn_csr_handbuilt_gather`。
- **deterministic 反向**：`deterministic=True` → dQaccum 多 split（nsplits =
  ceil(SM 数 / (batch×heads))），重复反向位一致；`False` 为原子加快速路径。
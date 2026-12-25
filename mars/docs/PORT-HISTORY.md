# 版本移植记录（PORT-HISTORY）

## 移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-18 | flash-moba 2.0.0（上游唯一 tag v2.0.0，commit `e9f8481`） | 3.10.2.6 | htcore 执行模型适配 14 项（见 `PORT-DIFF.md`：MMA atoms 16x8x16→16x16x16、64-lane 线程模型、行统计跨 lane 归约、gather tensor 替代、smem 重切分 64KB 等） | —（基线未调优；hdim192/256 为 1–2 warp tile） | MoBA attn fwd/bwd 54/54（上游门控）、fused topk 128/128、mean-pool fp16 通过 / bf16 hcTriton 缺口 | main / tag v2.0.0 |
| 2026-12-25 | 同上（基线不变） | 3.10.2.6 | 功能测试闭环：`mars/tests/` 五文件套件（算子 + 函数 API + 执行模型 + 块选择管线，293 passed/1 skipped/2 xfailed）+ `mars/` 目录规范 + README 中英双版；softcap/alibi 行为取证（前向 launch 模板硬编码关闭，上游 v2.0.0 同款——KI-MOBA-06）；hdim224/256 bwd dQ 缺口定界（KI-MOBA-07，初判不支持）；deterministic 多 split dQaccum 覆盖；性能首测（HCFLASH dense 前向基线 + MoBA 块稀疏收益 ~5×；HCFLASH bwd SDK trap 如实记）；源码注释 16 处 GPU 型号泛称化（纯注释，不影响二进制） | 性能基线登记（MoBA 稠密效率低于 HCFLASH 6–10×，优化空间待评估——PERF.md 台账） | 全量套件真机全绿（AGENTS §6）；audit.sh AUDIT PASS | main |

## 转支持记录

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （暂无） | — | — | — | — | — | — |

> 说明：softcap/alibi 在 AGENTS 旧版表述中为「gated off」，2026-12-25 取证修正：
> API 层 TORCH_CHECK 门控为编译期宏（`FLASHMOBA_DISABLE_*`，setup.py 未定义 → 不报错），
> 但**前向 launch 模板硬编码 `Is_softcap=false, Has_alibi=false`（上游 v2.0.0 同款）**——
> softcap 把 softmax 尺度替换为 softcap 但 tanh 限幅缺失（语义破坏），alibi 无效果。
> 二者记「不支持」（KI-MOBA-06，行为文档化测试），非「转支持」。
> mean-pool bf16 为工具链缺口（hcTriton codegen），非移植缺口，见 KNOWN-ISSUES。
> hdim224/256 bwd dQ 为「初判不支持（待深挖）」（KI-MOBA-07），非定论不支持。

## 反哺去向

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | `mars-hpcc-flash-moba` | 功能测试闭环口径（mars/tests 五文件套件 293 例、S_dmask test-only 语义、softcap/alibi 前向硬编码取证、hdim224/256 bwd dQ 缺口、CSR 全局偏移布局、generate_qkv detached 叶子、逐 batch causal 对齐）；技能稿：`flash-moba-mars-work/skill-update-SKILL.md`（双写由 lead 执行） |
| 2026-12-25 | ② 平台技能 | `mars-hpcc-dev-cpp` / `mars-hpcc-gpu-specs` | SDK cute 缺 `make_gather_tensor`/`IndexedGather`（CUTLASS 3.5+ 特性）的 gather_copy helper 替代范式；LDSM 模拟仅服务 lane<32 → DefaultCopy 替代；htcc 无 `=l` asm 约束 → 64 位 C++ 乘法（与 block-sparse-attn 家族跨项目复现，晋升候选计数 +1） |
| 2026-12-25 | ③ 项目规范技能 | `mars-hpcc-github` | （建议记录，未改规范；runner 可复现门禁按 §5A 执行）① **审计记录元模式**：审计记录/ledger 描述「泛称化修复」动作时不得逐字引用被禁串本身（本轮 AGENTS 审计记录初版引用型号字面量触发全树检查命中——记录修复动作应用类别描述替代字面量）；② **测试产物设备名泛称化前置到产生侧**：benchmark/测试脚本打印设备信息时即应泛称（本轮基准脚本打印原始设备名入库触发命中——泛称化应在产生侧而非入库后清洗） |

## 审计记录（ledger 互链）

| 日期 | 场景 | 结论 | 处理 |
|---|---|---|---|
| 2026-12-25 | 推送前全树审计（audit.sh） | AUDIT PASS（零真命中） | 源码注释 16 处 X 系型号引用泛称化 + 测试产物设备名泛称化后复审计通过；详见 AGENTS.md「审计记录」 |

## 验证数据载体

- 权威验证数据：根目录 `AGENTS.md` §6（真机实测）；
- 覆盖率清单（四态）：`mars/reports/ops-coverage.md`、`mars/reports/api-coverage.md`；
- 原始测试日志：真机 `flash-moba-mars-src/mars/tests/logs/`（不入库）；
- 性能原始数据：`mars/benchmarks/results/`。
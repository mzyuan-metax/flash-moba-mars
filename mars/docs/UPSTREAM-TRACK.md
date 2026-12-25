# 上游同步追踪（UPSTREAM-TRACK）

上游：[mit-han-lab/flash-moba](https://github.com/mit-han-lab/flash-moba)（BSD-3-Clause）。
本仓 main 跟官方 main 基线 + Mars 适配优化；上游 tag 版本分支不自动移植（需用户指明）。

## 追踪记录

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-18 | tag `v2.0.0`（commit `e9f8481`，上游唯一 tag） | 初始移植基线：上游 v2.0.0 源码 + htcore 执行模型适配 14 项（PORT-DIFF） | MoBA attn fwd/bwd 54/54、fused topk 128/128、mean-pool fp16 通过（AGENTS §6 旧版验证） | main / tag v2.0.0 |
| 2026-12-25 | main `39d9ac0`（领先 v2.0.0 共 4 提交） | **未同步**——领先项为 sm8x 专属 smem OOM 修复（`f912de3`/`008f599`：hdim128 fwd lg_block_m 上限 512）与 paper 链接更新（`a451605`）；本移植 smem 重切分已按 htcore 64KB 约束自行解决同类问题（hdim128 fwd `(64,32,4)`），无功能缺口 | 功能测试闭环复核通过（本次 mars/tests 套件，见 AGENTS §6） | main |

## 上游 main 领先项明细（截至 2026-12-25）

```
39d9ac0 Merge pull request #4 from ReyJerry/fix-a6000-smem-oom-hdim128
008f599 Cap lg_block_m at 512 on sm8x to avoid shared memory OOM
f912de3 Fix shared memory OOM for HeadDim=128 on sm8x in flash_moba forward kernel
a451605 [update] paper link
```

- `f912de3`/`008f599`：NVIDIA sm8x（A6000 等 100KB smem 以下卡）hdim128 前向
  shared-memory OOM 修复——上游问题域；htcore 侧由适配点 7（smem 重切分）覆盖，
  且 htcore 无 smem OOM 报告。**取舍：不同步**（同步反而引入 sm8x 专属分支逻辑）。
- `a451605`：README paper 链接——文档性，不影响功能。**取舍：不同步**（本仓 README
  为移植口径十节结构，上游 README 备份于 `mars/README.orig.md`）。

## 同步纪律

- 同步新上游 main 后：main 上的适配/优化提交重放到新基线（基线导入孤儿单提交，
  优化为增量提交）；对拍结论入本表。
- 上游新 tag：不自动移植——提醒并询问目标 tag 后再开始（规范 §1A）。
- 每次同步后重跑 `mars/tests/run_all.sh` 全量作回归门禁（规范 §6A.16）。
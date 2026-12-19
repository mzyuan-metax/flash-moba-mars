# flash-moba-mars

## 概述

FlashMoBA 是 Mixture of Block Attention（MoBA）稀疏注意力的 memory-efficient 实现，用于长序列训练/推理加速（FlashAttention-2 衍生的 cute/cutlass kernel + fused block top-k + triton mean-pool）。本仓库是其 Mars HTHPCC（hpcc）原生移植版：保持 FlashMoBA 算法与接口，并针对 Mars GPU 执行模型（64-lane warp、16x16x16 原生 MMA）做了执行模型级适配（MMA atom、线程模型、行归约、smem tile 等），已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[mit-han-lab/flash-moba](https://github.com/mit-han-lab/flash-moba)（BSD-3-Clause）。
> **Mars 版本**：`flash-moba2.0.0-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- MoBA 稀疏注意力前向/反向（fwd + bwd，含确定性反向路径）
- fp16 / bf16；MHA / GQA；causal / 非 causal；varlen（padding 与不等长序列）
- fused block top-k（与 torch 参考精确值/索引一致，含非 2 的幂 topk）
- triton mean-pool（fp16；MoBA topk 管线默认路径）
- head dim 32–160 真卡精度验证覆盖（192/256 tile 已按 64KB smem 上限重排，性能未调优）

**不支持 / 已知限制**：
- triton mean-pool bf16 在 hcTriton 代码生成器失败（工具链限制，非移植问题；fp16 默认路径不受影响）
- softcap / alibi / local / paged-KV 路径上游存在，但本发布线已门控关闭、未纳入硬件测试网格
- hdim256 fwd/bwd tile 仅 1–2 warp，性能未调优
- 多 split dQ accum grid 路径未单独覆盖

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.0.0 | 当前基线：MoBA attention fwd/bwd + fused topk + mean-pool，真卡验证通过 |

## 编译

前置条件：HPCC SDK + cu-bridge 编译器包装（`nvcc→cucc→htcc`）+ hpcc 平台 torch；`FLASH_MOBA_FORCE_BUILD=TRUE` 跳过上游预编译 wheel 下载；完整环境与运行时依赖（triton、einops）见 AGENTS.md。

```bash
FLASH_MOBA_FORCE_BUILD=TRUE python setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python -m pytest tests/test_moba_attn.py tests/test_fused_topk.py tests/test_triton_mean_pool.py
```

测试条件：Mars GPU 真卡；MoBA attention 前向/反向、fused topk 与 mean-pool（fp16）在上游测试判据内与参考实现一致；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

安装 wheel 后在 Python 中调用 `flash_moba` 包接口（varlen 注意力与 fused topk 管线）：

```python
from flash_moba import flash_moba_attn_varlen_func, flash_moba_varlen_func, flash_topk_varlen_func
```

- Demo 案例：`tests/` 内测试即上游用例（受控网格可直接复跑）
- 模型：kernel 库，面向 MoBA 稀疏注意力场景；模型级验证未单独记录，详见 [AGENTS.md](AGENTS.md)
- 算子性能：精度数据见 [AGENTS.md](AGENTS.md)（hdim256 等性能未调优项已记录）

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause，保留上游许可与 AUTHORS 署名）。本项目基于论文「Optimizing Mixture of Block Attention」（Guangxuan Xiao, Junxian Guo, Kasra Mazaheri, Song Han），灵感来源 MoBA（[arXiv:2502.13189](https://arxiv.org/abs/2502.13189)）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.

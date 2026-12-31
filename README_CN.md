# flash-moba-mars

[English](README.md)

## 1. 概述

1. **FlashMoBA 是什么**：Mixture of Block Attention（块混合注意力）——内存高效的
   稀疏注意力机制，用于加速长序列模型的训练与推理；每个 query 块通过融合的
   mean-pool 块门控 + 块 top-k 选择最相关的 top-k 个 key 块，仅在被选块上运行
   FlashAttention-2 风格内核。
2. **本仓库是什么**：将官方
   [mit-han-lab/flash-moba](https://github.com/mit-han-lab/flash-moba) 2.0.0
   实现深度移植到 **Mars HTHPCC** 栈——上游 32-lane warp / 16x8x16 MMA 执行模型
   重写为 htcore 模型（64-lane warp、16x16x16 MMA）。
3. **关键适配**：行统计跨 lane 归约、gather tensor 替代方案（SDK cute 缺
   `make_gather_tensor`）、64 KB 共享内存/块约束下的逐 head dim 重切分。

> 上游源：[mit-han-lab/flash-moba](https://github.com/mit-han-lab/flash-moba)（BSD-3-Clause）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.0.0 | MoBA 注意力完整移植：变长前向/反向内核、融合块 top-k、CSR 块选择管线、triton mean-pool（fp16）；fp16/bf16、causal、MHA/GQA/MQA、dropout |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本。

## 2. 特性

**支持**：
- MoBA 块稀疏注意力前向/反向内核（变长、CSR 块模式），fp16 与 bf16——与上游 2.0.0
  能力对齐，Mars GPU 真卡验证；
- 融合块 top-k（mean-pool 键门控 + chunk-causal 掩码 + 稳定 top-k + CSR epilogue），
  fp16 与 bf16——与 torch 参考精确值/索引一致；
- 变长序列 + padding 掩码（`bert_padding` unpad/pad）；
- causal 注意力（右下对齐）、MHA / GQA / MQA 头分组；
- head dim 1–192 全功能验证（含 59/80/111/160 等非 8/32 倍数维度，分派到编译
  tile 32/64/96/128/192 + predication）；head dim 224/256：前向/dK/dV 验证可用，
  反向 dQ 为已知缺口（见下）；
- dropout（`dropout_p > 0`，philox 按 16x16 tile 粒度，前向/反向模式一致，无偏性
  实证）、deterministic 反向（多 split dQaccum，重复位一致）；
- torch.library 自定义 op + fake/meta 注册（torch.compile 就绪 op 面）。

**不支持 / 已知限制**：
- triton mean-pool **bf16**：hcTriton 编译器失败（MLIR→LLIR codegen 缺口，工具链侧；
  kernel 源码与上游一致）——块选择管线请用 fp16（其默认精度）；见
  [mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md) KI-MOBA-01；
- **softcap / alibi**：不可用——softcap 把 softmax 尺度替换为 softcap 但未应用
  tanh 限幅（语义破坏：输出改变且不匹配 softcap 语义），alibi 对前向输出无效果
  （二者均在前向 launch 模板硬编码关闭——与上游 v2.0.0 一致；真机取证）；
  KI-MOBA-06；
- **head dim 224/256 反向 dQ**：数值错误（前向/dK/dV 正常；初判不支持待深挖；
  上游活动测试网格亦止于 160）；KI-MOBA-07；
- `chunk_size` / `lg_block_n` 进入注意力内核须为 64 的倍数（top-k 阶段接受任意
  chunk）；KI-MOBA-08；
- local/window 注意力公共 API 不暴露（与上游 2.0.0 一致）；paged-KV 为内部参数
  （与上游一致）；
- head dim 192/256 tile 为 1–2 warp（64 KB 共享内存/块）——性能未调优
  （KI-MOBA-02）。

## 3. 功能

- **MoBA 块稀疏注意力**：`flash_moba_varlen_func`（组合入口：块选择 + 注意力）、
  `flash_topk_varlen_func`（仅块选择——CSR 模式可检视/复用）、
  `flash_moba_attn_varlen_func`（预计算模式的注意力计算）；
- **块选择管线**：mean-pool 块门控 → chunk-causal 掩码 → 稳定 top-k → CSR epilogue
  （varlen sort），全部 GPU 融合；
- **长序列效率**：注意力开销随被选块数（top-k × chunk 大小）而非全 seqlen² 增长——
  块稀疏收益实测见 [mars/PERF.md](mars/PERF.md)；
- **训练就绪**：完整反向（dQ/dK/dV）、dropout、deterministic 模式。

**测试覆盖**（Mars GPU 真卡）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 10/13（76.9%） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 18/23（78.3%） | [api-coverage.md](mars/reports/api-coverage.md) |

功能测试套件（真卡）：**293 passed / 1 skipped / 2 xfailed**，5 个测试文件
（[mars/tests/](mars/tests/)）；skip = bf16 mean-pool 缺口（KI-MOBA-01），
xfail = hdim 224/256 反向 dQ 缺口（KI-MOBA-07）。

> 不支持项与原因（工具链缺口 / 有意裁剪 / 上游对齐）逐条见清单文件。复现：
> `bash mars/tests/run_all.sh`（runner 可复现门禁）。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 flash-moba（MoBA 块注意力），按序执行、
每步报告结果、失败即止：
1. 检测运行环境（GPU 驱动 / HTHPCC SDK 在位）；
2. 获取源码：git clone https://github.com/mzyuan-metax/flash-moba-mars.git；
3. 离线编译 wheel（HPCC_PATH 已设、FLASH_MOBA_FORCE_BUILD=TRUE、cu-bridge
   工具链——见 mars/QUICK_START.md）；
4. 隔离 venv 安装（pip install --no-index）；
5. 运行 Demo 并验证：bash mars/tests/run_all.sh &&
   bash mars/samples/moba_varlen_demo/run.sh。
```

## 5. 编译

```bash
export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=16
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export FLASH_MOBA_FORCE_BUILD=TRUE
python setup.py bdist_wheel -d dist
```

> 详细步骤、环境与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)；依赖见第 8 节。

## 6. 验证

```bash
ht-smi | tail -12                      # 查目标卡空闲
bash mars/tests/run_all.sh             # 全量功能测试（自动 GPU 锁）
MOBA_SMOKE=1 bash mars/tests/run_all.sh   # 缩减冒烟网格
```

> 详细验证条件见 [mars/QUICK_START.md](mars/QUICK_START.md)；逐项清单见
> [mars/docs/](mars/docs/)。

## 7. 运行（Demo）

```bash
bash mars/samples/moba_varlen_demo/run.sh
```

> 详细运行说明见 [mars/QUICK_START.md](mars/QUICK_START.md)；Demo 案例见
> [mars/samples/](mars/samples/)。

## 8. Requirements

1. **硬件**：Mars GPU（2 卡 Mars HTHPCC 机器验证；长序列参考对拍建议每卡
   64 GB 显存）。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2（最低版本约束；确切构建版本见
   [AGENTS.md](AGENTS.md)）；Linux + Mars GPU 驱动在位。
3. **关键依赖**（完整精确版本见依赖文件，安装见
   `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（hpcc 构建） | 2.13 | 框架运行时 |
| triton（hcTriton） | 3.6 | mean-pool 内核 |
| einops | 0.8.2 | 测试工具 |
| pytest | 9.2 | 测试 runner |

依赖文件：[mars/requirements.txt](mars/requirements.txt)。

## 9. Release 情况

1. **发布形式**：各版本线以 git tag 发布，预编译 wheel 见附件——见
   [Releases](../../releases) 页。
2. **许可**：BSD-3-Clause（保留上游许可），见 [LICENSE](LICENSE)。
3. **引用**：若对您的研究有帮助，请引用原始论文：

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

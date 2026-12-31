# AGENTS.md — flash-moba-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。约束、条件、过程描述的标准载体；
> 门面信息见根目录 README.md / README_CN.md。

## 1. 仓库概述

- **项目**：[mit-han-lab/flash-moba](https://github.com/mit-han-lab/flash-moba) 2.0.0
  （FlashMoBA — Mixture of Block Attention：FlashAttention-2 衍生 cute/cutlass 代码 +
  fused block top-k + triton mean-pool），**深度移植**到 Mars HTHPCC——改的是执行模型，
  不只是标识符（同 block-sparse-attn 家族）。
- **Mars 版本**：`flash-moba2.0.0-hpcc3.10.2.6`（wheel 本地段 `+mars3.10.2.6`，PEP 440
  例外保留 `+`）。
- **目标栈**：Mars HTHPCC（hpcc），htcore 架构（64-lane warp、16x16x16 MMA、
  64KB smem/块、SDK cute 子集、hctlass）。
- **分支布局**：`main`（上游 v2.0.0 基线 + Mars 适配优化，单分支）+ tag `v2.0.0`。
  上游 main 领先 4 提交（sm8x smem OOM 修复类），未同步——取舍见
  `mars/docs/UPSTREAM-TRACK.md`。
- **构建基线**：HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12（环境快照见
  `mars/ENV.md`）。

## 2. 迁移规则与工具

- 符号/构建迁移方法论：本地技能 `mars-hpcc-convert` / `mars-hpcc-offline-build`
  （cu-bridge nvcc→cucc→htcc 编译链、离线 venv、已知坑清单）；不在此赘列规则明细。
- 执行模型适配经验：本地技能 `mars-hpcc-flash-moba`（项目专属）+
  `mars-hpcc-block-sparse-attn`（同族 13 项适配清单）+ 平台技能
  `mars-hpcc-gpu-specs` / `mars-hpcc-dev-cpp`（htcore MMA/warp64）。
- 发布规范：`mars-hpcc-github`（README 十节/commit/审计）+ `mars-hpcc-audit`。

## 3. 目录结构

- 上游源码树保持原始结构（`csrc/`、`flash_moba/`、`tests/`、`benchmarks/` 等）；
- `mars/` —— 移植新增全部文件（`mars/README.md` 有总说明）：
  - `mars/tests/` —— 功能测试套件（`run_all.sh` 一键运行，可复现）；
  - `mars/reports/` —— 四态覆盖率清单（ops/api）；
  - `mars/docs/` —— PORT-DIFF（执行模型适配 14 项）/ PORT-HISTORY / KNOWN-ISSUES /
    UPSTREAM-TRACK；
  - `mars/PERF.md` + `mars/benchmarks/` —— 性能台账与原始数据；
  - `mars/samples/` —— demo 案例；`mars/QUICK_START.md` / `ENV.md` / `PROMPT.md` /
    `requirements.txt` / `scripts/`。
- `csrc/cutlass` 子模块声明保留但**不使用**（用 SDK hctlass）。

## 4. 构建指南

完整命令与环境变量见 `mars/QUICK_START.md` 与 `mars/ENV.md`。要点：

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export FLASH_MOBA_FORCE_BUILD=TRUE     # 离线必需：跳过 GitHub 预编 wheel 下载
export FLASH_MOBA_LOCAL_VERSION=mars3.10.2.6   # 可选：wheel +local 版本段
python setup.py bdist_wheel -d dist
# → dist/flash_moba-2.0.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
```

- **编译限核**（共享真机纪律）：`taskset -c 0-7 nice -n 10 python setup.py ...`；
  htcore 内核编译较重，长任务 nohup+detached+轮询。
- **HPCC_PATH 时序**：torch 的 hpcc 集成以 HPCC_PATH 为键，必须**先于 import torch**
  export（测试侧 `mars/tests/env_common.py` 自动保证）。
- 测试 venv：`~/venv-moba`（`--system-site-packages` 自 fa-venv 解释器创建）+
  triton/einops 离线轮子；运行时 `PYTHONPATH=~/fa-venv/lib/python3.12/site-packages`
  （`run_all.sh` 自动发现）。**不改共享构建 venv**。
- `setup.py` 在 HPCC_PATH 下自动去除 htcc 拒绝的 nvcc 选项
  （`--expt-relaxed-constexpr`/`--expt-extended-lambda`/`--use_fast_math`/`--threads`）、
  CUDA>=11.7 门槛、`-gencode` arch 标志与 cutlass 子模块要求。

## 5. 已知问题与规避

集中台账：`mars/docs/KNOWN-ISSUES.md`（现象→根因→规避→影响版本→状态）。摘要：

| 编号 | 问题 | 规避 |
|---|---|---|
| KI-MOBA-01 | triton mean-pool bf16 hcTriton codegen 失败（MLIR→LLIR，工具链侧；kernel 源码与上游一致） | 用 fp16（MoBA topk 管线默认精度） |
| KI-MOBA-02 | hdim192/256 tile 为 1–2 warp（64KB smem 约束），性能未调优 | 性能敏感场景用 hdim ≤ 128 |
| KI-MOBA-03 | hdim32 bwd 必须 kBlockM=128（kBlockM=64 使 gmem-copy atom 退化、梯度错误） | 已在 launch 模板固定 |
| KI-MOBA-04 | deterministic bwd 多 split 依赖 batch×heads 规模（nsplits=ceil(SM/(b·h))） | 测试覆盖 nsplits=5/26 两档 |
| KI-MOBA-05 | cuBLAS context UserWarning（hpcc torch 懒初始化） | 无需处理（非错误） |
| KI-MOBA-06 | softcap 前向语义破坏（scale 替换但 tanh 缺失）/ alibi 前向无效果（launch 模板硬编码，上游 v2.0.0 同款） | 不使用二者；行为已文档化测试 |
| KI-MOBA-07 | **hdim 224/256 反向 dQ 数值错误**（前向/dK/dV 正确；初判不支持待深挖） | hdim ≤ 192 全功能；>192 避免依赖 dQ |
| KI-MOBA-08 | chunk_size/lg_block_n 进注意力内核须 64 倍数（topk 阶段任意） | 注意力用 64 倍数 chunk |

其他实机坑：

- **参考注意力必须 permute/unpad 对齐**：变长对拍经 `generate_qkv`（unpad/pad）；
  causal 对齐是**逐 batch 实际长度**的右下对齐（`construct_local_mask` 用 sk_b−sq_b），
  自建参考掩码时勿用 padded max 长度（SDPA 对拍曾因此错 3.83，2026-12-25 实证）。
- **113×203 配置的退化误差预算**：某一随机 padding-mask seed 下 fp16 pytorch 参考与
  fp32 稀疏参考逐位相同 → 2x 门控分母为 0；该配置 kernel 误差 0.00146（fp16 噪声级），
  上游测试在自身数据下通过。属参考侧退化，非 kernel 问题。
- **S_dmask 为 test-only 语义**（上游文档："not guaranteed to be correct"）：MoBA gather
  行方案下部分位置为垃圾/NaN（p 写回结构与上游 v2.0.0 逐行一致）；dropout 验证不依赖
  S_dmask 读回（用无偏性 + 位一致重复）。
- **CSR col_offsets 为 (batch, head, column) 字典序全局偏移**（非每 (b,h) 归零）；
  列内行升序。手工构造 CSR 时按此布局（probe2 实证，2026-12-25）。

## 6. 验证状态

### 真机实测（Mars GPU，2026-12-25 功能测试闭环）

一键复现：`bash mars/tests/run_all.sh`（GPU1 + flock 共享锁；HPCC_PATH/PYTHONPATH
自动 export）。**全量结果：293 passed / 1 skipped / 2 xfailed，5 个测试文件全绿**
（skip = bf16 mean-pool 已知缺口 KI-MOBA-01；xfail = hdim224/256 bwd dQ 缺口
KI-MOBA-07，初判不支持）。

| 测试文件 | 结果 | 覆盖 |
|---|---|---|
| test_00_env.py | 4/4 | 环境门禁（版本/设备/扩展/微 kernel） |
| test_10_attn_ops.py | 75/75 | MoBA attn fwd/bwd 64 例受控网格（dtype×mha×causal×hdim{64,128}×seqlen 4 档）全过上游门控（fwd ≤ 2×pt-ref、dq/dk/dv ≤ 3×）；LSE 行统计对拍 <0.1；SDPA 独立对拍（逐 batch causal 对齐）；dropout 无偏性/位一致/数值门控；deterministic 多 split 10 次位一致；varlen uneven/MQA/causal 边界；手工 CSR gather 模式 fwd+bwd |
| test_20_topk_ops.py | 163 passed + 1 skip | fused topk 128 例网格精确值/索引（含 topk=33 非 2 幂）；head_size {8,32,256} 补充；块选择性质（内核同款 km 的门控 top-k 性质）；varlen sort vs CPU（含 INT32 极值）；CSR epilogue vs CPU 线程池参考；mean-pool fp16 48 例 + 零 seqlen 边界（bf16 条件注释跳过） |
| test_30_api.py | 20/20 | 公开入口/助手/autograd.Function/bert_padding；torch.library 自定义 op ×4 注册 + fake(meta) 分派；原始 op 直调与公开路径/autograd 位一致（fwd/bwd）；组合等价性位一致；chunk%64/softcap+dropout/fp32/dropout_p=1 错误契约 |
| test_40_exec_model.py | 31 passed + 2 xfail | warpSize=64 / 64KB smem 探针；hdim 覆盖网格 {32,59,64,80,96,111,128,160,192,224,256} 前向全过 + bwd {64,128,192} 全过（224/256 bwd dQ xfail）；前向位确定性；dense 行统计 |

数值余量（受控网格实测）：512² topk=4 稀疏 fwd fp16 maxdiff 0.00098–0.00195 vs
pytorch-ref 0.44–0.79（kernel 比 fp16 pytorch 参考更近 fp32 稀疏参考 ~250–800×）；
bf16 0.0049–0.0156；反向同量级（dV bf16 0.031 vs 0.535）；2048×1024 causal fwd
0.00195（pt-ref 0.79）。

**覆盖率结论**（四态清单见 `mars/reports/`）：
- 算子：**10/13 = 76.9%**（不支持 3：mean-pool bf16 / softcap / alibi；初判不支持 1
  待深挖：hdim224/256 bwd dQ，不计分母）→ [ops-coverage.md](mars/reports/ops-coverage.md)
- 函数 API：**18/23 = 78.3%**（不支持 5：bf16 pool / softcap / alibi / local-window /
  paged-KV；初判不支持 1 同上）→ [api-coverage.md](mars/reports/api-coverage.md)

### 历史验证（2026-12-18/19 基线移植，保留追溯）

- MoBA attn fwd+bwd（上游测试函数 + 上游门控）受控网格 **54/54 通过**；
- fused topk **128/128 通过**；triton mean-pool fp16 全过 / bf16 hcTriton 缺口；
- 手工 CSR block-causal 探针（128×128 双列块）匹配 `attention_moba_sparse_ref` 至
  fp16 舍入（0.05 阈上 0 行）。

### 测试覆盖明细

- 清单（四态）：`mars/reports/ops-coverage.md`、`mars/reports/api-coverage.md`；
- 测试代码（可复现）：`mars/tests/`（`run_all.sh` 一键；`tests/README.md` 用法）；
- 明细文档：`mars/docs/`（PORT-DIFF 适配 14 项、KNOWN-ISSUES、PORT-HISTORY、
  UPSTREAM-TRACK）；
- Runner 可复现门禁（§5A）：本表结论可由入库 runner 复现（2026-12-25 实跑确认，
  见「审计记录」与 PORT-HISTORY）。

### 审计记录

| 日期 | 场景 | 结论 | 误报定性 | 处理 |
|---|---|---|---|---|
| 2026-12-25 | 推送前全树审计（`mars-hpcc-github/scripts/audit.sh`，本轮功能测试闭环产物） | **AUDIT PASS**（六项：禁串/CI/运维信息/README GPU 型号/X 系型号全树/README SDK 版本号——零真命中） | 禁串扫描仅自然词误报（脚本已过滤）；`mzyuan-metax` 为白名单 org 名（clone URL 必含，判例库在案） | 源码注释 16 处 X 系型号引用泛称化为 htcore/Mars GPU 口径（纯注释改动、不影响二进制）；基准结果日志设备名泛称化（测试产物设备名泛称化纪律）；基准脚本设备名输出泛称化；复审计通过。记录入本小节 + PORT-HISTORY |
| 2026-12-31 | README 对齐推送前审计（分支 `docs/readme-align-105`，老板对齐令 item 105 轻整备批；全树 audit.sh + commit `--text`） | **AUDIT PASS**（六项零真命中；commit message 零命中） | 无脚本误报；人工红线 2 处：README 概述上游架构编号字面量（脚本检查面外）定性 §5.2 违规→清；`mzyuan-metax` clone URL 白名单→保留 | 概述散文段序号化（EN/CN）+ 架构编号字面量改「上游 32-lane/16x8x16 MMA 执行模型」表述 + 功能节补 293 例真实口径 + 版本表去 softcap/alibi（与 §2 不支持口径对齐）；复审计通过。记录入本小节 |

> 审计记录只入本小节或 ledger（`mars-hpcc-audit` §4）；README 不承载审计内容。

## 7. 已知限制/边界

- **hdim 224/256 反向 dQ 数值错误**（KI-MOBA-07，初判不支持待深挖）——调用方须知：
  head dim > 192 时勿依赖 dQ；前向/dK/dV 可用。
- **softcap/alibi 不可用**（KI-MOBA-06，上游 v2.0.0 同款行为）——softcap 会破坏结果
  而非报错；alibi 静默无效果。
- **mean-pool bf16 不可用**（KI-MOBA-01，工具链缺口）——topk 管线用 fp16。
- **chunk_size 须 64 倍数**进注意力内核（KI-MOBA-08）。
- hdim192/256 性能未调优（1–2 warp tile，KI-MOBA-02）；性能基线与优化空间评估见
  `mars/PERF.md`。
- local/window、paged-KV 公共 API 不暴露（上游 2.0.0 对齐）。

## 8. 相关技能

本地技能（不随仓推送）：`mars-hpcc-flash-moba`（项目专属）、`mars-hpcc-github`
（发布/目录/测试规范）、`mars-hpcc-offline-build`（离线底座）、`mars-hpcc-audit`
（审计门禁）、`mars-hpcc-block-sparse-attn`（同族执行模型经验）、
`mars-hpcc-gpu-specs` / `mars-hpcc-dev-cpp`（htcore 平台）。

## License

Preserves the upstream license — see [`LICENSE`](LICENSE)（BSD-3-Clause）.
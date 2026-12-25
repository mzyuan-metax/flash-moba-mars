# 真机环境快照（ENV）

flash-moba-mars 构建与验证所用的离线真机环境口径。**不含内网 IP / 凭据 / SSH 密码**
（红线）；与 `AGENTS.md` 的分工：本文件记环境事实，AGENTS.md 记约束、踩坑与过程。

## 硬件

| 项 | 值 |
|---|---|
| GPU | Mars GPU × 2（htcore 架构，64-lane warp，16x16x16 MMA） |
| 显存 | 64 GB HBM2e / 卡（可用 65120 MiB） |
| 每块共享内存 | 65536 B（`shared_memory_per_block` = `shared_memory_per_block_optin` = 64 KB，实测） |
| 计算能力 | CC 10.0（htcore） |

## 软件栈

| 组件 | 版本 / 路径 |
|---|---|
| HTHPCC SDK | 3.10.2.6（`/opt/hpcc`） |
| 编译器 | htcc（`/opt/hpcc/htgpu_llvm/bin`）+ cu-bridge（`/opt/hpcc/tools/cu-bridge`，nvcc/gnu → cucc 包装） |
| torch | 2.13.1+torch2.13.1-hpcc3.10.2.6（hpcc torch wheel，`~/fa-venv` site-packages） |
| Python | 3.12.11（`/opt/conda` base） |
| triton | 3.6.0+mars3.10.2.6（hcTriton 官方 wheel） |
| einops | 0.8.2 |
| pytest | 9.2.0（测试 venv 内） |

## venv 口径

- **构建 venv**：`~/fa-venv`（hpcc torch 所在；编译 wheel 用）。
- **测试 venv**：`~/venv-moba` —— `python -m venv --system-site-packages ~/venv-moba`
  自 fa-venv 解释器创建；安装 flash_moba wheel + triton/einops 离线轮子
  （`pip install --no-index`）。运行时需 `PYTHONPATH=~/fa-venv/lib/python3.12/site-packages`
  （hpcc torch 不在 venv-moba 的自动搜索路径上）+ `HPCC_PATH=/opt/hpcc`。
  `mars/tests/run_all.sh` 自动完成上述发现与 export。
- **隔离纪律**：测试依赖只装 venv-moba，不改动共享构建 venv。

## 环境变量（构建）

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export FLASH_MOBA_FORCE_BUILD=TRUE     # 跳过 GitHub 预编 wheel 下载
export FLASH_MOBA_LOCAL_VERSION=mars3.10.2.6   # 可选：+local 版本后缀
```

**HPCC_PATH 时序**：torch 的 hpcc 集成以 `HPCC_PATH` 为键，必须在 `import torch`
之前 export（测试侧由 `mars/tests/env_common.py` 自动保证）。

## 依赖安装来源

- 全部离线：轮子预先带入真机（wheelhouse），`pip install --no-index --find-links`；
- 安装脚本：`mars/scripts/install_deps.sh`（离线感知）；
- 精确版本：`mars/requirements.txt`（单一事实源）。

## 产物

- wheel：`flash_moba-2.0.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`
  （`FLASH_MOBA_LOCAL_VERSION=mars3.10.2.6` 时本地段 `+mars3.10.2.6`，PEP 440 例外保留 `+`）。

## GPU 使用纪律

- 测试前 `ht-smi` 查目标卡空闲；共享锁 `flock -w 7200 ~/.gpu-test.lock`（runner 自动获取）；
- 测毕复核释放（Process 段 `no process found`）；禁 `pkill -f` 模式匹配（按 PID 精确 kill）。
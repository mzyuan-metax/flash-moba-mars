# 快速上手（QUICK_START）

flash-moba-mars 的详细编译 / 验证 / 运行步骤。根目录 README 的「编译」「验证」「运行」
三节只保留可直接复制的代码块；需要细节时看本文件。

环境前提见 `ENV.md`（SDK / torch / venv 口径），依赖安装见 `scripts/install_deps.sh`
与 `requirements.txt`。

## 1. 编译（离线真机）

cu-bridge 编译链（nvcc/gnu 包装 → cucc → htcc）：

```bash
# 1) 编译器包装目录（一次性）：CUDA_HOME 直接指 cu-bridge 本尊或包装目录
export CUDA_HOME=$HOME/fa-cudir          # bin/nvcc, bin/gnu -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16                        # 16 核真机；编译限核降优先级另加 taskset/nice
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export FLASH_MOBA_FORCE_BUILD=TRUE        # 跳过 GitHub 预编 wheel 下载（离线必需）
export FLASH_MOBA_LOCAL_VERSION=mars3.10.2.6   # 可选：wheel 本地版本段

# 2) 构建 wheel（htcore 内核编译较重，建议 nohup/detached + 轮询日志）
cd flash-moba
python setup.py bdist_wheel -d dist
# 产物：dist/flash_moba-2.0.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
```

注意事项：

- `FLASH_MOBA_FORCE_BUILD=TRUE` 防 setup.py 走预编轮下载（air-gapped 必需）；
- htcc 拒绝的 nvcc 选项（`--expt-relaxed-constexpr` / `--expt-extended-lambda` /
  `--use_fast_math` / `--threads`）与 CUDA >= 11.7 门槛、`-gencode` arch 标志在
  `HPCC_PATH` 下由 setup.py 自动去除；cutlass 子模块要求同样跳过（用 SDK hctlass）；
- 编译限核：`taskset -c 0-7 nice -n 10 python setup.py bdist_wheel -d dist`
  （共享真机纪律）；
- `setup.py` 的 `lib_dir` 随 CUDA_HOME 目录层级解析——若链接期找不到库，核对
  `/opt/hpcc/lib` 软链（见 `mars-hpcc-offline-build` 技能已知坑）。

## 2. 安装（测试 venv）

```bash
python -m venv --system-site-packages ~/venv-moba     # 自 hpcc-torch venv 解释器创建
~/venv-moba/bin/pip install --no-index \
    --find-links <wheelhouse目录> \
    dist/flash_moba-2.0.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl \
    triton einops                                        # 运行依赖（离线轮子）
```

隔离纪律：测试依赖只装 venv-moba，不改共享构建 venv。

## 3. 验证（功能测试）

一键运行（GPU1 + 共享锁，runner 自动 export HPCC_PATH / PYTHONPATH）：

```bash
ht-smi | tail -12                          # 先查目标卡空闲
bash mars/tests/run_all.sh                 # 全量（5 个测试文件）
MOBA_SMOKE=1 bash mars/tests/run_all.sh    # 缩减冒烟网格（调试用）
```

测试覆盖（详见 `tests/README.md` 与 `reports/`）：

- **算子**：MoBA 注意力前向/反向（vs fp32 稀疏参考 + 上游 2x/3x 门控 + SDPA 独立对拍 +
  LSE 行统计）、fused block top-k（128 例精确对拍 + moba_verifier）、varlen sort、
  CSR epilogue、triton mean-pool（fp16；bf16 为已知 hcTriton 缺口）；
- **函数 API**：公开入口 / 助手函数 / autograd.Function / bert_padding /
  torch.library 自定义 op（注册 + fake/meta 分派）/ 原始 CUDA op 直调 /
  组合等价性 / 输出契约 / softcap/alibi/dtype 错误契约；
- **执行模型**：warpSize=64 与 64KB smem 探针、head dim 全覆盖网格
  {32,59,64,80,96,111,128,160,192,224,256}（HEADDIM_SWITCH 分派 + 逐 hdim tile
  重切分 + 16x16x16 MMA atom）、前向位确定性、dense 行统计。

单项直跑（调试）：

```bash
export HPCC_PATH=/opt/hpcc
export PYTHONPATH=mars/tests:~/fa-venv/lib/python3.12/site-packages
CUDA_VISIBLE_DEVICES=1 ~/venv-moba/bin/python -m pytest mars/tests/test_10_attn_ops.py -q
# 或单文件冒烟：
CUDA_VISIBLE_DEVICES=1 MOBA_ATTN_SMOKE=1 ~/venv-moba/bin/python mars/tests/test_10_attn_ops.py
```

## 4. 运行（Demo）

见 `samples/README.md`（一案例一文件夹：可运行入口 + 数据 + 真实运行结果）。

最小用法（变长打包 + MoBA 块稀疏注意力）：

```python
import torch
from flash_moba import flash_moba_varlen_func

# q/k/v: (total_tokens, nheads, headdim)；cu_seqlens: (batch+1,) int32 累计长度
out = flash_moba_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    moba_chunk_size=64,   # MoBA 块大小
    moba_topk=4,          # 每 query 块选择的 KV 块数
    causal=True,
)
```

## 5. 排错

| 现象 | 处置 |
|---|---|
| `import torch` 后 GPU 集成不生效 | HPCC_PATH 未在 import torch 前 export（时序坑） |
| `libhtomp.so: cannot open shared object file` | `LD_LIBRARY_PATH` 缺 `$HPCC_PATH/htgpu_llvm/lib` |
| 队列创建挂起（`htkwCreateQueueBlock ioctl ... timeout`） | 目标卡有外部负载——排队等待（flock / ht-smi 轮询），勿抢卡 |
| setup.py 尝试下载预编 wheel | 未设 `FLASH_MOBA_FORCE_BUILD=TRUE` |
| mean-pool bf16 编译失败（MLIR→LLIR） | 已知 hcTriton 缺口（KI-MOBA-01）——用 fp16（MoBA topk 管线默认） |
| 内核编译超时 | 调大 `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT`；编译限核 `taskset -c 0-7 nice -n 10` |
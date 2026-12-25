# 完整提示词（PROMPT）

flash-moba-mars 移植与维护的结构化提示词（完整约束版）。根 README「提示词」节为
精简可复制版；本文件为完整版。类似技能的结构化文档（不命名"技能"）。

---

## 任务：在 Mars HTHPCC 上移植 / 维护 flash-moba（MoBA 块混合注意力）

### 0. 会话门禁（先做）

加载技能（顺序）：`mars-hpcc-github`（总规范）→ `mars-hpcc-offline-build`（离线底座）
→ `mars-hpcc-audit`（审计门禁）→ `mars-hpcc-flash-moba`（项目专属）→ 平台技能按涉及面
（htcore MMA/执行模型涉 `mars-hpcc-gpu-specs` / `mars-hpcc-dev-cpp`）。读项目技能
「待验证 / 已知缺口」节，把可验证条目纳入本次工作。

### 1. 项目定位

- 上游：mit-han-lab/flash-moba 2.0.0（FlashMoBA — Mixture of Block Attention，
  FlashAttention-2 衍生 cute/cutlass 代码 + fused block top-k + triton mean-pool），
  BSD-3-Clause。
- 目标：Mars HTHPCC（htcore：64-lane warp、16x16x16 MMA、64KB smem/块、SDK cute 子集）。
- **深度移植**：改执行模型，不只是标识符（同 block-sparse-attn 家族）。
- 仓库：mzyuan-metax/flash-moba-mars，main 单分支 + tag v2.0.0。

### 2. 适配要点（14 项，详见 mars/docs/PORT-DIFF.md）

1. MMA atoms：`SM80_16x8x16_*` → `HPCC_16x16x16_*`（ThrID=64）；累加器直接作
   P@V A 操作数（m16n8 重排消失）。
2. 线程模型：`kNThreads = kNWarps*64`；warp 相对索引全改。
3. 行统计：共享行 4 lane（{r,r+16,r+32,r+48}）跨 lane 归约（Partialreduce64）；
   smem 每行单槽；reduce_sum 升级全跨 lane；移除 epilogue 二次 quad_allreduce。
4. gather tensor：SDK cute 缺 `make_gather_tensor`/`IndexedGather` →
   `gather_copy_to`/`gather_copy_from` helper；dQaccum atomicAdd 经 dQ MMA
   `partition_C`。
5. LDSM → DefaultCopy（SDK LDSM 模拟仅 lane<32）；warpcontiguousN → make_tiled_copy_B/C。
6. cp.async：Has_cp_async=false（SDK 同步模拟）。
7. smem 重切分：64KB/块，逐 hdim tile 表（fwd/bwd/topk）；hdim32 bwd 必须 kBlockM=128。
8. dQaccum/Oaccum gmem-copy grids 以 kNThreads 参数化。
9. dropout：16x16 tile philox，布局无关，offset 无 per-thread 项（fwd/bwd 模式一致）。
10. PTX 可移植：`mul.wide.u32 '=l'` → 64 位 C++ 乘法；`cvt.rn.relu` → 逐元素 ReLU。
11. `__grid_constant__` 不支持 → 参数按值传递。
12. cutlass → hctlass（SDK 移植；捆绑子模块不用）。
13. SDK cute API：`TiledMMA::tile_size_mnk<>()` 不存在 → `TiledShape_MNK`。
14. setup.py：FLASH_MOBA_FORCE_BUILD、htcc 拒绝选项去除、cu-bridge 编译链。

### 3. 编译（离线真机）

```bash
export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=16 PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export FLASH_MOBA_FORCE_BUILD=TRUE FLASH_MOBA_LOCAL_VERSION=mars3.10.2.6
taskset -c 0-7 nice -n 10 python setup.py bdist_wheel -d dist   # 编译限核降优先级
```

长任务 nohup+detached+轮询；ssh 命令短小（防超时）。

### 4. 功能测试（有什么测什么）

- 覆盖类别：**算子**（MoBA attn fwd/bwd kernel、fused topk、varlen sort、CSR
  epilogue、triton mean-pool）+ **函数 API**（三个公开入口、自定义 op、助手函数、
  autograd.Function、bert_padding、错误契约）。
- 数值对拍：vs fp32 稀疏参考（attention_moba_sparse_ref，上游 oracle）+ 上游门控
  （fwd ≤ 2x pt-ref 误差、dq/dk/dv ≤ 3x）+ torch SDPA 独立对拍 + LSE 行统计校验。
- 块选择管线逐环节：mean-pool → topk（精确值/索引）→ moba_verifier 性质 →
  CSR epilogue → 组合等价性（varlen_func == topk+attn）。
- 执行模型验证：warpSize=64 / 64KB smem 探针、hdim 全覆盖网格 {32..256 含非 8/32
  倍数}、前向位确定性、deterministic 多 split 反向。
- 测试代码入 `mars/tests/`（一键运行 run_all.sh、条件注释、HPCC_PATH 自动 export）；
  runner 改动后必须实跑（§5A 可复现门禁）。

### 5. 真机纪律

- GPU1（CUDA_VISIBLE_DEVICES=1）+ `flock -w 7200 ~/.gpu-test.lock`；测前 ht-smi 查
  空闲、测毕复核释放；禁 pkill -f（按 PID 精确 kill）；GPU0 外部服务勿动。
- HPCC_PATH 先于 import torch；libhtomp.so 在 $HPCC_PATH/htgpu_llvm/lib（LD_LIBRARY_PATH）。
- air-gapped：依赖离线轮子（pip --no-index）。

### 6. 报告与发布

- 四态清单（支持/不支持/初判不支持/转支持）入 `mars/reports/`；原因具体。
- README 中英双版（main 分支十节同口径）；AGENTS.md 承载约束/过程/审计记录。
- 红线：全树 GPU 型号→Mars GPU；README 禁 SDK 版本号；禁串（厂商标识子串级）；
  commit/notes 零版本号；audit.sh 门禁。
- 提交：Conventional Commits（test:/docs:/fix:，祈使句 ≤50 字符）；GitHub main +
  Gitee 镜像 + Projects 三 issue 回写。
- 三类反哺：项目技能 / 平台技能 / 规范技能（仅真机验证有效的通用结论）。

### 7. 已知缺口（开工前读，见各技能「待验证 / 已知缺口」节）

- mean-pool bf16：hcTriton MLIR→LLIR codegen 缺口（KI-MOBA-01）——用 fp16。
- hdim192/256：1–2 warp tile，性能未调优（KI-MOBA-02）。
- SDK cute 缺 make_gather_tensor（CUTLASS 3.5+）——gather_copy helper 替代（已落地）。
- LDSM 模拟仅 lane<32；htcc 无 `=l` asm 约束；cp.async 同步模拟。
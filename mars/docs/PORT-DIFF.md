# 相对上游差异（PORT-DIFF）

flash-moba-mars 相对上游 mit-han-lab/flash-moba **v2.0.0**（commit `e9f8481`，上游唯一
tag）的差异清单。原则：**改的是执行模型，不只是标识符**——上游 kernel 面向 NVIDIA SM80
（32-lane warp、16x8x16 MMA、LDSM、cp.async、gather tensor），本移植面向 Mars htcore
（64-lane warp、16x16x16 MMA、64KB smem/块、SDK cute 子集）。源码树保持上游原始结构，
适配集中在 `csrc/flash_moba`、`csrc/flash_topk`、`setup.py`。

## 一、htcore 执行模型适配（核心，14 项）

| # | 适配点 | 上游（SM80） | 本移植（htcore） | 位置 |
|---|---|---|---|---|
| 1 | **MMA atoms** | `SM80_16x8x16_F32F16F16F32_TN` / `..._BF16...`（ThrID=32） | `HPCC_16x16x16_F32F16F16F32` / `HPCC_16x16x16_F32BF16BF16F32`（SDK cute atoms，ThrID=64）；ALayout==BLayout==CLayout → QK^T 累加器直接作 P@V 的 A 操作数，m16n8 寄存器重排消失（`convert_layout_acc_Aregs` 恒等；bwd dQaccum 的 `(4,1,2)->(4,2,1)` reshape 移除） | `csrc/flash_moba/src/flash*.h` traits、`csrc/flash_topk` traits |
| 2 | **线程模型** | `kNThreads = kNWarps*32`；`tidx/32` 取 warp | `kNThreads = kNWarps*64`；warp 相对索引全改（`tidx/64`、mask 行 `lane%16`、列段 `lane/16`、dropout 块 16x32→16x16 tile 粒度） | 全部 kernel |
| 3 | **行统计（MoBA 重点）** | softmax row max/sum 按 NVIDIA quad 模式（4 个 per-lane 部分槽）归约 | 共享行的 4 个 lane（`{r, r+16, r+32, r+48}`，`Partialreduce64`）归约；shuffle 掩码加宽 64 位；smem 行统计布局改**每行单槽**——单槽装不下 4 个不同部分值，故 `reduce_sum` 从 thread-local partial 升级为全跨 lane 归约，并移除 epilogue 对 row_sum 的第二次 `quad_allreduce_`（否则已归约的和被乘 4）；4 lane 持有相同归约结果，smem 开销减半 | `flash_fwd_kernel.h` / `flash_bwd_kernel.h` / softmax 工具 |
| 4 | **gather tensor 替代** | `make_gather_tensor`/`IndexedGather`（CUTLASS 3.5+ 特性）经缓存索引列表 gather Q/dO/Otmp/dQaccum 行 | **SDK cute 缺 `make_gather_tensor`/`IndexedGather`**——用可移植的 `gather_copy_to`/`gather_copy_from` helper 替代（按 chunk 经 partitioned identity tensor 做 gmem 寻址，保留上游 predication 语义）；dQaccum `atomicAdd` 经 dQ MMA 自身 `partition_C` of identity tensor 寻址（16x16 atom 布局精确），跳过块索引列表外的行（其 accum 槽为 padding，从不读） | `flash_moba/src/` gather helper |
| 5 | **smem 拷贝** | LDSM（`ldmatrix`）atoms；`warpcontiguousN` copy helper（硬编码 m16n8 ValLayout=2） | LDSM atoms → `DefaultCopy`（SDK 的 LDSM 模拟只服务 64-lane warp 的 lane<32）；转置 V/K/PdS 操作数用 atom-based 转置 smem 视图；`warpcontiguousN` → 普通 `make_tiled_copy_B/C` | `flash_fwd_kernel.h` / `flash_bwd_kernel.h` |
| 6 | **cp.async** | `Has_cp_async = true`，`cp_async_fence/wait` 流水 | `Has_cp_async = false`（SDK 同步模拟 cp.async）；`cp_async_fence/wait` 退化为 no-op | kernel traits |
| 7 | **smem 重切分** | SM80 100KB+ smem/块下的 tile 选择 | 64KB smem/块（实测 `shared_memory_per_block` = `shared_memory_per_block_optin` = 65536）——全部 fwd/bwd/topk tile 逐 head dim 重选：fwd hdim32 `(128,64,4)`、hdim64 `(64,{64,128},4)`、hdim96 `(64,64,4)`、hdim128 `(64,32,4)`、hdim192 `(32,32,2)`、hdim256 `(16,32,1)`；bwd hdim32 `(128,64,4)`、hdim64 `(64,64,4)`、hdim96 `(64,32,2)`、hdim128 `(64,32,4)`、hdim192 `(32,32,2)`、hdim256 `(16,32,1)`——均 V-in-regs 无双缓冲；hdim32 bwd 保留 `kBlockM=128`（`kBlockM=64` 使 gmem-copy atom 退化为单 M-pass（ATOM_M=1），htcore 上反向梯度错误） | `flash_*_launch_template.h` |
| 8 | **dQaccum/Oaccum gmem-copy grids** | NVIDIA 固定 8/16 线程枚举 | 以 `kNThreads` 参数化（列数 `kBlockKSmem/4`，一趟 copy 恰好覆盖一个 swizzle atom 宽度）——gcd 变体破坏 swizzled smem Otmp tile 上 `partition_S` 的 swizzle 兼容性，已回退 | `flash_bwd_kernel.h` |
| 9 | **dropout** | philox 按 16x32 列组键控 + `set.le.u32.f16x2` f16x2 比较（htcore 不支持）+ philox offset 含 per-thread 项 | 逐元素 philox 按每个元素的 16x16 tile 与 tile 内列位置键定——布局无关，前向/反向复现相同模式（philox `offset` 无 per-thread 项）；`mul.wide.u32` 的 `'=l'` asm 约束（philox `mulhilo32`）→ 64 位 C++ 乘法 | `csrc/flash_moba/src/dropout.h` |
| 10 | **PTX 可移植性** | `mul.wide.u32`（`=l` 约束）、`cvt.rn.relu.*.f32` | htcore 不支持的指令 → 可移植 C++：64 位 C++ 乘法；逐元素 ReLU + convert | `philox.cuh` / softmax 工具 |
| 11 | **`__grid_constant__`** | kernel 参数 `__grid_constant__` 传递 | htcc 不支持 → kernel 参数按值传递（`KERNEL_PARAM_MODIFIER` 置空） | `flash.h` / launch 模板 |
| 12 | **cutlass → hctlass** | 捆绑 `csrc/cutlass` 子模块 | SDK CUTLASS 移植 `hctlass`（`/opt/hpcc/include`）；捆绑子模块不使用（子模块要求跳过） | 全部 include、`setup.py` |
| 13 | **SDK cute API 差异** | `TiledMMA::tile_size_mnk<>()` | SDK cute 无此方法 → 用 `TiledShape_MNK` 成员 | launch 模板 |
| 14 | **setup.py 构建适配** | CUDA>=11.7 门槛、`-gencode` arch、`--expt-relaxed-constexpr`/`--expt-extended-lambda`/`--use_fast_math`/`--threads`、cutlass 子模块要求、GitHub 预编 wheel 下载 | `HPCC_PATH` 下经 cu-bridge（nvcc→cucc→htcc）：htcc 拒绝的 nvcc 选项与 arch 标志去除；`FLASH_MOBA_FORCE_BUILD=TRUE` 跳过预编轮下载；cutlass 子模块要求跳过 | `setup.py` |

## 二、API 面与上游对照（行为差异取证）

| 项 | 上游 v2.0.0 | 本移植 | 取证 |
|---|---|---|---|
| 公开函数签名 | `flash_moba_attn_varlen_func` / `flash_topk_varlen_func` / `flash_moba_varlen_func` | **逐字一致**（含默认值；两版均不暴露 `window_size`） | 接口文件 diff |
| dropout（`dropout_p>0`） | API 允许（`FLASHMOBA_DISABLE_DROPOUT` 宏未定义时编译启用；上游测试以 parametrize 禁用） | 同左，且 dropout 路径真机可用（16x16 tile philox 适配，fwd/bwd 模式一致，无偏性实证） | 源码 `#ifdef` 上下文 + 真机测试 |
| softcap | **前向语义破坏**：params 把 softmax 尺度替换为 softcap，但前向 launch 模板硬编码 `Is_softcap=false` → tanh 限幅未应用（上游同款）；API 不报错 | 同左（忠实保持）；真机取证 out(softcap=50) != out(softcap=0) 且不匹配正确 softcap 参考 | launch 模板逐行核对 + 真机行为测试 |
| alibi | **前向无效果**：前向 launch 模板硬编码 `Has_alibi=false`（上游同款）；API 不报错 | 同左；真机取证 out(alibi) == out(no alibi)（逐位不变） | launch 模板逐行核对 + 真机行为测试 |
| head dim 非 32 倍数 | `FLASHMOBA_DISABLE_UNEVEN_K` 未定义 → 无 `d == d_rounded` 门控；HEADDIM_SWITCH 上取整 {32,64,96,128,192,256} + predication | 同左；d ∈ {59,80,111,160} 等非 32 倍数前向/反向实测可用；**d=224/256 前向/dK/dV 可用但反向 dQ 数值错误**（KI-MOBA-07，初判不支持待深挖；上游活动网格亦止于 160） | 源码 + 覆盖网格 + probe2 定界 |
| local/window attention | 公共 API 不暴露（docstring 残留描述，签名无 `window_size`；内部 window 固定全窗） | 同左 | 签名 diff |
| softcap+dropout 组合 | `TORCH_CHECK` 拒绝（"Softcapping does not support dropout for now"） | 同左（无条件门控保留） | 源码 + 错误契约测试 |
| paged-KV | `page_block_size` 内部参数，公共 API 不暴露 | 同左 | 源码 |
| chunk_size（lg_block_n）约束 | 注意力内核要求 64 的倍数（"n_lg_block_dim must be a multiple of 64"）；topk 内核接受任意 chunk | 同左 | 错误契约测试（KI-MOBA-08） |
| softmax_scale 语义 | 公开路径 None → 1/√headdim；原始 op 按字面取值（0.0 非"用默认"哨兵） | 同左 | 真机对拍（raw 须显式传 1/√d 才与公开路径位一致） |

> 注 1：上游 README/测试以 parametrize 关闭 softcap/alibi/local（`[0.0]`/`[False]`），
> 并非 API 门控。本移植真机取证确认：softcap 前向把 softmax 尺度替换为 softcap 但
> tanh 限幅未应用（语义破坏）、alibi 前向无效果、local 不暴露——三者均记「不支持」
> （原因具体，见 `mars/reports/` 与 KNOWN-ISSUES KI-MOBA-06/08）。
> 注 2：旧版 AGENTS 表述「softcap/alibi gated off in flash_moba_api.cpp」不准确：
> API 层 `TORCH_CHECK` 门控为编译期宏（未定义 → 不报错），实际行为是前向 launch
> 模板硬编码忽略参数（静默）。2026-12-25 取证修正。

## 三、上游 main 领先项（未同步，见 UPSTREAM-TRACK）

上游 main（`39d9ac0`）在 v2.0.0 之后有 4 个提交：paper 链接更新、sm8x 上
HeadDim=128 前向 shared-memory OOM 修复、sm8x 上 `lg_block_m` 上限 512。本移植的
smem 重切分（适配点 7）已按 htcore 64KB 约束自行解决同类问题（hdim128 fwd
`(64,32,4)`），Python 侧 `decide_lg_block_m` 与上游 2.0.0 一致未动。是否跟进上游
main 见 `UPSTREAM-TRACK.md`。

## 四、未改动面

- 上游测试代码（`tests/`）原样保留（本移植新增测试在 `mars/tests/`，不回写上游树）；
- `flash_moba/` Python 包源码零改动（接口/工具/autograd 包装与上游逐字一致）；
- `csrc/cutlass` 子模块声明保留（不使用）；
- LICENSE（BSD-3-Clause）与上游引用（bibtex）保留。
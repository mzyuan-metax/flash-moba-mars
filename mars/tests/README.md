# flash-moba-mars 功能测试套件（mars/tests/）

一键运行（真机，GPU1 + 共享锁）：

```bash
bash mars/tests/run_all.sh          # 全量
MOBA_SMOKE=1 bash mars/tests/run_all.sh   # 缩减冒烟网格
```

## 环境要求

- 真机 Mars GPU（ht-smi 查空闲；runner 自动 `flock` 共享锁
  `$HOME/.gpu-test.lock`，`MOBA_GPU_LOCK_FILE` 可改）；
- `HPCC_PATH`（默认 `/opt/hpcc`，**先于 import torch** —— runner 与每个
  测试文件经 `env_common.py` 自动 export）；
- 测试 venv（默认 `$HOME/venv-moba`，`--system-site-packages` 自 hpcc-torch
  venv 解释器创建）+ hpcc-torch venv site-packages 自动追加
  （默认 `$HOME/fa-venv`，`MOBA_TORCH_VENV` 可改）；
- 已安装 `flash_moba` wheel（`flash_moba-2.0.0+...`）与 `triton`、`einops`。

## 测试文件

| 文件 | 覆盖 | 内容 |
|---|---|---|
| `test_00_env.py` | 门禁 | 版本/设备/扩展模块/微 kernel 冒烟 |
| `test_10_attn_ops.py` | 算子 | MoBA 注意力前向/反向 vs fp32 稀疏参考（上游 2x/3x 门控）、SDPA 独立对拍、LSE 行统计校验、手工 CSR gather 模式、dropout 数值契约、deterministic 多 split 反向、GQA/MQA、varlen/padding、causal 对齐 |
| `test_20_topk_ops.py` | 算子 | fused block top-k vs torch 参考（128 例网格，精确值/索引）、moba_verifier 块选择性质、varlen sort vs CPU、CSR epilogue、triton mean-pool fp16（bf16 为已知 hcTriton 缺口，条件注释跳过） |
| `test_30_api.py` | 函数 API | 公开入口/助手函数/autograd.Function/bert_padding、torch.library 自定义 op 注册 + fake(meta) 分派、原始 CUDA op 直调与公开路径位一致、组合等价性（varlen_func == topk+attn）、输出契约、softcap/alibi/dtype 错误契约 |
| `test_40_exec_model.py` | 执行模型 | warpSize=64 / 64KB smem 探针、head dim 全覆盖网格 {32..256 含非 8 倍数}（HEADDIM_SWITCH 分派 + 逐 hdim tile 重切分 + 16x16x16 MMA atom）、前向位确定性、dense 行统计 |

## 判读

- 全绿 = 覆盖清单（`mars/reports/`）中「支持」项的实测依据；
- 失败时日志在 `mars/tests/logs/<test>.log`（不入库）；
- `MOBA_ATTN_SMOKE` / `MOBA_TOPK_SMOKE` / `MOBA_POOL_SMOKE` / `MOBA_EXEC_SMOKE`
  单独缩减对应网格（调试用）。

## 维护

- 新增用例：保持「一键运行 + 条件注释（已知缺口注明原因与 KNOWN-ISSUES 编号）
  + HPCC_PATH 自动 export」三要素；
- runner 改动后必须实跑一遍（§5A runner 可复现门禁）；
- 参考：根目录 `AGENTS.md` §6 验证状态、`mars/docs/KNOWN-ISSUES.md`。
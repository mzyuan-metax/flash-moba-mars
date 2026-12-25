# mars/samples/ — Demo 案例

一案例一文件夹：可运行入口 + 输入数据 + 真实运行结果 + 案例 README。

## 案例清单

| 案例 | 说明 | 运行 |
|---|---|---|
| [moba_varlen_demo/](moba_varlen_demo/) | 变长打包 MoBA 块稀疏注意力端到端：数据驱动 top-k 块选择统计 + 固定模式数值契约对拍（vs fp32 稀疏参考）+ 反向 + 组合入口位一致 | `bash moba_varlen_demo/run.sh` |

## 运行前提

- 测试 venv（flash_moba wheel + triton + einops，见 `../ENV.md`）；
- Mars GPU 空闲（run.sh 自动获取共享锁，`CUDA_VISIBLE_DEVICES` 默认 1）；
- `HPCC_PATH` 自动 export（默认 `/opt/hpcc`）。

## 约定

- 案例结果文件（`result.txt`）记录一次真机运行的真实输出（非模板）；
- 案例须真实可运行、可复现（固定 seed）；
- 根 README「运行（Demo）」节引用本目录。
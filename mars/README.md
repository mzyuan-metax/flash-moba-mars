# mars/ 目录说明

本目录存放 flash-moba-mars 移植项目的全部新增文件（上游源码树保持原始结构不动）。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.md` | 本文件：mars/ 目录总说明 |
| `QUICK_START.md` | 快速上手：详细编译 / 验证 / 运行步骤（根 README 只留代码块） |
| `ENV.md` | 离线真机环境快照（SDK / 驱动 / toolchain / 环境变量 / venv 口径） |
| `PERF.md` | 性能基准与优化台账（SDK 同口径基线、实测绝对值、块稀疏收益、优化空间评估） |
| `PROMPT.md` | 完整提示词（README「提示词」节入口的结构化文档） |
| `requirements.txt` | 本项目运行依赖精确版本（单一事实源；SDK 版本保留） |
| `README.orig.md` | 上游 README.md 备份（移植不覆盖上游文档） |
| `docs/` | 项目文档：`PORT-HISTORY.md`（版本移植记录 + 转支持记录 + 反哺去向）、`KNOWN-ISSUES.md`（已知问题与规避）、`PORT-DIFF.md`（相对上游差异：htcore 执行模型适配清单）、`UPSTREAM-TRACK.md`（上游同步追踪）、逐项清单与测试脚本用法 |
| `reports/` | 测试覆盖率清单（四态）：`ops-coverage.md`（算子）、`api-coverage.md`（函数 API） |
| `benchmarks/` | 性能基准脚本与原始结果数据（`results/`） |
| `samples/` | demo 案例（一案例一文件夹，自带 README 与真实运行结果） |
| `tests/` | 功能测试代码（一键运行 `run_all.sh`，可复现；详见 `tests/README.md`） |
| `scripts/` | `install_deps.sh`（离线感知依赖安装）等脚本 |

## 与根目录 README / AGENTS.md 的分工

- **根 `README.md` / `README_CN.md`**：仓库门面（十节规范），只放面向用户的入口命令与
  覆盖率结论；禁 SDK 版本号 / GPU 型号 / 审计记录。
- **根 `AGENTS.md`**：约束、条件、过程描述的标准载体（构建细节、踩坑、验证状态、
  已知限制、审计记录、mars 版本标识）。
- **`mars/`**：可复现的测试代码、性能原始数据、逐项清单与移植文档。

## 维护技能

本目录结构与维护遵循以下本地技能（技能不随仓推送）：

- `mars-hpcc-github` —— 目录规范 / README 十节 / 测试报告四态 / 发布红线（总规范）；
- `mars-hpcc-offline-build` —— 离线真机编译与验证底座；
- `mars-hpcc-audit` —— 红线审计门禁；
- `mars-hpcc-flash-moba` —— 本项目专属约定（执行模型适配、验证口径）；
- 平台技能按涉及面：`mars-hpcc-gpu-specs` / `mars-hpcc-dev-cpp`（htcore MMA / 执行模型）。
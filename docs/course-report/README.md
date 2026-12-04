# Agent-HPO 课程交付与复现

课程选题 W14-A 关注 Agent Loop、MCP 和 Tool Runtime。项目用机器学习调参实现从数据检查、工具发现、规划、审批到后台训练和独立评分的完整链路。

| 交付 | 文件 |
| --- | --- |
| 实验分析 | [实验总结](experiment-summary.md) · [实验手册](../course-experiments.md) |
| 中文论文 | [PDF](report-zh.pdf) · [LaTeX](report-zh.tex) |
| English paper | [PDF](report-en.pdf) · [LaTeX](report-en.tex) |
| 中文课堂汇报 | [HTML 幻灯片](presentation.html) · [PDF 提交版](presentation-zh.pdf) |
| 正式 Benchmark | [冻结协议](../evidence/benchmark-formal-20261204/protocol.json) · [逐轮结果](../evidence/benchmark-analysis-20261205/benchmark-summary.json) · [分组 CSV](../evidence/benchmark-analysis-20261205/benchmark-groups.csv) |

HTML 可离线打开，方向键或页面按钮翻页，支持全屏。课程报告按说明采用 IEEE 双栏 A4 结构，包含摘要、相关工作、设计、实验、结论、分工和引用。团队分工按仓库的 [CONTRIBUTING](../../CONTRIBUTING.md) 记载。

## 快速验证

从项目根目录创建 Python 3.11 虚拟环境，安装 [requirements.lock.txt](../../requirements.lock.txt)，按需安装 [CPU boosting 依赖](../../requirements-boosting.txt)。启动 Dashboard 和验证环境的步骤见[项目 README](../../README.md)。PostgreSQL 连接、LLM API 凭据与云端 SSH 授权通过本地配置提供。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-boosting.txt
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_12_benchmark_inputs.py tests/test_11_cloud_worker.py tests/test_05_tool_runtime.py tests/test_05_agent.py
.\.venv\Scripts\python.exe -B scripts/05_agent.py --demo iris --mode scripted
```

从提交的证据重算 90 个 Run 的分组汇总，不需要调用 LLM 或连接矩池云。指定一个此前不存在的输出目录。

```powershell
.\.venv\Scripts\python.exe -B scripts/19_summarize_benchmark.py docs/evidence/benchmark-formal-20261204 tmp/benchmark-analysis-check
```

## 重新运行外部 Benchmark

1. 从 Kaggle 下载 `home-data-for-ml-course.zip` 和 `spaceship-titanic.zip`，核对[数据清单](../evidence/benchmark-data-prepared-20261204.json)中的 SHA-256。这两项按固定的 MLAgentBench 原表顺序划分。
2. 下载[固定版本的 DSBench 数据归档](https://huggingface.co/datasets/liqiang888/DSBench/resolve/1196d6553ec200e1262841efc89cda5954ffe89f/data_modeling/data.zip)。按[预检](../evidence/benchmark-preflight-20261204.json)核对压缩包及各文件 SHA-256。从归档提取清单列出的 `data_resplit` 与 `answers` 文件到预检工作区的 `dsbench` 目录。保留相对目录结构。
3. 将[复现输入元数据](../evidence/benchmark-repro-inputs-20261205/)中的 `dsbench-compatibility.json` 与 `dsbench/source-manifest.json` 按原相对路径复制到预检工作区。运行 [16_prepare_benchmark_data.py](../../scripts/16_prepare_benchmark_data.py)。其参数 `--preflight` 为预检工作区，`--kaggle` 为两个 Kaggle 压缩包所在目录，`--output` 为新路径。准备后核查 `partition_counts`、模型输入指纹与独立评分标签指纹。
4. 按[评分器清单](../evidence/benchmark-repro-inputs-20261205/scorers-manifest.json)取得固定脚本，核对 SHA-256 并恢复各自引用的路径。运行 [17_run_benchmark.py](../../scripts/17_run_benchmark.py) 前，按数据清单 `workspace_path` 放置已核验文件，或在专用复现工作区修改这些路径。评分端独立保管 `scorer-only` 文件，拟合 Worker 只需要输入文件。
5. 依据[项目的矩池云说明](../../README.md)同步 Worker 版本。跑批脚本的实例编号与任务分配对应本次实验。替换新实例时，同步更新脚本中的实例映射和工作区相对路径，记录新配置和数据指纹。实例应有至少 4 个 CPU Worker 槽位。为 App 与 Optuna 配置独立数据库并使用脚本创建的隔离 Schema。试跑后按 `--phase formal --instance <当前实例 ID> --output <新目录>` 启动正式任务。重新运行会消耗云端计算和 LLM Token。

已保存的原实验日志与逐轮账本可在 [benchmark-formal](../evidence/benchmark-formal-20261204/) 查阅。[19_summarize_benchmark.py](../../scripts/19_summarize_benchmark.py)按原始记录重算分组描述统计。原始比赛数据、独立评分标签和逐行提交预测从各自数据来源或本地制品取得。

## 构建报告与汇报

在本目录使用含 IEEEtran 和 xeCJK 的 TeX Live。中文稿使用宋体，英文稿使用 Times New Roman，两个引擎输出均为 A4。

```powershell
xelatex -interaction=nonstopmode -halt-on-error report-zh.tex
xelatex -interaction=nonstopmode -halt-on-error report-zh.tex
xelatex -interaction=nonstopmode -halt-on-error report-en.tex
xelatex -interaction=nonstopmode -halt-on-error report-en.tex
```

HTML 的打印样式定义为 16:9，每个版面一页。可用 Edge 或 Chrome 打开 `presentation.html` 后打印为 PDF，启用背景图形并关闭浏览器页眉页脚。

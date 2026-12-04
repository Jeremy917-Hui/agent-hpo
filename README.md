# ReAct 与 MCP 工具运行时 · 以机器学习调参为例

公开仓库：[Jeremy917-Hui/agent-hpo](https://github.com/Jeremy917-Hui/agent-hpo)。

Windows Local Mode。采用 Python、FastAPI、原生 Dashboard、可配置的阿里云商用模型、自定义 ReAct、MCP、Optuna 与独立 Worker。架构和正式实验设计见 [完整项目开发说明书 V2.0](Machine%20Learning%20HPO%20Agent%20完整项目开发说明书%20V2.0.md)。

**课程选题 W14-A** 研究 Agent 跨进程调用工具时，如何发现接口、校验参数、验证身份和权限，并在响应超时后安全重试。机器学习调参提供一个会创建后台任务的真实场景。

课程交付见[报告与复现入口](docs/course-report/README.md)。[正式实验总结](docs/course-report/experiment-summary.md)汇总协议与故障测试、Worker 并行和六项外部任务结果。

**当前进度（2026-12-04）** Dashboard 自动识别 CSV 分隔符。已实现商用模型规划、MCP 调用、审批、多 Worker 调参和报告。Dashboard 支持从验证结果继续规划最多 10 轮，锁定最终配置后进行独立测试。实验记录与复现命令见 [课程对照实验](docs/course-experiments.md)。可下载 [HTML 项目演示](docs/project-tour.html) 后用浏览器打开。

**当前执行基础** 本机使用 PostgreSQL 的 App 数据库和独立 Optuna 数据库。单个 Run 使用一个 Study 与全局 Trial 预算，多个本地 Trial Worker 并发领取。CSV、模型文件和报告仍保存在本机。启动、迁移和验收见 [PostgreSQL 与多 Worker](docs/postgresql.md)。

## 用户入口

- [Dashboard](http://127.0.0.1:8000/) 是主要用户入口，包含目标列反馈、审批与 Skill 选项、Study、Worker 心跳、工具记录和报告。模型目录默认按任务收起。矩池云算力支持 CPU/GPU、区域、型号和库存筛选。
- MLflow UI 是可选的辅助实验管理界面，由 Dashboard 详情页跳转，查看指标、参数、Artifact 和实验对比。
- [Swagger UI](http://127.0.0.1:8000/docs) 使用随项目分发的本地资源，可离线打开。需要调用受保护接口时，在 Authorize 中填本地操作令牌。

MLflow 接入契约及实验指标见 [完整项目开发说明书 V2.0](Machine%20Learning%20HPO%20Agent%20完整项目开发说明书%20V2.0.md)。PostgreSQL 和 MatPool MCP 在后端运行。

## Dashboard 追踪与审批

- 保存分类目标列后，Dashboard、规划入口和 MCP 共用同一套就绪检查，反馈列名、问题和可供核实的候选标签列。已选目标缺失、只有一个类别、类别超过 50 或任一类别样本不足时，本次规划不调用商用模型。数字编码（例如 0/1）只要满足分类标签条件，仍可运行。若模型草案选错列，ReAct 可以按约定重试草案，或返回 `NEEDS_INPUT` 让用户确认目标。
- 模型目录与 MCP 读取同一个注册表。任务筛选会显示实际可训练的条目数，参数可切换易读视图和原始 JSON。
- 「运行前由我确认」默认开启。关闭后，方案只有满足本地 CPU 单线程、声明内存不超过 512 MiB、搜索时限不超过 600 秒、最多 12 个 Trial，才会由 Dashboard 自动提交。操作令牌、方案版本、幂等检查和用户已保存的目标列仍必需。
- 「使用 Skill 指南」为商用模型开启四个版本化规划技能。固定回复的 Iris 演示继续使用同一组回复。实验详情展示审批方式、Skill 版本、工具调用摘要、Study、Worker 状态、更新时间和 Trial 分布。

MLflow 是可选服务。可在现有环境安装追踪客户端，再在项目 `.env` 中开启本地追踪：

```powershell
.\.venv\Scripts\python.exe -m pip install mlflow-skinny==3.18.0
```

```dotenv
HPO_MLFLOW_TRACKING_URI=local
HPO_MLFLOW_UI_URL=http://127.0.0.1:5000
```

重启后端后，在已完成的实验中选择「同步到 MLflow」。父 Run、Trial 子 Run、参数、指标和模型文件分别通过标签关联；同一 Run 再次同步复用现有记录。实际存储位于 `data/tracking/`，与 App DB 和 Optuna DB 独立。需要 MLflow UI 时，用安装了完整 `mlflow==3.18.0` 的独立环境执行以下命令，路径按实际项目目录调整。团队也可把 `HPO_MLFLOW_TRACKING_URI` 和 `HPO_MLFLOW_UI_URL` 指向同一个受信任追踪服务。

```powershell
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///E:/agent-hpo/data/tracking/mlflow.db --default-artifact-root file:///E:/agent-hpo/data/tracking/artifacts --no-serve-artifacts
```

矩池云使用 MatPool Desktop 的本机 MCP 服务。先登录客户端，在偏好设置开启 MCP 并保留只读模式。在项目 `.env` 加 `HPO_MATPOOL_MCP_ENABLED=1` 后重启，输入本地操作令牌，再到「外部服务」发现并调用资源查询。第一版固定连接 `127.0.0.1:9033/mcp`。没有只读标注时，可通过 `HPO_MATPOOL_RESOURCE_TOOLS` 填写人工核实的查询工具名，以逗号分隔。[矩池云客户端官方说明](https://www.matpool.com/supports/use-matpool-desktop)

需要验证已租实例的 SSH 时，在「矩池云算力 → 已租实例的 SSH 连接」选择运行中的实例。该入口经操作令牌授权，使用客户端开放的终端工具完成认证和会话清理。实例密码仍由矩池云客户端保管。具体步骤见[矩池云实例的 SSH 验证](docs/postgresql.md#矩池云实例的-ssh-验证)。

已配置矩池云 Worker 后，可在 Dashboard 生成方案前选择「训练位置」。实验仍在本机审批和记录，所选云机负责训练和评估。首次部署和 Iris 实测见[本地 Dashboard 与矩池云 Worker](docs/postgresql.md#本地-dashboard-与矩池云-worker)。

## 环境与启动

Python 3.11.4，虚拟环境位于 `E:\agent-hpo\.venv`。现有 Python 无需重装。Node.js、Docker、PostgreSQL 不是 M0/M1 的运行条件。

```powershell
cd E:\agent-hpo
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000>，健康检查 <http://127.0.0.1:8000/health>，接口文档 <http://127.0.0.1:8000/docs>。Ctrl+C 停止服务。也可运行 `powershell -ExecutionPolicy Bypass -File .\scripts\01_start.ps1`。这是仅监听回环地址的单用户本地应用，不作为公网服务部署。

依赖安装与测试（无需激活环境）：

```powershell
cd E:\agent-hpo
$env:TEMP='E:\agent-hpo\tmp'
$env:TMP=$env:TEMP
$env:PIP_CACHE_DIR='E:\agent-hpo\.cache\pip'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

重建环境用 `python -m venv E:\agent-hpo\.venv`，仅在该目录尚不存在时执行。`requirements.txt` 固定直接依赖，`requirements.lock.txt` 保留原 M0–M3 版本并追加 M4 依赖；精确复现可安装 lock 文件。不要覆盖已有环境。测试产物默认保存在 `tmp/tests/`，可用 `AGENT_HPO_TEST_ROOT` 指定外部目录，不会自动删除。

安装可选的 CPU 模型依赖后，注册表新增 XGBoost 和 LightGBM 的分类与回归估计器。已有的 scikit-learn 模型可继续独立运行。安装后重启 Dashboard 后端与 Worker。云端使用 `scripts/11_prepare_matpool_worker.py` 同步并检查训练依赖版本。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-boosting.txt
```

当前电脑的旧版 pip 通过既有代理访问 PyPI 时出现 TLS 中断，直连又出现下载超时。首次安装已通过官方 HTTPS 下载并核对 PyPI SHA256 后缓存 wheel，由 pip 离线校验依赖关系；没有关闭证书校验或修改全局代理。如在线安装受阻，当前机器可直接复用缓存：

```powershell
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .cache\wheels -r requirements.lock.txt
```

环境实测：Windows 11 家庭版 64 位（10.0.26200），Ryzen 7 5825U / 8 核 16 线程，RAM 15.31 GiB，检查时可用约 3.50 GiB。E 盘初始剩余 77.98 GiB。Git 2.56.0.windows.4、Node.js 24.22.1 可调用（来自 Codex 附带运行时）；npm 不在 PATH。Docker CLI 不在 PATH，存在已停止的 Docker 服务且原服务路径文件未找到，因此不视为可用。PostgreSQL CLI、服务、常见路径及注册表中未发现可用安装。本阶段无需修复或安装它们。SQLite 3.42.0 来自 Python 标准库。

## 模块与路径

- `app/config.py`：从项目 `.env` 和进程环境读取配置，进程环境优先；集中解析路径和资源限制。
- `app/main.py`：应用工厂、生命周期、HTTP 路由、同源写入检查、JSON 日志。
- `app/dataset_api.py`：数据集 HTTP 接口、流式接收及上传大小校验。
- `app/datasets.py`：CSV 检查、不可变入库元信息、SQLite 索引与目标列持久化；HTTP 和 MCP 共用。
- `app/agent/`、`app/mcp_server.py` 提供可配置的模型客户端、ReAct、工具契约和本机 MCP stdio。
- `app/templates/`、`app/static/`：同源 Dashboard，无 Node 构建流程和外部 CDN。
- `tests/`：里程碑验收；`scripts/01_start.ps1`、`scripts/02_test.ps1`：运行入口。
- `data/datasets/`：原始数据及元信息；`data/db/app.db`：应用元数据库；`data/runs/`：后续实验结果。
- `logs/backend.jsonl`：追加写入的结构化日志；`.cache/pip/`、`tmp/`：依赖缓存和项目临时文件。

默认根目录由源码位置推导，可通过 `.env.example` 中的 `PROJECT_ROOT`、`DATA_DIR`、`LOG_DIR` 调整。没有 `.env` 也可运行；需要配置时自行从示例创建。模型 API Key 保存在后端 `.env`，该文件和所有运行数据均被 Git 忽略。启动时检查至少 2 GiB 空间，不够则拒绝启动。

## M1 数据集使用与边界

1. 启动后在 Dashboard 选择 `examples/01_分类演示.csv`，点击“上传并检查”。该文件是小规模合成样例，仅用于验证交互，不代表真实业务效果。
2. 查看行列数、原始重复行数量、字段类型、缺失值及前 20 行预览。
3. 选择 `target` 并保存；刷新或重启后选择仍保留。聚类、降维可以清空目标列。
4. 展开“数值摘要与文件信息”查看均值、样本标准差、范围、SHA256 和目标列分布。

上传上限默认为 1 GiB，可通过 `MAX_UPLOAD_MB` 按 MiB 配置。可选的行数和列数限制通过 `MAX_DATASET_ROWS` 和 `MAX_DATASET_COLUMNS` 配置。支持 UTF-8、GB18030、带 BOM 的 UTF-16/32。Dashboard 自动识别逗号、分号、制表符和竖线，API 保留显式指定分隔符的参数。原始字节和解析格式随数据集保存，预览、目标列统计和训练共用该格式，跳过空白行并保留引号中的换行。CSV 需要非空、唯一且最长 256 字符的列名，字段数和表头不一致时报告出错的行。空白、NA、N/A、NaN、null、none（忽略大小写及两端空白）作为缺失值。唯一值计数超过 1024 时仅报告下界，预览单元格截取前 500 字符。重复行按原始解析单元格值的 SHA256 比较。

有官方数据划分的任务可在上传时通过 `split_column` 登记 CSV 的划分列，列值使用 `train`、`validation` 或 `test`。需要独立预测文件时，再用 `submission_id_column` 登记 ID 列，并将测试分区的目标值留空。审批快照记录数据 SHA-256 和两列的用途，模型输入排除这两列。运行结果在 `evaluations.optimized.submission_path` 中记录相对于 Run 目录的提交文件路径。预测文件使用原测试行序，仅含 ID 和预测值。ROC-AUC、Normalized Gini 与 AP 提交二分类正类概率。RMSLE 在验证和导出时将预测下限统一设为零。云端 Worker 使用多帧接收 CSV 解析后的数据行，各帧仍受 96 MiB 上限和计划内存预算约束，使用前需同步对应代码版本。

每份数据保存到 `data/datasets/<dataset_id>/original.csv` 和 `metadata.json`。JSON 是上传时快照；可修改的目标列以 `data/db/app.db` 为准，API 查询合并二者。目标列唯一值不超过 50 时扫描并返回前 20 个类别计数，较多时仅返回已有数值摘要。数据集列表显示最近 100 条。


上传采用原始 CSV 请求体，不使用 multipart，避免额外解析依赖；Dashboard 已处理该格式：

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/datasets?filename=demo.csv" -H "Content-Type: text/csv" --data-binary "@E:\agent-hpo\examples\01_分类演示.csv"
```

接口：`POST /api/datasets?filename=...`、`GET /api/datasets`、`GET /api/datasets/{id}`、`PATCH /api/datasets/{id}/target`（JSON `{"target_column":"target"}`，清空用 null）。未知 ID 返回 404、超限返回 413、无效 CSV 返回 422。文件名不能包含目录或控制字符，存储路径只使用后端生成的 ID。写入检查浏览器 Origin，未提供公网认证或多用户权限；保持仅监听回环地址。

不提供数据集删除接口。不自动删除上传失败的暂存文件、未完成的入库目录、测试数据或日志；如需清理，应先逐项说明并获得用户批准后移动到回收站。失败数据不进入正常数据集列表；检查 `tmp/upload_*.part` 和日志可定位暂存记录。磁盘阈值也在每次上传前检查。大规模数据、训练时内存预算、结果文件恢复事务将在相应阶段完善。

验收：M0 独立运行 3 项测试通过；M1 合并后 20 项测试通过，覆盖正常上传、缺失值、目标列与重启持久化、GB18030、引号换行、空文件/表头、非法扩展名/路径、行列/字节限制（包括无 Content-Length）、安全预览与数值溢出。M1 时 HTTPX 0.28.1 在 Starlette TestClient 中产生迁移提示；M4 的 MCP 2.3.0 自身依赖 httpx2，与现有 Qwen/TestClient 使用的 httpx 0.28.1 共存。

## M2 模型注册表与离线基线

Dashboard、MCP 和 Worker 共用 `app/models/registry.py` 的白名单。已保存的分类 Run 仍可查看和恢复原规格。

| 任务 | 已注册模型 | 常用指标 |
|---|---|---|
| 分类 | LogisticRegression、RandomForestClassifier、SVC、HistGradientBoostingClassifier | Accuracy、宏 Precision/Recall/F1、ROC-AUC、Average Precision |
| 回归 | LinearRegression、RandomForestRegressor、SVR、HistGradientBoostingRegressor | MAE、MSE、RMSE、R²、MAPE |
| 聚类 | KMeans、DBSCAN、AgglomerativeClustering、GaussianMixture | Silhouette、Calinski–Harabasz、Davies–Bouldin；提供外部标签时可用 ARI、NMI |
| 降维 | PCA、TruncatedSVD、NMF、KernelPCA | 邻域保持度、重建误差；PCA、TruncatedSVD 另提供解释方差比例 |

分类与回归先在数据页保存目标列。预测 PM2.5 等连续数值时，在 Dashboard 选择「回归」，可以用 RMSE 最小化。目标含零或接近零时 MAPE 返回不可用。聚类和降维允许无目标列。已保存的标签从特征中排除，聚类可用于外部评价。聚类比较在训练分区拟合预处理，再让各模型使用同一无标签评价分区独立聚类，DBSCAN 内部指标排除噪声。降维只在训练分区拟合投影，再在验证或测试分区计算指标。选择 NMF 时，数值特征须非负。

分类和回归可在 Dashboard 设置「最多保留的特征数」。`SelectKBest` 在填补、标准化和编码后，使用训练分区的目标值打分。分类使用 `f_classif`，回归按 `r_regression` 得到的 Pearson 相关系数绝对值排序。设置随审批方案保存，结果会记录实际保留的编码后特征。

SVC 使用二分类决策分数或多分类 One-vs-Rest 分数计算排序指标。线性核的 `gamma` 不参与采样。计算量较高的模型会显示全数据行数上限。Worker 继续走统一适配器，全部使用 CPU；PyTorch 保留扩展接口。

Swagger UI 版本为 5.35.0，许可证随静态资源提供。[FastAPI 离线文档说明](https://fastapi.tiangolo.com/how-to/custom-docs-ui-assets/)

```powershell
cd E:\agent-hpo
# 使用 sklearn 自带的公开 Iris 数据，不联网下载，不需要 API key。
.\.venv\Scripts\python.exe scripts\03_baseline.py --demo iris
# 使用已经上传的数据（把 ID 替换为 Dashboard 显示的值）。
.\.venv\Scripts\python.exe scripts\03_baseline.py --dataset-id dataset_046172e94c17407bae99bdd63066e854 --target target
# 指定模型和随机种子，参数必须属于注册表允许范围。
.\.venv\Scripts\python.exe scripts\03_baseline.py --dataset-id dataset_046172e94c17407bae99bdd63066e854 --target target --models LogisticRegression --seed 2021
```

`--demo iris` 每次生成新的 Dataset ID，不覆盖已有数据。`--params-json` 接受按模型名组织的 JSON，例如 `{"LogisticRegression":{"C":2.0}}`。参数值不作为代码执行。命令支持 `--help`。上述第二条 ID 是 M1 验收时保留的合成样例，本机若不存在该 ID，请选择自己的 ID 或使用 `--demo iris`。

这是开发验收用的同步命令行程序，不是 Dashboard 实验提交、Run API 或 Optuna Trial。所有产品实验提交仍计划采用异步 Run ID；M3 后续 Worker 将复用适配器契约。此阶段不开放 HTTP 训练接口。

新增模块职责：

| 模块 | 职责 |
|---|---|
| `app/models/base.py` | 四种任务枚举、参数/资源规范、数据分区、评估结果、ModelAdapter 抽象接口及可选能力协议 |
| `app/models/registry.py` | 模型白名单、参数空间、默认值、任务/指标/资源校验、可信适配器工厂 |
| `app/models/sklearn_adapter.py` | 分类分层划分、预处理 Pipeline、两个 Estimator、训练、预测、评价及产物保存 |
| `app/models/pytorch_adapter.py` | PyTorchTrainingConfig 与不可实例化的抽象扩展位置；没有 torch 导入或训练代码 |
| `app/model_api.py` | 模型发现、详情、纯配置校验；无训练副作用 |
| `app/baseline.py` | 框架无关的离线基线协调、原始数据 SHA256 校验和结果落盘 |
| `app/telemetry.py` | 追加事件、进程 CPU/RSS 采样；后续可复用于 Worker/Trial/Tool Runtime |
| `app/tool_runtime.py` | 工具调用超时、有界重试、退避与结构化错误分类；`effect` 区分“未执行/不确定/明确” |
| `app/tool_calls.py` | 工具调用记录落 SQLite 与 `logs/tool_calls.jsonl`，可按 `run_id`、幂等键与 Run 事件关联 |
| `app/tool_faults.py` | 仅测试与实验脚本使用的故障注入（写入已提交但响应丢失等）；不得被服务入口导入 |
| `scripts/03_baseline.py` | 命令行入口及可选 Iris 演示数据导入 |

API：`GET /api/models`、`GET /api/models?task_type=classification`、`GET /api/models/{model_name}`、`POST /api/models/{model_name}/validate`。校验请求示例：`{"task_type":"classification","parameters":{"C":1.0},"metrics":["accuracy","roc_auc"]}`。错误同时提供可读 `detail` 和结构化 `error.code/message/details`。未实现的任务列表为空，不伪造支持能力。

分类流程：先固定种子分层划分训练、验证、测试集，默认比例 60%/20%/20%；数值/类别类型仅从训练分区推断。数值中位数填补、逻辑回归标准化、类别众数填补及 OneHotEncoder 均在训练分区 fit。类别编码使用稀疏输出、`handle_unknown=ignore`、每列最多 64 个编码类别（包含可能的合并类别），控制展开规模。验证/测试集只做 transform 和评价，目标列不进入特征。

当前限制：分类目标不能缺失，需 2–50 个类别且每类至少 5 条样本；每个分区还必须覆盖全部类别。类别名保留为原始文本；目标任务须由用户明确指定，不按数值类型自动判定。验证/测试数值类型与训练推断不一致时明确报错。默认随机分层切分不适用于时间序列、分组实体或重复实体泄漏，正式数据需要对应切分策略。当前内存限制是输入表示估算，不能保证约束树模型的实际峰值内存；CPU 线程默认固定 1（包含 BLAS/OpenMP 限制），不运行 GPU。

指标：Accuracy、macro Precision/Recall/F1、ROC-AUC。二分类 ROC-AUC 正类为排序后的 `classes_[1]`，在结果说明中记录；多分类使用 OvR macro。评价分区缺少类别时 ROC-AUC 为 null 并返回原因，不伪装成 0。默认参数中的 LogisticRegression `max_iter=500` 是项目为降低不收敛风险设置的值，其他注册参数默认值见 API；不宣称与 sklearn 所有原厂默认参数完全相同。

产物保存在 `data/runs/baseline_<uuid>/`：

- `manifest.json`：数据 SHA256、目标列、模型参数、特征 schema、种子/资源配置、环境版本。
- `split_indices.json`：三个分区的原始数据行索引（去掉表头、忽略空物理行后从 0 开始）。
- `results.json`、`metrics.csv`：验证/测试指标、训练及评价耗时、混淆矩阵与采样到的进程峰值 RSS。
- `events.jsonl`：开始/结束、模型训练、分区评价及失败事件，附 UTC 时间、单调计时和本地执行 ID。
- `resources.jsonl`：约每 0.1 秒采样当前进程 CPU/RSS、主机 CPU/可用内存；短训练可能只有首尾样本，首个 CPU 样本为基准，采样峰值不是精确峰值，GPU 指标为 null。
- 每个模型独立目录：由 Adapter 决定格式的模型产物（当前 `model.joblib`）和带分区/行号的 `predictions.csv`。
- 失败时保留 `failure.json`、已有事件及产物；不自动删除。模型文件只保存可信后端创建的模型，禁止加载用户上传的 pickle/joblib。

同一基线中两个模型使用相同划分，验证集用于比较；此阶段没有搜索或根据测试集选择最优配置。未来 Optuna Objective 必须只使用开发数据/交叉验证，不将这里的测试指标接入调参。基线结果不是“优化后结果”，也不是完整 Agent 实验报告。

阶段验证：Iris 150 条、三分类、种子 2021，90/30/30 划分；两个模型测试 Accuracy 均为 0.90。合并测试 41 项通过，覆盖参数/任务/资源拒绝、数据划分互斥、训练分区预处理、未知类别、ROC-AUC 不可计算场景、模型重新加载、结果复现、数据完整性拒绝和故障产物保留。这些仅是开发验收，不替代正式性能或可靠性实验。

依赖新增 sklearn 1.9.1、NumPy 2.4.6、psutil 7.2.2（记录资源采样），以及 sklearn 必需的 SciPy/joblib 等传递依赖。无需 Pandas、PyTorch、Optuna 或 MCP 来运行当前分类基线。参考：[sklearn Pipeline 与数据泄漏](https://scikit-learn.org/stable/common_pitfalls.html)、[Iris 数据说明](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)。

## M3 Optuna 与单 Worker 后台执行

M3 已接入 Optuna 5.1.0。开发命令行提交立即返回 Run ID；独立持久 Worker 取出排队 Run，使用 `Study.optimize(n_jobs=1)` 执行 Trial。不是 ask/tell + Trial 队列。应用状态在 `data/db/app.db`，Optuna Study/Trial 在独立的 `data/db/optuna.db`。本地互斥槽保证同一项目配置只有一个训练 Worker；多个 Run 顺序执行。

以下为 M3 的开发 CLI。产品 Dashboard 的计划审批和异步提交由 M5 Orchestrator 提供。

```powershell
cd E:\agent-hpo
# 此 ID 来自 M2 Iris 演示；若不存在，先运行 scripts/03_baseline.py --demo iris 获取新 ID。
.\.venv\Scripts\python.exe scripts\04_hpo.py submit --dataset-id dataset_ab847cf9ace74acd9315f9e67ade09c5 --trials 8 --metric f1_macro --idempotency-key my-first-hpo
# 将 RUN_ID 替换成提交返回的 run_...。
.\.venv\Scripts\python.exe scripts\04_hpo.py status RUN_ID
.\.venv\Scripts\python.exe scripts\04_hpo.py trials RUN_ID
.\.venv\Scripts\python.exe scripts\04_hpo.py results RUN_ID
.\.venv\Scripts\python.exe scripts\04_hpo.py list
```

可选参数：`--target`、`--models LogisticRegression RandomForestClassifier`、`--metric accuracy|precision_macro|recall_macro|f1_macro|roc_auc`、`--seed 2021`、`--timeout 600`、`--fixed-params-json`。固定参数的 JSON 结构与 M2 参数映射相同。模型/参数/指标/资源及目标列在提交时验证；冻结数据 SHA256、模型定义和执行配置。M3 仅支持分类和 maximize 指标，不宣称已支持其他任务。

未指定搜索预算时，每个模型最多运行 100 个 Trial。可以单独降低每模型上限，或指定较小的整场总预算（四模型最多 400 次）。每个模型的初始 baseline 包含在预算内。后续优先为已分配 Trial 较少的可用模型调参，参数名带模型前缀，由 Optuna 从各自的参数空间采样。TPE 启动配置保存在 Study 和结果中。

默认每个模型连续 10 个有效验证 Trial 没有刷新该模型最佳分数，就停止领取该模型的新 Trial，已开始的 Trial 正常收尾。失败、剪枝仍占用预算，只有成功获得有限验证分数才计入早停。分类高分优先，误差类指标低分优先。Run 会保留最佳结果并记录提前结束原因。需要固定工作量的对照实验可以从 CLI 传 `--no-early-stopping`；内置 Iris 演示的总预算仍为 8。

每个 Trial 创建独立 Pipeline，只 fit 训练分区并评价验证分区。Objective 接口不接收测试分区。搜索结束并根据验证指标选定模型/参数后，分别重新训练该模型的默认配置与最优配置，才评价测试集。这额外的两次最终训练不计为搜索 Trial，事件中标记 `final_default/final_optimized`；不要把 Trial 数当作全部模型 fit 次数。优化后测试指标不保证提升。

失败的模型训练记为 Optuna FAIL，消耗一个 Trial 配额；不会以重试的名义增加预算。全部失败则 Run=FAILED，没有最优模型和分数。没有为非迭代的 sklearn fit 伪造中间指标或 pruning，当前使用 NopPruner。

```powershell
# 协作式取消：当前 Trial 仍会完成并记录，然后停止取下一个 Trial。
.\.venv\Scripts\python.exe scripts\04_hpo.py cancel RUN_ID
# 显式恢复 CANCELLED/FAILED，复用同一 Study 和剩余 Trial 配额。
.\.venv\Scripts\python.exe scripts\04_hpo.py resume RUN_ID
# Worker 管理：后台进程空闲时会保留，停止命令在当前 Run 完成后生效。
.\.venv\Scripts\python.exe scripts\04_hpo.py worker-status
.\.venv\Scripts\python.exe scripts\04_hpo.py worker-stop
.\.venv\Scripts\python.exe scripts\04_hpo.py worker-start
```

Run 状态：QUEUED → RUNNING → COMPLETED/FAILED；取消为 CANCELLING → CANCELLED。尚未运行的 QUEUED Run 可立即取消。重复取消不会修改已完成的结果。恢复不增加冻结预算、不重复 baseline，也不清除历史 Trial；原来的参数与指标保持不变。TPE sampler 重建后的后续采样序列不承诺与未中断运行完全一致。

`--timeout` 是每次 Study.optimize 的搜索软时限，不能中断已经进入的单次模型 fit，也不包括最终两次训练；显式 resume 后会获得新的搜索软时限。它不是硬 CPU/墙钟/计费限制。取消同样不能硬中断 fit，恢复也不会自动发生。Worker 意外退出可通过本机 PID+进程创建时间识别，Run 标为 FAILED；若遗留 Optuna RUNNING Trial，当前拒绝自动重放并返回 `TRIAL_RECOVERY_REQUIRED`，避免结果不明时重复执行。远程心跳、硬超时、重试策略与完整故障恢复尚未实现。

幂等键与 Run ID、Study Name、Trial Number 分开管理：同键同配置返回原 Run 及真实状态；同键不同配置返回 `IDEMPOTENCY_CONFLICT`。每个项目最多排队/执行 20 个 Run。M3 没有基于用户身份的所有权模型，是仅监听回环地址的本地单用户开发模式。

新实验编号为 `run_<序号>_<UTC 时间>_<随机后缀>`，旧编号继续可查；网页实验列表同时展示数据集、目标列、模型与指标。

查询进度直接读取应用元数据。Run、Trial、结果及报告使用标准 HTTP 查询，详情见 M5–M6。

新增模块：

| 模块 | 职责 |
|---|---|
| `app/runs.py` | 冻结计划、Run/Trial 元数据、幂等键、本地 Worker 单槽、队列及状态变更 |
| `app/hpo.py` | 参数采样、只接收训练/验证数据的 Objective、Study 恢复、Trial 配额、最终模型/测试评价 |
| `app/worker.py` | Windows 隐藏子进程启动、单槽注册、顺序取 Run 并调用 HPO 引擎 |
| `app/run_api.py` | Run、Trial 和结果查询、协作式取消与报告 |
| `scripts/04_hpo.py` | 用户显式提交、查询、取消、恢复和 Worker 管理的开发命令 |
| `tests/test_04_hpo.py` | 真实 Optuna/SQLite 与真实子进程集成测试、可控模型训练故障注入 |

每个 `data/runs/run_<uuid>/` 保存 `plan.json`、`split_indices.json`、追加 `events.jsonl`、按执行尝试隔离的资源采样和模型目录。完成目录包含 `results.json`、`trials.csv`、default/optimized 两份模型；结果相对路径保存到应用数据库中。失败原因在 Run 的结构化 error 与事件日志中保留，可能存在未完成产物，不自动删除。子进程输出在 `logs/worker_launcher_*.log`。

Trial CSV/只读 API 提供状态、模型、参数、指标、Worker ID、开始/结束时间和耗时；采样记录训练 fit 与验证评价耗时，Optuna Trial 总耗时包含存储/调度开销。Optuna 的本机时间在导出时转为 UTC，事件用 UTC 和单调计时。资源采样仍有 M2 的频率/峰值限制，尚非正式分布式性能测量。

验收：全量 50 项测试通过，包括真实后台进程串行执行两个 Run、只读 HTTP 边界、默认 Trial 预算、测试集隔离、幂等冲突、训练中协作取消、取消后恢复及预算不超限、部分/全部 Trial 失败。Iris 双模型实测 8 个 Trial 成功完成；这只是功能验收，不能当作多 Worker 加速或可靠性实验结论。

参考：[Optuna Study.optimize](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html)、[RDBStorage](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.storages.RDBStorage.html)。Optuna SQLite 当前仅由一个优化 Worker 写入；M7 多 Worker 必须迁移 PostgreSQL。

## M4 B：Qwen、ReAct 和 MCP 规划

规划 CLI 位于 `scripts/05_agent.py`，读取当前配置的模型 API，通过独立 MCP stdio 子进程初始化、发现和调用工具。自定义 ReAct 保存 assistant/tool 历史，处理多轮调用，并将结构化错误交给模型。

四个工具是 `inspect_dataset`、`list_models`、`get_model_spec`、`validate_experiment_plan`。数据摘要包含列名、缺失情况、类别分布和 SHA256，不发送原始行或文件路径。校验结果复用 M3 的 RunPlan，冻结模型参数空间、预算、指标、种子和切分配置，返回 `PENDING_APPROVAL` 及与 RunStore 相同算法生成的 `plan_hash`。该入口不生成审批记录，不创建 Run，不启动 Worker。

无 API key 的固定需求演示：

```powershell
.\.venv\Scripts\python.exe scripts/05_agent.py --demo iris --mode scripted
```

`scripted` 是明确标注的模拟模型回复，MCP 握手、发现和调用是真实跨进程通信。此模式仅演示固定的 Iris 分类需求，不解析自定义自然语言。

真实模式先在后端 `.env` 或进程环境设置 `QWEN_API_KEY`，并按自己的地域/服务设置 `QWEN_BASE_URL`、`QWEN_MODEL`。`.env.example` 给出默认服务地址和有界调用配置。随后执行：

```powershell
.\.venv\Scripts\python.exe scripts/05_agent.py --demo iris --mode qwen --message "对 target 做分类，对比逻辑回归和随机森林，共 8 个 Trial，以 f1_macro 为指标"
# 使用网页已上传的数据，需先在网页保存用户选择的目标列。
.\.venv\Scripts\python.exe scripts/05_agent.py --dataset-id YOUR_DATASET_ID --mode qwen --message "用逻辑回归做分类，共 6 个 Trial，以 accuracy 为指标"
```

规划 CLI 保留 request.json、trace.jsonl 和 result.json。MCP Runtime 另记录工具调用 ID、结构化结果状态、超时、重试与耗时。默认规划预算为 10 轮、24 次工具调用。

Windows 验证涵盖真实 MCP stdio、固定演示规划、模型 HTTP 协议模拟、审批、工具失败和后台 Trial。本机另完成了真实 DeepSeek + MCP 的 Iris 规划验收。

详细模块说明、A/D 的调用样例、错误契约和时序图见 [docs/agent-mcp.md](docs/agent-mcp.md)。

## M5–M6 本地审批与 Dashboard

按启动章节安装锁定依赖并启动后端。打开 Dashboard，在「本地操作令牌」填入服务首次启动生成的 `data/db/operator.token`。若配置了 `HPO_OPERATOR_TOKEN`，填配置值。`HPO_VIEWER_TOKEN` 可用于权限不足的演示。

1. 点击「导入 Iris 演示数据」，随后生成离线演示方案。它使用固定模拟回复和真实 MCP。处理自定义自然语言时，在本机后端 `.env` 设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL` 后，选择自然语言模式。
2. 核对数据集、目标列、模型、搜索范围和总预算，再确认开始。审批绑定方案版本与 SHA256，有效期一小时。审批和 Run 在同一事务内写入，后端返回 Run ID，由独立 Worker 执行。
3. 首次审批响应超时后，可在当前页面再次点击，沿用原幂等键取回同一 Run。页面可以轮询进度和请求协作式取消。
4. 完成后查看 Trial、验证分数和最优参数。要调整时，选择最新一轮并点击「根据结果生成下一轮方案」。要提交最终配置时，点击「结束迭代并进行独立测试」。模型解读由用户点击生成，结果本地缓存。

| 接口 | 用途 |
|---|---|
| `POST /api/experiments/plans` | 生成不可变的待审批快照 |
| `POST /api/experiments/plans/{plan_id}/approve` | 校验 Bearer 令牌、版本、指纹和 Idempotency-Key，返回 202 和 Run ID |
| `POST /api/runs/{run_id}/cancel` | 申请协作式取消 |
| `GET /api/runs/{run_id}/report` | 查看确定性汇总和已缓存的解读 |
| `POST /api/runs/{run_id}/report` | 经鉴权生成模型解读 |
| `POST /api/runs/{run_id}/final-evaluation` | 锁定系列中验证表现最佳的配置，评估一次后复用已保存的独立测试结果 |

在 Windows 上运行：

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe scripts/07_milestone_acceptance.py
```

验收脚本启动隔离的 HTTP 后端、MCP 子进程和 Worker。它验证审批后的响应超时和同键重试，输出 Run、Trial 及调用轨迹的证据路径。见 [本机功能验收](docs/acceptance.md)。

### 多轮实验

Dashboard 可将系列上限设为 2–10 轮，默认 10。每一轮对应一个 Run、一个独立 Study；继续时由后端将前面各轮的模型基线、最优验证分、成功 Trial 数和错误摘要交给 Agent。只有最近两轮通常附带最优参数。用户可调整候选模型、固定参数和预算，数据指纹、目标列、任务、指标、种子与划分沿用首轮。后续各轮仍须人工审批。

例如，首轮选四个注册分类模型、总预算设为 4，让每个模型评估一次默认参数。第二轮可要求只保留验证表现领先的模型并分配更多 Trial，同一默认配置在同一划分上不必重复五次。五折交叉验证属于另一种评估方案，当前使用固定三划分。

迭代期间仅发布验证表现。结束迭代会锁定跨轮最佳配置，评估该配置并保存结果。若历史数据的测试分区已用于选模型，正式实验请另用未参与决策的独立数据。原有 Run 与省略 `iteration_limit` 的直接 API 客户端沿用原流程，已有 Run 的结果可以继续查看。

#### 按轮调整搜索区间

例如，可以在 Dashboard 输入「继续使用直方图梯度提升回归，把 `learning_rate` 搜索范围设为 0.05–0.10」。Agent 可以在方案的 `search_space_overrides` 中为数值参数指定 `low` 和 `high`。注册表提供默认范围，部分参数另有 `search_limits` 执行边界。直方图梯度提升模型的 `learning_rate` 默认是 0.02–0.30，允许申请在 0.005–0.50 内扩展。MCP 校验提议，超出默认范围时须手动确认。审批页显示默认范围、本轮范围及可扩展的边界。

Worker 使用冻结方案里的区间初始化该轮搜索，Optuna 在区间内采样。若注册表默认值落在本轮区间外，基线 Trial 使用区间内距离默认值最近的端点。后续轮次的 Agent 能看到最近两轮的区间调整与最佳参数摘要。

## 框架扩展契约

Registry 的模型规范包含 `model_name`、`framework`、`task_type`、`adapter`、`parameter_space`、`supported_metrics`、`execution_requirements`。框架适配器只由后端可信注册表选择，禁止接受用户或 LLM 提供的任意导入路径。

配置验证和参数空间由 Registry/ParameterSpec 统一管理。ModelAdapter 负责数据准备、模型创建、训练、评估及保存，按任务与模型声明预测和变换能力。当前 sklearn 执行路径支持分类、回归、聚类和降维，统一使用固定验证划分进行比较。聚类使用外部指标时需真实标签，内部指标需有效簇分配。降维按模型能力使用解释方差等指标。

Worker 只接收经验证的 Run 配置，解析 Registry，再调用适配器执行 Trial；Orchestrator 仅管理生命周期和全局预算，Optuna 负责采样和 Trial 状态。统一结果包含指标、产物相对路径和资源信息。预处理在训练分区上 fit，测试集不参与调参。

未来 PyTorch 配置分成模型参数、训练参数和执行要求：`device=cpu|cuda|auto`、`batch_size`、`epochs`、`learning_rate`、`optimizer`、`loss`、随机种子、CPU/GPU 数量及内存需求。每个 Optuna Trial 独立初始化模型/优化器/随机状态，使用独立输出目录；指标回调支持按 epoch 上报和 pruning，checkpoint 使用 Trial 范围内的路径并明确 best/last 策略。硬件不满足要求时在调度前拒绝，不默默占用 GPU。PyTorch 作为单独可选依赖，仅由该适配器延迟导入，不进入 sklearn 核心依赖。

## 路线与当前边界

实施顺序为 M0 初始化 → M1 数据集 → M2 Registry → M3 Optuna/Worker → M4 Qwen/ReAct/MCP → M5 审批/Orchestrator → M6 结果 → M7 PostgreSQL/多 Worker → M8 MatPool。

当前四类任务支持 PostgreSQL 下的本地多 Worker。单个 Run 最多选择同任务的四种模型，共用一个 Study 和 Trial 预算。SQLite 可作单 Worker 兼容方式。M8 已验证 MatPool MCP 本机市场查询、矩池云端到端训练，以及同一实例最多 8 个 Worker 并发。

商用模型通过阿里云百炼 API 调用，模型与凭据由本机后端配置。后续性能实验优先使用 CPU Worker。MatPool 租赁、扣费和释放需要分别展示配置与影响并取得明确确认。

版本核验来源：[FastAPI PyPI](https://pypi.org/project/fastapi/)、[MCP 官方 SDK](https://github.com/modelcontextprotocol/python-sdk)、[Optuna PyPI](https://pypi.org/project/optuna/)、[Scikit-learn 安装文档](https://scikit-learn.org/stable/install.html)。本地 M4 使用 Python 3.11、sklearn 1.9.1、Optuna 5.1.0、MCP 2.3.0；按 v2 SDK API 实现，不使用 v1 FastMCP 接口。

## 课程报告预定证据

1. **工具调用与权限。** 用 Iris 调用轨迹和状态或调用序列图展示 ReAct 的观察、选择动作和读取结果。分别说明客户端怎样定位配置的 MCP Server，以及连上后怎样用 `tools/list` 发现工具。记录 schema 错误、缺少凭据、权限不足和未审批请求的处理结果。
2. **故障与重试。** 在审批后的提交链路注入“Run 已写入、响应延迟到客户端超时”。同键同方案重试应取回原 Run ID，数据库和 Worker 事件应能核对创建数量及执行轨迹。同键改方案应返回冲突。报告注明故障发生在哪个接口，MCP 工具调用和提交链路各自的表现按实际测量记录。
3. **性能。** 对同一只读工具比较直接调用与 MCP 调用，统计延迟和成功率，单独记录 Qwen 推理耗时。多 Worker 阶段用固定 Trial 配置和中等规模的公开分类数据测吞吐与加速比，计划规模为 1/2/4/8，实际范围和报告结论由预实验及资源决定。

Iris 单 Worker 和审批重试的结果见[本机功能验收](docs/acceptance.md)。MCP 调用、权限、PostgreSQL 故障与 Worker 并行的测量记录、图表和复现命令见[课程对照实验](docs/course-experiments.md)。Skill ON/OFF 是扩展实验。完整设计见[说明书 V2.0](Machine%20Learning%20HPO%20Agent%20完整项目开发说明书%20V2.0.md)。

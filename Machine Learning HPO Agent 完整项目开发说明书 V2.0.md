# Machine Learning HPO Agent 完整项目开发说明书 V2.0

更新日期 2026-12-04。适用于分布式计算课程 W14-A「Agent Loop 与工具协议：ReAct、MCP 及 Tool Runtime」。

本版整合课程目标、架构取舍、阶段状态和验收设计。历史环境说明、原始约束与开发记录保存在 [V1.0](Machine%20Learning%20HPO%20Agent%20完整项目开发说明书%20V1.0.md)。具体启动步骤和实际进度以 [README](README.md) 为准。分工和接口交接见 [CONTRIBUTING](CONTRIBUTING.md)。

## 1. 项目定位与研究问题

项目题目建议为**面向机器学习实验的 LLM Agent 分布式编排与可靠执行系统**。使用分类和超参数优化提供可重复的真实工作负载。核心研究问题是怎样通过标准化工具协议、可靠的 Tool Runtime 和分布式编排，让 Agent 有权地提交任务、在响应不确定时安全地恢复，并量化这些机制的性能成本。

课程选题的主线是工具调用从本地函数扩展到跨进程与跨节点时，需要哪些机制来保证接口、身份、权限、失败处理和副作用。报告用一张时序图解释正常路径和响应超时路径，以对照实验展示结果。分类任务是否完成由模型和指标验证，系统可靠性与并行效率由独立的系统实验验证。

首轮使用 Iris、逻辑回归和随机森林，固定目标列、数据划分、种子、指标和 Trial 预算。性能阶段预跑中等规模的公开分类数据，按实测选择能体现并行差异的负载。

## 2. 当前进展和证据

| 阶段 | 已实现或已验收 | 计划或待验证 |
|---|---|---|
| M0–M2 | Windows venv、FastAPI、Dashboard、CSV 自动识别分隔符与结构化预览。四类任务有 16 个基础模型，安装可选依赖后增加 XGBoost 与 LightGBM 的 4 个分类和回归模型 | PyTorch 保留适配器扩展位置 |
| M3 | 独立本地 Worker、Optuna、异步 Run ID、状态、Trial、结果和协作式取消。当前每个 Run 关联一个 Study | 持久化 Run–Study 的一对多关联，每个模型独立参数空间 |
| M4 | 自定义 ReAct、MCP stdio 的五个只读规划工具、schema 和工具日志、有界超时及重试。真实 DeepSeek + MCP 规划、直接与 MCP 热调用、冷启动和参数错误已测量 | 扩大任务和故障情景 |
| M5–M6 主流程 | 本地操作令牌、版本与指纹、同键提交、进度和报告、Skill、MLflow 导出。已验证未审批、权限不足、回包超时及同键改方案冲突 | 审批策略的用户干预成本和模型解读实调 |
| M7–M8 | PostgreSQL App/Optuna 双库、本地多 Trial Worker、全局预算、心跳恢复、矩池云只读市场。本机 1/2/4/8 Worker 及故障对照已验收。矩池云同一实例已验证 1、4、8 个 Worker 领取 Trial 和回传结果 | 跨机器多 Worker、分模型 Study 和远端故障对照 |

项目提供可读 Run 编号和实验列表摘要。商用模型由部署环境配置，本机默认使用阿里云百炼 `deepseek-v4.1-flash-1017`。系统架构、模块职责和部署范围配有 [HTML 项目演示](docs/project-tour.html)。

课程实测使用 Iris 验证规划与审批，使用合成分类数据测量故障恢复和 Worker 扩展性，使用 Bank Marketing 记录固定负载和等预算调参。已在两台矩池云实例上分别运行固定负载，新增实例的 1、2、4、8 Worker 各执行三轮重复。实验设置、原始记录及复现方式见 [课程对照实验](docs/course-experiments.md)。

### 2.1 基于验证结果的多轮编排

沿用自定义 ReAct 与原有审批、Worker。每轮运行一个独立 Optuna Study，下一轮入口按 Run 顺序汇总各轮验证证据，默认允许 10 轮。历史摘要包括每个候选模型的基线、最佳验证分、成功和失败统计，近期结果可附最优参数。ReAct 可以依据这些证据调整候选模型、固定参数与预算。生成方案后必须确认，编排层在事务内核对上一轮，防止并发审批在同一轮产生分叉。

所有轮次沿用同一数据指纹、任务、目标列、指标与划分。Worker 在迭代期间不评估独立测试集。用户结束迭代时由编排层按指标方向选定全系列验证最优配置并锁定，独立测试结果保存后供 API、Dashboard 和 MLflow 复用。正式评估需要监督保留独立数据的使用范围。

## 3. 用户入口与组件分工

| 入口或服务 | 职责 |
|---|---|
| **Dashboard** | 唯一主要用户入口。已有上传、需求输入、方案确认、进度、Trial 和结果。扩展实验方案确认与 Skill 开关、Run/Study/Trial/Worker 状态、最优参数、对比指标、报告、工具调用/错误/审批记录及 MLflow 跳转。M8 再显示 MatPool 资源信息。Agent 运行信息放到现有实验详情页。 |
| **MLflow UI** | 辅助追踪界面，查看参数、指标、模型文件、其他产物和实验对比。产品审批、状态和执行入口由 Dashboard 提供。 |
| **Swagger UI** | FastAPI `/docs`，面向开发者调试 REST API，可查接口、响应和错误。 |
| **PostgreSQL / MatPool MCP** | 后端服务。PostgreSQL 存储应用和优化元数据，MatPool MCP 管理云计算资源。用户通过 Dashboard 查看经授权的结果。 |

**复用组件**包括阿里云商用模型 API、MCP Python SDK、FastAPI、scikit-learn、Optuna、MLflow Tracking、PostgreSQL、MatPool MCP 和 Python venv。模型服务由后端配置，当前本机用 DeepSeek，原 Qwen 兼容配置继续可用。

**自主实现**包括 ReAct Controller、工具选择与规划、基于 SDK 的工具发现/调用/校验/错误映射、Tool Runtime、身份与授权、超时与有限重试、幂等和副作用控制、Run 生命周期、Orchestrator、Worker 管理和分布式恢复、审批、Model Registry、Skill Library 及系统测量和故障注入。

依赖遵循已决定的本地优先架构。使用 Python venv 隔离依赖，FastAPI 和 Worker 使用独立进程。Hadoop、Spark、Redis、RabbitMQ、Docker、LangChain 与 LangGraph 均在当前实施范围之外。远程执行仍以 Worker Pull 和共享存储为主。

## 4. 调用链、权限和操作边界

```mermaid
sequenceDiagram
    participant U as Dashboard
    participant A as FastAPI / ReAct
    participant L as LLM 商用 API
    participant M as MCP Server
    participant O as Orchestrator
    participant W as 独立 Worker
    U->>A: 提交数据集和实验需求
    A->>M: 初始化并发现只读工具
    loop 直到方案可校验或达到轮数上限
        A->>L: 提交消息与工具规范
        L-->>A: 选择工具或返回规划结果
        A->>M: 调用工具并记录结构化结果
        M-->>A: 数据、模型规格或校验结果
    end
    A-->>U: 返回冻结的待确认方案
    U->>O: 提交审批、方案版本和幂等键
    O-->>U: 返回 Run ID
    W->>O: 认领待执行任务
    W->>W: Optuna 调参与指标评估
    U->>O: 读取进度、结果和报告
```

- **工具协议。** 当前客户端按本机子进程配置定位服务，通过 `tools/list` 发现工具，再调用 `inspect_dataset`、`list_models`、`get_model_spec` 或 `validate_experiment_plan`。客户端和服务端按契约校验，数据工具限于所选数据集。外部模型获得必要的摘要。无效参数、超时和业务失败以结构化错误返回，记录请求和调用 ID。
- **运行时与网络。** 记录工具的输入范围、失败类型、重试原因与次数、耗时和结果状态。用执行是否确定决定下一步。连接被拒可判为未执行，连接中断或响应超时可能已经写入。写请求保留原幂等键并优先核对结果，核对受总时限约束。
- **身份与权限。** 当前本机仅提供回环服务，写入实验需校验操作令牌和方案权限。正式跨节点时应区分用户、服务和 Worker 身份，采用最小权限、受控连接和独立凭据。服务入口定位和连接后的工具发现分别记录。密钥存储在本机后端配置，前端、公开仓库和实验产物只记录非敏感元数据。
- **审批与副作用。** 默认确认实验方案。未来确认开关仅作用于用户授权范围内的低风险实验，自动路径仍需验证身份、数据、注册模型、资源与预算，并记录策略、方案版本和操作者。方案变更需要重新确认对应版本。租赁、扣费、释放及其他敏感操作保留独立明确授权。自动审批策略的对照使用合成或模拟的高风险操作。
- **执行。** Worker 只运行注册的 ModelAdapter，Agent 通过约定工具进行规划。venv 提供依赖隔离。用户自定义脚本的沙箱隔离属于单独评估的后续需求。

## 5. Run、Study、Trial 和 Worker

| 对象 | 负责的数据和状态 |
|---|---|
| Plan | 绑定数据集指纹、目标列、模型和参数空间、指标/方向、划分、随机种子、预算、审批策略及 Skill 版本。当前保存版本和指纹，审批后创建 Run。 |
| App Run | 一次用户实验。统一管理队列、预算、审批关联、取消、归档和结果汇总。Run ID 是业务标识，显示序号、时间、随机后缀或旧格式，实验列表另外显示数据集与模型。 |
| Optuna Study | 一个模型的参数空间和优化方向。已有 Run 继续查询原关联。新设计为一个 Run 可包含多个 Study，各自有持久化的 Study ID 和 Optuna Study Name。 |
| Optuna Trial | 一次具体尝试。沿用原生 `WAITING`、`RUNNING`、`COMPLETE`、`PRUNED`、`FAIL`。跨 Study 的 Trial 标识使用 `study_id + trial_number`。 |
| Worker | 独立进程，按权限和资源拉取任务，记录所获配额、当前执行状态、最后心跳与工作节点。 |

- 当前 Run 走 `QUEUED → RUNNING → COMPLETED/FAILED`，支持 `CANCELLING → CANCELLED`。待审批由 Plan 承担；将来在界面统一展示 `AWAITING_APPROVAL` 和取消请求状态时保留历史状态兼容。
- 当前 SQLite 单 Worker 通过本机互斥槽处理 Run。多 Worker 迁移前先让单 Worker 可以运行和读取多 Study。固定每 Study 配额之和，同时约束所有 Worker 获发的 Trial 额度。
- PostgreSQL 上以事务方式领取额度后用 `Study.optimize()` 拉取采样任务。Trial 基线、失败和剪枝计入统一预算。Worker 失联时先核对数据库里的额度与 Trial 状态，再判断是否允许恢复。已经完成的证据留存。
- Worker heartbeat 管进程租约和失联，Optuna heartbeat 辅助识别过期 Trial。分别测量其开销、发现延迟、错误重试和恢复结果。故障测试关注实际副作用、全局 Trial 数和历史结果可追溯。
- M8 使用受控通信将本地控制平面与 MatPool 的计算平面连接起来。先接只读资源查询，再验证一台远程 CPU Worker。云机通过授权通道领取任务和回传产物，保留本地数据路径与远程路径的映射。

### M8 云端执行部署决策

当前优先采用「本地 Dashboard + 矩池云 Worker」。笔记本保持联网，Dashboard、Agent、审批、PostgreSQL 和实验记录留在本机。云端只部署训练 Worker，按已审批的 Run 获取所需数据并回传状态、指标和模型产物。整套部署到云机留待后续评估。

已通过矩池云客户端实测一台已租实例可以连接。实例为 Linux x86_64、Python 3.11.13，同区网盘 `/mnt` 可访问且可写。部署脚本将可复用的 Worker 依赖保存在同区网盘，本次占用约 215 MB。同一实例按有效 CPU 数开放 1、2、4、8 个 Worker 档位，每个进程一次处理一个 Trial。本机 PostgreSQL 管控预算、早停和 Optuna 状态。见 [本地 Dashboard 与矩池云 Worker](docs/postgresql.md#本地-dashboard-与矩池云-worker)。

首个验收使用公开 Iris 数据。Dashboard 显示实例 `2155020` 和实际训练主机 `qK4jAV`。云机完成 8 个 Trial 及最终独立测试，训练报告与模型文件已回到本机。远端连接中断、取消与恢复仍需针对真实云端进行故障对照。云端不可用时，Dashboard 显示失败原因，历史结果仍留在本机。

同一实例的 Digits 对照中，1 和 4 个 Worker 分别完成 32 个 Trial。云机记录到 4 个训练进程同时执行，整轮耗时从 114.98 秒降至 86.91 秒，独立测试分数一致。见 [对照设置及结果](docs/postgresql.md#同一云实例的-1-与-4-worker-对照)。

同实例追加验证了 8 个 Worker 并发和 40 GiB 容器内存配额。待确认方案分别显示实验迭代轮数、LLM 规划请求数、单 Trial 线程与内存估算预算，以及云端并发上限。跨主机版本将实例登记为按 CPU 和内存分配的不同计算节点，由本机协调器在同一个 Study 内分配 Trial。见 [多实例调度设计](docs/postgresql.md#多个云实例的调度设计)。

## 6. MLflow Tracking 接入设计

Dashboard 支持手动同步同一 App Run 与 Trial 的 MLflow 记录。MatPool 只读 MCP 入口、审批策略、版本化 Skill、Study 与 Worker 视图已接入。PostgreSQL 支持多 Worker，SQLite 提供单 Worker 兼容模式。自动提交限于最多 12 个 Trial 的低风险本地 CPU 方案。

M6 的本地用户闭环已验收。MLflow Tracking 作为 **M6 追踪扩展**接入。先定义对接数据，再做可选导出，业务执行和后续数据库迁移均可独立推进。[MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)

| 对象 | 职责 |
|---|---|
| Optuna | 维护 Study、Trial、采样和目标分数，是搜索状态来源。 |
| App Store | 维护 Plan、审批、Run、Worker、幂等、预算与用户可见的运行状态。 |
| MLflow Tracking | 记录参数、指标、标签和 Artifact，提供辅助比较页。 |
| 项目 Model Registry | 白名单控制 Agent 能选择和执行的算法，定义参数范围、指标和资源需求。 |
| MLflow Model Registry | 管理训练产物的版本和生命周期，为后续可选扩展。第一版使用 Tracking。 |

### 6.1 记录层级与身份

第一版采用 **一个 App Run → 一个 MLflow Parent Run，Trial 作为直接子 Run**。每条 Trial 记录保存 `app_run_id`、`study_name`、`trial_number`，可按 Study 标签分组。多 Study 关联稳定后如有必要再增加 Study 子层。App Run ID、Optuna ID 和 MLflow Run ID 分开管理。不同独立进程通过显式记录 ID 和父级关系写入。 [MLflow 嵌套 Run 示例](https://mlflow.org/docs/latest/ml/getting-started/hyperparameter-tuning)

### 6.2 预留对接接口

本节定义接线契约。当前可复用的输入为 `GET /api/runs/{run_id}`、`GET /api/runs/{run_id}/trials` 和 `GET /api/runs/{run_id}/results`，以及完成后持久化的 `results.json` 和 Run 内产物相对路径。

| 输入/事件 | 预留行为 |
|---|---|
| `export_run(app_run_id)` | 由可选导出适配器读取终态 Run 和账本，创建或续写同一个 MLflow 父记录，返回 MLflow Run ID、导出状态和可用的 UI 跳转信息。 |
| Study 与 Trial | 从已保存的 Study、Trial、参数、状态、时间和指标生成子记录。以 `app_run_id + study_name + trial_number` 为业务去重键。 |
| 产物 | 从已有 Run 产物路径选取结果、报告与已批准的模型文件，使用 Tracking API 注册。来源路径须在 Run 目录内，数据和凭据保留在各自权限边界。 |
| 关闭或异常 | 开关关闭时应用正常运行，Dashboard 隐藏链接。追踪服务异常时保留应用与 Optuna 的终态，记录导出失败，可重试并核对既有 MLflow ID。 |

先在同一台机器验证单 Worker 的可选导出、映射和断开恢复，再决定是否在多 Worker 阶段增加事件批量同步。初期避免每次 Trial 在执行线程中同步访问追踪服务。验收包括父子记录可追溯、分开的验证/测试指标、模型可下载、重放导出不重复创建记录，以及 Tracking 暂停时 Run 正常完成。

MLflow Backend Store 可使用独立的 PostgreSQL 数据库。App、Optuna 与 MLflow 使用各自的库或隔离 schema 和数据库角色，由各自服务管理。追踪产物第一版使用本地文件系统，远程 Worker 通过受控服务回传。数据库访问通过 Tracking API；Dashboard 根据已保存的追踪记录链接到实际部署的 MLflow UI。 [Backend Store](https://mlflow.org/docs/latest/tracking/backend-stores/) · [Artifact Store](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/)

## 7. Skill Library 与模型能力

先做可信的文本技能 `dataset-audit`、`sklearn-modeling`、`experiment-design`、`model-evaluation`。分别指导数据审计、注册模型候选、切分与泄漏检查、评估与复现。锁定来源和版本，审查许可证、内容和建议的工具权限。Agent 通过 Runtime 调用已注册工具，Skill 作为规划知识提供给模型。启用版本、配置和是否启用均冻结在 Plan/Run 侧，供报告复现。

第一版已注册分类、回归、聚类、降维各四种 sklearn 模型。各任务分别验证目标列、选择评价协议并使用指标方向。MCP、Dashboard 和 Worker 共用同一注册表。PyTorch 继续保留适配器扩展能力，待具备任务需求时再实现训练、指标回调和 checkpoint。模型清单及评价方法见 [README](README.md#m2-模型注册表与离线基线)。

## 8. 课程实验与评价指标

下面保留课程实验设计。[课程对照实验](docs/course-experiments.md)汇总已执行的功能验收、受控故障注入和性能测量，包含复现命令和逐次记录。后续扩大实验时继续锁定数据、种子、工作量、线程数、版本、采样器和预算。安全策略减配实验使用隔离环境或可替换的模拟工具。

| 正式实验 | 设计与对照 | 主要指标与证据 |
|---|---|---|
| **1. 工具调用可靠性** | 用同一批合法、非法、缺参数和未知工具请求，比较基础直接调用、MCP 调用，以及启用 schema／错误分类／发现约束的表现。普通运行和冷启动分别测量。使用同一业务 handler 对比直接与 MCP 路径，LLM 延迟单列。 | 正确工具选择率、执行成功率、非法操作进入 handler 的次数、结构化错误率、发现耗时、P50/P95 及日志完整率。 |
| **2. 故障恢复** | 注入超时、响应丢失、重复请求、连接失败、Worker 崩溃和控制平面重启，并测取消时的并发边界。比较基础处理与启用有界超时、重试/退避、幂等、心跳的处理结果。对写入后超时保留请求与 Run ID 的时序图。 | 重新确认率、重复 Run 数、尝试次数、最终未知数、恢复时间、失败原因可追溯率、丢失 Trial 数和预算偏差。 |
| **3. 多 Worker 性能** | 本地先验证 2 Worker 共享 Study，再在相同数据、模型、划分、线程和总 Trial 预算下比较 1/2/4/8。固定候选列表测系统扩展，另一组保留真实 TPE 搜索观察优化结果。测量有无心跳时的系统差异。 | 墙钟时间、成功 Trial 吞吐、尝试吞吐、加速比 `T1/Tp`、并行效率 `T1/(p*Tp)`、CPU/内存、数据库请求时延和锁等待、心跳开销。 |
| **4. 审批与权限** | 固定任务，比较全部确认、允许范围内自动执行和风险分级审批。用缺失凭据、权限不足、旧版本、跨资源请求及模拟云租赁检验最小权限。 | 权限拒绝准确性、高风险操作拦截率、用户干预次数、完成时间、审批等待、错误放行和审计完整率。 |
| **扩展. Skill ON/OFF** | 按相同任务、工具、模型和预算比较启用与关闭。纳入不同数据质量和任务类型；任务级 Benchmark 可提供场景样本。 | 方案可执行率、数据泄漏错误率、指标选择合理率、Registry 拒绝数、Token、完成时间。模型分数作为辅助观察。 |

### 8.1 七个研究方向与证据

1. ReAct 与协议标准化，由实验 1 的轨迹、输入契约和结构化错误验证。
2. Tool Runtime 可靠性，由实验 1 和 2 的超时、退避、幂等和调用证据验证。
3. 服务发现与身份授权，由实验 1 和 4 的工具发现、服务中断及凭据场景验证。
4. 人在回路，由实验 4 的审批策略和独立高风险授权验证。
5. Run 生命周期和容错，由实验 2 的状态恢复、取消、失联和全局预算对账验证。
6. Worker 协作和性能，由实验 3 的强扩展、共享数据库和心跳开销验证。
7. Skill 决策质量，由扩展实验的方案质量、泄漏和 Token 测量验证。

每组保存可复现命令、版本和数据指纹、原始记录、指标计算方法、对照结果与限制。模型验证集用于选择，独立测试集只在最终评估阶段使用。报告和海报优先保留核心的权限／故障证据以及性能图表。

## 9. 实施顺序与交付

| 里程碑 | 接下来怎么验收 |
|---|---|
| M0–M3 基础 | 保留现有数据、模型接口、CLI、历史 Run、Trial 和结果。新改动继续跑已有回归。 |
| M4 工具协议 | 维持现有真实规划验收，补工具调用可靠性、发现失败和直接调用/MCP 性能的正式数据。 |
| M5 审批与 Run | 保留默认手工审批的路径；补安全可配置的审批策略、审计、恢复及用例。 |
| M6 Dashboard / Tracking | 保留已验收的本地闭环，增量增加状态与记录展示。先接基于现有结果的可选 MLflow 导出，再加同页追踪链接。 |
| M7 前的迁移 | 为已有应用数据与 Optuna 数据留备份，先在新库迁移和对账，再切换。保留历史 Run 兼容，验证 Run–Study 映射与每 Study 配额。 |
| M7 本地多 Worker | PostgreSQL 上先以 2 Worker 共享同一 Study，验证唯一认领、预算、取消、心跳、故障恢复。再跑 1/2/4/8 Worker 对照。 |
| M8 MatPool MCP | 完成只读查询，再评估一台经用户确认的远程 CPU Worker。资源费用和释放授权独立于实验审批。 |
| 提交 | 交课程要求的报告、代码复现包和展示材料，报告列出已获证据和当前范围。 |

实施规则为先查看现有代码、状态和 PR，沿用已有模块，保留历史资产。每个里程碑先跑本地复现，再做有成本的云端试验。项目启动和测试命令在 [README](README.md#环境与启动)，云资源授权与团队协作口径见 [CONTRIBUTING](CONTRIBUTING.md)。

# ML Agent 课程对照实验

实验日期为 2026-12-03 至 2026-12-04。课程选题 W14-A 研究工具调用扩展到协议服务后所需的接口契约、服务发现、鉴权、幂等、超时和重试。本文使用机器学习调参作为真实后台工作负载。

## 1. 实验环境与计量口径

Windows 本机使用 Ryzen 7 5825U，8 个物理核心、16 个逻辑处理器，系统可见内存约 15.31 GiB。测量场景均在一台机器上执行。工具协议测试用固定的本机 stdio MCP 服务，执行测试用两个独立的 PostgreSQL 测试数据库。

Worker 是一个独立训练进程，同一进程同时执行一个 Trial。协调进程领取 Run 和核对共享 Study，Dashboard、数据库、协调进程及所有 Worker 共用 CPU、内存和磁盘。项目配置允许 1–8 个本机 Worker，当前 Dashboard 标示的是并发上限。

## 2. 工具调用与身份检查

通过真正的 MCP 子进程握手并调用 `tools/list`，发现五个规划工具。热调用在同一个会话内执行，直接路径调用服务端使用的同一个 `ToolService.invoke`。对同一工具交替执行两条路径，每条路径有 10 次预热和 200 次计量。P95 使用排序后的线性插值。另开启五个新会话，记录启动、握手和工具发现的合计时间。热路径耗时涵盖客户端 schema 校验、协议传输及结果解码。单独记录商用模型请求时间与 Worker 的拟合时间。

| 工具 | 路径 | 样本数 | P50（ms） | P95（ms） | 与直接基准一致 |
| --- | --- | ---: | ---: | ---: | ---: |
| `list_models` | 直接 | 200 | 0.710 | 0.972 | 200/200 |
| `list_models` | MCP stdio | 200 | 2.773 | 3.855 | 200/200 |
| `get_model_spec` | 直接 | 200 | 0.320 | 0.453 | 200/200 |
| `get_model_spec` | MCP stdio | 200 | 2.255 | 2.839 | 200/200 |

五次冷启动的中位数为 1,526 ms。热调用中位数增加约 1.9–2.1 ms。两组数字支持在同一次 Agent 规划中复用已建立的 MCP 会话。[逐次工具调用记录](evidence/mcp.json)

商用模型计时单独用 Iris 做一次完整规划。百炼 `deepseek-v4.1-flash-1017` 的 5 次模型 API 请求累计 8.437 秒，含网络往返。7 次带 Tool Runtime 的工具调用累计 0.141 秒，整个规划 10.984 秒。该次规划仅生成待审批方案，训练耗时来自第 4 节的 Worker 记录。[模型计时记录](evidence/llm-timing.json)

| 请求 | 系统观察 |
| --- | --- |
| 向 `get_model_spec` 传数字类型模型名 | MCP 客户端校验返回 `INVALID_TOOL_ARGUMENTS` |
| 请求未发现的工具 | 返回 `TOOL_NOT_FOUND` |
| 缺少操作令牌 | HTTP 401 |
| 只读令牌尝试导入演示数据 | HTTP 403 |
| 规划已生成，尚未审批 | 查询到 0 个 Run |

身份控制发生在 FastAPI 的本地操作入口。HPO MCP 本身作为后端启动的本机 stdio 子进程运行，其作用域绑定到当前数据集。

审批策略用集成用例比较。低风险 8-Trial 方案可按用户选项自动提交并留存 `automatic` 审批记录。为 100-Trial 方案申请自动执行时，系统将有效策略定为人工审批，直接提交自动请求返回 `MANUAL_APPROVAL_REQUIRED`，数据库仍只有前一个 Run。复现入口为 `tests/test_06_dashboard_extensions.py::test_automatic_approval_is_bounded_and_audited`。

## 3. 响应超时、Worker 退出和连接恢复

```mermaid
sequenceDiagram
    participant C as 客户端
    participant A as 审批服务
    participant P as App 数据库
    participant W as Worker / Optuna
    C->>A: 已确认方案、版本、指纹与键 K
    A->>P: 事务提交审批和 Run
    P-->>A: 已提交 R
    A--xC: 代理丢弃首次响应
    C->>A: 同键 K 重试同一方案
    A-->>C: 返回原 Run R
    C->>A: 同键 K 提交另一方案
    A-->>C: 409 IDEMPOTENCY_CONFLICT
    W->>P: 领取 Run R
    W-->>P: 记账 8 个 Trial
```

审批响应故障经真实 HTTP 代理注入。第一次提交的响应读超时，同键同方案重试得到同一 Run ID。另一个方案复用相同的键得到 409。一共只创建 1 个 Run，完成 8 个 Trial。[提交和 Worker 事件核对](evidence/http-timeout.json)

训练故障通过两种方式注入。第一种结束一个已领取任务的训练进程，第二种用本机代理断开 App 和 Optuna 两库的已有连接，并在 4 秒内拒绝新连接。两个用例各使用 4 个 Worker、16 个 Trial。恢复时间按注入后第一次观察到完成数增加计量，同时记录终态与协调进程 ID。结果通过应用账本和 Optuna Study 交叉核对。

| 故障 | 注入到新增完成（秒） | 注入到 Run 完成（秒） | 完成 / 失败 | 重复 / 超预算 | 协调进程 |
| --- | ---: | ---: | --- | --- | --- |
| 结束一个训练进程 | 2.719 | 13.172 | 15 / 1 | 0 / 0 | 继续由原进程协调 |
| PostgreSQL 两库断开 4 秒 | 18.547 | 27.515 | 15 / 1 | 0 / 0 | 新进程接回同一个 Run |

数据库恢复连接后，约 14.5 秒观察到下一次完成计数增加。结果确认失败的 Trial 计入原预算，后续继续领取剩余额度。当前记录覆盖本机的短时连接中断和进程退出两种情形。[故障时间线与账本](evidence/faults.json)

## 4. Worker 扩展性

每个并发档位使用相同的 6,400 行合成分类数据、12 个特征、固定数据指纹和同一随机森林配置。数据生成种子为 37，模型方案随机种子为 2021，训练、验证与测试比例为 60/20/20，单个 Trial 使用 1 个模型计算线程。随机森林有 120 棵树，最大深度固定为 10。每组使用 24 个 Trial，每个档位测量三次，轮换档位顺序。固定配置的重复 Trial 用于提供一致计算量。

总时间从启动协调进程起，到 Run 可见终态为止，涵盖协调、Worker 启动、Trial、最终模型拟合和落盘。吞吐量为 24 除以中位总时间，加速比以 1 Worker 的中位总时间为基准，并行效率为加速比除以 Worker 数。TPE 另测 1、4、8 Worker。TPE 随运行过程选取参数，Trial 的计算量可随方案变化。

| Worker 数 | 三次总时间（秒） | 中位总时间（秒） | Trial/秒 | 加速比 | 并行效率 | 最低可用内存（GiB） |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 38.770 / 41.375 / 40.506 | 40.506 | 0.593 | 1.00× | 100.0% | 2.95 |
| 2 | 28.602 / 27.703 / 31.039 | 28.602 | 0.839 | 1.42× | 70.8% | 2.45 |
| 4 | 24.651 / 26.277 / 24.730 | 24.730 | 0.970 | 1.64× | 40.9% | 2.57 |
| 8 | 29.105 / 28.150 / 28.137 | 28.150 | 0.853 | 1.44× | 18.0% | 2.01 |

![1、2、4、8 Worker 的运行耗时与并行加速图](evidence/worker-comparison.png)

12 次固定负载均完成 24 个 Trial，每次的实际 Worker ID 数与配置一致。4 Worker 档在本机这组负载上最快。相较于 4 Worker，8 Worker 的中位总时间增加 3.420 秒，单个 Trial 拟合耗时中位数从 1.068 秒增至 1.490 秒。这个趋势与更多进程共享资源一致。总耗时中还有工作进程启动和数据库协调，当前数据适用于这台机器和这组负载。更重的 Trial、不同 CPU 和跨主机都需要单独测量。

另用 TPE 实际采样，每档一次、每次 16 个 Trial。1、4、8 Worker 的总时间分别为 38.584、23.509、27.415 秒，均完成 16 个 Trial。TPE 的不同配置会产生不同训练量，固定负载组提供本文的加速比基准。[逐次 Worker 记录](evidence/workers.json)

## 5. 复现方式

为 PostgreSQL 测试提供两套独立数据库，并将 `HPO_TEST_APP_DATABASE_URL` 和 `HPO_TEST_OPTUNA_STORAGE_URL` 设为测试地址。两个库的名字需要含 `test`。同一对数据库依次执行各个测试脚本。在仓库根目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py mcp --calls 200
.\.venv\Scripts\python.exe -B scripts/07_milestone_acceptance.py
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py fault
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py workers --repeats 3
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py llm
python scripts/11_course_figures.py docs/evidence/workers.json tmp/worker-comparison.png
```

最后两行分别需要本机商用 API 配置和已有 Matplotlib 环境。实验保留本机临时目录里的全量运行文件。公开证据含分类工具的逐次计时、Trial 编号与状态及故障时间线。

## 6. Bank Marketing 实验

使用 UCI Bank Marketing 发布包 `bank.zip` 中的 `bank-full.csv`，45,211 行、17 列，正类 `y=yes` 占 11.70%。作业中的原始文件与 UCI 原文件的 SHA-256 完全一致。在线 Dashboard 直接上传原始文件，识别分号，预览及目标列统计通过，训练读取得到相同的 45,211 行。基准另生成派生文件，剔除只有通话结束后才知道的 `duration`，保留 15 个输入特征和标签。划分采用随机种子 2021 的分层 60/20/20。验证主指标为 Average Precision（AP），以 `yes` 为正类。数据按随机划分评估，外推到未来的能力仍需时间切分验证。[UCI 数据集与下载](https://archive.ics.uci.edu/dataset/222/bank+marketing)

### 6.1 固定负载的本机扩展性

每档重复相同的 16 个 XGBoost 分类 Trial。每个 Trial 使用 1 个计算线程，固定 320 棵树、最大深度 9、学习率 0.08。关闭早停，逐项对账 App 和 Optuna；未出现失败、重复或超额 Trial。全流程耗时从启动协调进程到 Run 进入终态，Trial 窗口从第一个 Trial 开始到最后一个 Trial 结束，含窗口内的存储与调度。

| Worker | Trial 窗口（秒） | 全流程（秒） | 全流程 Trial/秒 | 全流程加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 49.910 | 66.896 | 0.239 | 1.00× |
| 2 | 29.915 | 47.712 | 0.335 | 1.40× |
| 4 | 19.263 | 41.134 | 0.389 | 1.63× |
| 8 | 13.662 | 40.666 | 0.393 | 1.64× |

8 Worker 相对 1 Worker 的 Trial 窗口加速比为 3.65×，全流程加速比为 1.64×。从 4 增至 8 Worker，Trial 窗口缩短约 29%，全流程缩短约 1%。每档当前测量一次，4 和 8 Worker 的全流程差距需要重复实验确认。四档的验证 AP 均为 0.4016，测试 AP 均为 0.4248。[本机逐次证据](evidence/bank-workers-local-20261204.json)

### 6.2 矩池云单机扩展性

在矩池云已租用的 8 vCPU、40 GiB 实例上复跑相同的固定负载。笔记本负责协调、保存 Study 和结果，云端独立进程执行实际拟合。每档 16 个 Trial 全部完成。远程 PID 数与并发设置一致，本机与云端的验证 AP、测试 AP 也一致。

| 云端 Worker | Trial 窗口（秒） | 全流程（秒） | Trial 窗口加速比 | 全流程加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47.488 | 82.120 | 1.00× | 1.00× |
| 2 | 23.320 | 58.698 | 2.04× | 1.40× |
| 4 | 13.004 | 84.869 | 3.65× | 0.97× |
| 8 | 7.909 | 74.163 | 6.00× | 1.11× |

8 Worker 的 Trial 窗口最短，2 Worker 在本轮的全流程最快。4 Worker 档协调进程启动到首个 Trial 用了 33.39 秒，2 Worker 档为 15.68 秒。最后一个 Trial 到云端最终重拟合 Worker 就绪又分别用了 18.20 秒和 9.74 秒。单轮数据能确认开销集中在哪些阶段，重复测量后才能估计各档的稳定差异。[云端逐次记录与阶段计时](evidence/bank-workers-matpool-20261204.json)

![Bank Marketing 的本机与矩池云 Trial 窗口及全流程耗时，每档各测量一次](evidence/bank-worker-comparison-20261204.png)

### 6.3 等预算模型调参

在同一份派生数据上用 4 个本机 Worker。每个模型 8 个验证 Trial，包含 1 个默认配置，合计 24 个。并行采样会受 Trial 完成顺序影响。根据验证 AP 选定配置后，记录获胜模型的测试 AP。

| 模型 | 完成 Trial | 最佳验证 AP |
| --- | ---: | ---: |
| HistGradientBoostingClassifier | 8 | 0.42849 |
| XGBClassifier | 8 | 0.43286 |
| LGBMClassifier | 8 | 0.43466 |

本轮 LightGBM 验证 AP 最高，独立测试 AP 为 0.44964。三者的本轮差距小于 0.007，仍需多次划分或多个数据集衡量排序稳定性。[模型调参逐次记录](evidence/bank-models-local-20261204.json)

另用 Iris 在矩池云执行 LightGBM 分类并回传模型。Windows 加载回传文件后得到与云端相同的验证 Macro F1 和混淆矩阵。[跨平台产物验收](evidence/lightgbm-matpool-smoke-20261204.json)

## 7. 方案审批对照

固定同一规模的 Iris 快照，比较全人工策略与允许低风险自动确认的策略。真实调用 API 并核对数据库审计，隔离调度入口以测量是否提交 Run。7 个方案各按两种策略尝试自动确认，再检查人工确认、只读身份与指纹不一致。全人工策略的 7 个自动请求均被拒绝。风险分级策略仅放行 8 和 12 Trial 两个低风险方案，13 Trial、513 MiB、601 秒、云端训练和扩大注册表默认搜索区间均要求人工确认。获批的 3 个请求各创建一个 Run，同键重试复用原 Run。只读身份返回 403，指纹不符返回 409。17 个检查均符合预期。[逐项结果](evidence/approval-policy-20261204.json)

## 8. 新增实验复现与课程验收

从 UCI 下载并解压 `bank.zip`，让 `$BankCsv` 指向原始 `bank-full.csv`。沿用第 5 节的独立 PostgreSQL 测试配置。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-boosting.txt
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py bank --bank-csv "$BankCsv" --repeats 1
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py bank --bank-csv "$BankCsv" --tune --repeats 1
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py approvals
```

如已配置并授权相应的矩池云实例，则可用 `--cloud-instance $CloudInstanceId` 复跑第 6.2 节，其中变量填已连接的实例编号。图表从两份逐次记录生成。

```powershell
python scripts/11_course_figures.py docs/evidence/bank-workers-local-20261204.json tmp/bank-worker-comparison.png --compare-with docs/evidence/bank-workers-matpool-20261204.json
```

W14-A 报告可将第 2 节工具协议、第 3 节故障语义和第 7 节授权边界作为主实验，第 4、6 节作为异步执行的性能实证。课程期末要求可运行代码与复现说明打包 ZIP，报告按 IEEE Transactions 模板提交 PDF 且不超过 5 页，另交一张 PDF 海报。课程说明写明海报截止时间为 2026 年 12 月 23 日 18:00，报告与代码截止时间以课程平台为准。已有结果覆盖直接调用与 MCP、审批、故障注入、本地 Worker 和单台云机。跨云机扩展、扩大故障重复样本、独立 Agent Benchmark 官方评分仍需单独验证。

## 9. 正式实验的研究问题与新增证据

结合 [实验设计 V1.0](../ML%20Agent%20分布式系统课程实验设计%20V1.0.md) 与 [项目研究目标](../PROJECT_VISION_AND_RESEARCH_OBJECTIVES.md)，用 ML 任务提供真实工作负载，分别检验工具协议、失败语义、调度性能和审批策略。报告中将预测分数与系统指标独立报告。

| 实验 | 主要对照 | 判断依据 |
| --- | --- | --- |
| EXP-01 工具调用 | 直接函数、MCP SDK、客户端预校验，以及首次错误反馈对照 | 合法输出一致性、无效 RPC 数、P50/P95、恢复后是否生成符合约束的方案 |
| EXP-02 故障恢复 | 已提交但丢失响应、单个 Worker 退出、测试库连接断开 | 同键 Run ID、唯一 Trial 编号、恢复进度和终态、失败预算占用 |
| EXP-03 Worker 扩展性 | 同一固定工作量下 1、2、4、8 Worker | Trial 窗口、全流程耗时、吞吐量、阶段等待和重复间波动 |
| EXP-04 风险审批 | 全人工策略与允许低风险自动确认的策略 | Run 创建数、授权与过期状态、重复提交和审批审计 |

### 9.1 EXP-01 客户端校验与错误反馈

使用真实 stdio MCP 和同一个后端工具实现，两种只读工具在三条路径上各测 200 次，共 1,200 个热调用，输出全部与直接路径一致。SDK 路径保留服务端校验，客户端预校验路径在发送前检查已发现的工具及其 JSON Schema。

| 工具 | 直接 P50 / P95（ms） | MCP SDK P50 / P95（ms） | MCP 加客户端预校验 P50 / P95（ms） |
| --- | ---: | ---: | ---: |
| `list_models` | 1.161 / 1.751 | 3.542 / 4.700 | 3.633 / 4.568 |
| `get_model_spec` | 0.480 / 0.720 | 2.999 / 3.930 | 3.033 / 3.914 |

在错误参数类型和未发现工具两个探针中，仅经过 SDK 的路径各发出 1 个 MCP 请求，客户端预校验路径均在发送前拦截。两条路径都给出了错误码。5 次冷会话启动与发现合计中位数为 1,756.2 ms。[原始计时与 RPC 探针](evidence/mcp-client-schema-20261204.json)

固定同一条 Iris 规划需求、任务约束及商用模型 `deepseek-v4.1-flash-1017`。每轮注入同一个已知错误作为起点，再由真实模型完成后续调用。4 种起始错误为错误参数类型、未知工具、未注册模型、指标不匹配，各重复 3 次，并交替两种首次反馈的执行顺序。两组校验规则一致，实验只改变模型第一次看到的是通用失败提示，还是包含编码及具体信息的错误反馈。主要终点要求方案获校验且模型、目标列、指标和 Trial 预算与需求一致。

| 首次反馈 | 合规方案 | 规划 P50 / P95（秒） | 后续工具调用中位数 | 单次规划 Token 中位数 |
| --- | ---: | ---: | ---: | ---: |
| 通用失败提示 | 12/12 | 8.878 / 10.901 | 5 | 19,051.5 |
| 结构化错误 | 12/12 | 8.759 / 12.172 | 5 | 19,268.5 |

两组在这组清晰、可纠正的任务上达到了相同的恢复率。各次规划使用同一需求，重复运行描述该工作负载的波动。结构化反馈对需要澄清目标或修改冲突约束的复杂任务是否有增益，仍待扩大任务集验证。[24 次规划记录及 Token 用量](evidence/mcp-error-feedback-20261204.json)

### 9.2 EXP-04 审批状态补测

在第 7 节的 17 项基础上补测无令牌、版本失配和方案过期，共 20 项。无令牌返回 HTTP 401，版本失配与过期分别返回 `PLAN_VERSION_CONFLICT`、`PLAN_EXPIRED`。三项补测均未创建 Run。三条成功提交保留审批审计，同键重试仍复用原 Run。结果来自真实审批接口与独立测试库，人工时间与操作体验需要使用者实验另行测量。[20 项接口证据](evidence/approval-policy-extended-20261204.json)

### 9.3 Agent Benchmark 接入边界

优先筛选 MLAgentBench 的 `spaceship-titanic` 分类和 `house-price` 回归。官方环境支持代码和文件操作，Kaggle 任务的官方数据准备要求可用的认证，个别竞赛需要同意规则。课程项目可以先适配受注册表约束的表格任务，再记录原始任务版本、划分、指标及评价器。DSBench 的建模子集可作为后续扩展。当前 Iris 和 Bank Marketing 实测属于本系统的工作负载评估。[MLAgentBench 官方环境](https://github.com/snap-stanford/mlagentbench#setup) · [DSBench 官方仓库](https://github.com/BA-bench/BA-bench/tree/main/DSBench)

```powershell
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py mcp --calls 200 --compare-client-schema
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py feedback --repeats 3
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py approvals
```

### 9.4 EXP-03 新租实例上的三轮重复

在新增的矩池云实例 `2155530` 上运行与第 6.2 节相同的 Bank Marketing 数据快照、XGBoost 训练配置和 16-Trial 全局预算。该实例提供 8 vCPU、40 GiB，实测 CPU 为 Xeon Platinum 8260L。三轮顺序为 `1→2→4→8`、`2→4→8→1`、`4→8→1→2`。首轮后，复测脚本的计数变量重名导致下一轮调度中断。修复后保留首轮追加日志，按原顺序续跑后两轮。12 个 Run 的 App 和 Optuna 账本一致，192 个 Trial 均完成，零重复、零超额。根据云端实际拟合起止时间，每档的峰值重合拟合数均达到对应 Worker 数。

| Worker | Trial 窗口中位数（秒） | 全流程三次（秒） | 全流程中位数（秒） | Trial 窗口 / 全流程加速比 | 全流程 Trial/秒 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 49.510 | 97.530 / 84.371 / 84.164 | 84.371 | 1.00× / 1.00× | 0.190 |
| 2 | 24.474 | 92.813 / 69.092 / 59.001 | 69.092 | 2.02× / 1.22× | 0.232 |
| 4 | 12.746 | 61.685 / 61.701 / 51.380 | 61.685 | 3.88× / 1.37× | 0.259 |
| 8 | 7.918 | 74.229 / 67.004 / 56.550 | 67.004 | 6.25× / 1.26× | 0.239 |

4 Worker 的全流程中位数最短，约每秒 0.259 个 Trial。8 Worker 的 Trial 窗口再缩短约 38%，但从协调进程启动到首个 Trial 的中位时间由 20.37 秒升至 29.77 秒，最终重拟合 Worker 就绪到结束的中位时间由 12.31 秒升至 17.31 秒。全流程的波动与准备、连接、结果收尾等阶段相关，现有分段计时可定位等待阶段，单独归因于网络或数据库需要进一步拆分。所有档位得到相同的验证 AP 0.40157 和测试 AP 0.42476。原实例与新实例分别执行独立 Study。[12 个 Run、192 个 Trial、远程拟合区间与分段耗时](evidence/bank-matpool-2155530-repeats-20261204.json)

![新实例的重复测量，每组散点为 3 次实测，折线为中位数](evidence/bank-matpool-2155530-repeats-20261204.png)

### 9.5 EXP-02 故障恢复重复测量

使用 7,800 行固定种子的合成分类数据、4 个本机 Worker 和每 Run 16 个 Trial。在首批 Trial 运行时分别结束一个测试 Worker，或通过代理将 App 库与 Optuna 库的连接同时切断 4 秒。每种故障各跑 3 次，交替执行顺序。注入前读取已完成 Trial 计数，注入后观察计数首次增长，并核对 Run 终态及两套账本。

| 故障 | 恢复进度中位数（范围，秒） | Run 完成中位数（范围，秒） | 每次失败 Trial | 完成 Run |
| --- | ---: | ---: | --- | ---: |
| 单个 Worker 退出 | 2.594（2.500–3.062） | 15.453（13.453–15.500） | 1 / 1 / 1 | 3/3 |
| PostgreSQL 双连接断开 4 秒 | 21.859（20.688–23.016） | 31.609（30.485–33.172） | 2 / 3 / 3 | 3/3 |

进度时间与完成时间均从注入时刻计量。三次 Worker 退出由原协调进程继续推进，三次数据库断连均由新协调进程接手同一个 Run。6 个 Run 的 96 个 Trial 记录逐项对账，85 个成功、11 个失败，零重复、零超额。故障时已经占用额度的失败 Trial 留在原账本。样本覆盖首批 Trial 中的两种独立故障，后续可对照健康长任务与多故障组合。[6 次故障时间线与 Trial 账本](evidence/fault-repeats-20261204.json)

## 10. 重复实验的复现方式

以下命令在同一台待测云机上轮换并发档位的运行顺序。请使用第 5 节的两套独立 PostgreSQL 测试地址。准备和测试采用单独的云端连接配置。运行命令前，将 `$BankCsv` 设置为 UCI 原始 `bank-full.csv`，将 `$CloudInstanceId` 设置为已授权的在租实例编号。

```powershell
$CloudExperimentRoot = Join-Path (Get-Location) "tmp\course-profile-$CloudInstanceId"
$env:PROJECT_ROOT = $CloudExperimentRoot
$env:DATA_DIR = Join-Path $CloudExperimentRoot 'data'
$env:LOG_DIR = Join-Path $CloudExperimentRoot 'logs'
.\.venv\Scripts\python.exe -B scripts/11_prepare_matpool_worker.py --instance-id $CloudInstanceId
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py bank --bank-csv "$BankCsv" --cloud-instance $CloudInstanceId --repeats 3
.\.venv\Scripts\python.exe -B scripts/10_course_experiments.py fault --repeats 3
```

复跑使用同一对测试库时，应依次完成 Worker 扩展性和故障注入。故障脚本只对测试 Run 所属进程及测试数据库的连接代理注入故障。

```powershell
python scripts/11_course_figures.py docs/evidence/bank-matpool-2155530-repeats-20261204.json tmp/bank-cloud-repeats.png
```

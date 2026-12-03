# Tool Runtime 与本地 Worker 对照实验

实验日期为 2026-12-03。课程选题 W14-A 研究工具调用扩展到协议服务后所需的接口契约、服务发现、鉴权、幂等、超时和重试。本文使用机器学习调参作为真实后台工作负载。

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

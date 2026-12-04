# B 模块：Qwen、ReAct 和 MCP

本模块在已有数据集、模型注册表与 RunPlan 上增加自然语言规划入口。Qwen 选择工具和提出方案；ReAct 组织多步调用和观察；MCP 负责真实跨进程发现与调用。最终返回等待审批的方案，A 的审批服务随后负责版本、权限和 Run 提交。

## 当前交付及验收边界

已实现 Qwen OpenAI-compatible API、真实 MCP 2.3.0 stdio Server/Client、自定义有界 ReAct、四个只读工具、规划 CLI、调用轨迹及对应测试。默认运行真实 Qwen，缺少 API key 会在导入演示数据和连接 MCP 前报错。

本地验收采用 Python 3.11.18 / macOS。Iris 固定模拟模型回复经过真实 MCP，4 轮、5 次调用后返回 `PLAN_READY`，其中方案为 `PENDING_APPROVAL`，两个模型共 8 个 Trial、指标 `f1_macro`。完整测试 101 项通过，其中 51 项为新增 Agent/MCP 测试。Qwen HTTP 协议和完整接线由 MockTransport 验证；未调用云端 Qwen，未产生真实 Qwen 规划证据。原 Windows 启动脚本保留，M4 Windows 运行需另行实测。

不包含实验审批、网页自然语言入口、HTTP 实验提交、工具自动重试、正式故障注入、MCP 开销测量或多 Worker 实验。这些分别由 A、D、C 继续完成。原 M3 的开发提交 CLI 仍独立存在。

## 文件与职责

| 文件 | 职责 |
|---|---|
| `app/agent/config.py` | 后端 Qwen 配置、超时和调用预算 |
| `app/agent/contracts.py` | 工具错误、方案草稿、等待审批方案和 Agent 输出 |
| `app/agent/qwen.py` | HTTP 客户端、function calling 响应解析和参数 JSON 校验 |
| `app/agent/tools.py` | 复用现有数据集/注册表/RunPlan 的四个业务操作 |
| `app/mcp_server.py` | MCP stdio 子进程服务 |
| `app/agent/mcp_client.py` | 服务启动、工具发现、客户端 schema 校验和调用入口 |
| `app/agent/react.py` | 自定义循环、观察反馈、停止条件和方案证据校验 |
| `app/agent/demo.py` | 固定模拟模型，仅用于离线演示和测试 |
| `scripts/05_agent.py` | 规划 CLI 和证据文件落盘 |
| `tests/test_05_agent.py` | MCP、ReAct、Qwen HTTP 及审批边界测试 |

`config.py` 从项目 `.env` 和进程环境读配置，环境优先。API key 不进入配置 repr、工具子进程环境或轨迹。配置限制每次模型和工具请求的超时、模型轮数、总工具次数及最大输出 token；Qwen 客户端启动时另行检查 key。

`contracts.py` 明确区分模型提出的 PlanDraft、服务校验后的 PendingPlan 和 AgentResult。PlanDraft 不能带任意模型规范或执行代码；PendingPlan 携带现有 RunPlan 及其哈希。这里没有另造一套 Worker 计划协议。

`qwen.py` 使用 HTTPX 调用 `/chat/completions`，传递 MCP 发现的 function schema 和完整消息历史。响应只保留公开 content/tool_calls，关闭 Qwen thinking；不记录 `reasoning_content`。请求不自动重试、不跟随重定向；服务错误只保留状态码，不把供应商响应正文传给用户或写进轨迹。

`tools.py` 同步提供业务操作，`mcp_server.py` 用线程执行这些操作，避免 CSV/SQLite 处理阻塞 MCP 协议循环。服务器 stdout 只传 MCP 消息，诊断写 stderr。业务层和 MCP 都不调用 `RunStore.submit` 或训练接口。

`mcp_client.py` 通过当前 Python 解释器启动 `python -m app.mcp_server`，显式传递与主应用一致的数据路径和本次 Dataset ID。完成 `initialize` 后调用 `tools/list`，支持有界分页；发现的 JSON Schema 用于客户端校验和 Qwen 工具定义。服务端独立校验，不能靠绕过客户端放行非法输入。

`react.py` 将每轮 assistant 的全部 tool_calls 顺序执行，并按 `tool_call_id` 写回 tool 消息。失败结果同样反馈给下一轮。对拟选的每个模型，必须有数据集、模型列表及参数规范的成功观察；方案通过校验工具后，最终文本才能声明 `PLAN_READY`。再次校验失败会作废本次循环此前保存的方案。

`demo.py` 不解析自然语言，它只针对固定的分类需求生成预定回复。`05_agent.py --mode scripted` 明确标注这种模式，并拒绝自定义 `--message`。真实自然语言使用默认的 `--mode qwen`。

`05_agent.py` 可导入公开 Iris 或读取已有 Dataset ID。它保存请求、可观察轨迹及结果，输出实际路径。`test_05_agent.py` 使用真实 MCP 子进程和模拟 Qwen HTTP/回复，验证正向流程、错误恢复、参数边界和进程回收。

## 本地运行

在仓库根目录使用 Python 3.11 创建或复用虚拟环境，安装 `requirements.txt`。`requirements.lock.txt` 在原 M0–M3 固定版本后追加 MCP 依赖，并为 Windows 的 `pywin32` 设置平台标记。MCP v2 依赖 httpx2；Qwen 和原 TestClient 继续使用 httpx 0.28.1。本地验收前检查锁文件依赖关系。

macOS / Linux：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python scripts/05_agent.py --demo iris --mode scripted
```

Windows：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe scripts/05_agent.py --demo iris --mode scripted
```

只在尚无 `.venv` 时创建环境。没有 `.env` 时路径由源码位置推导。若使用 `.env.example`，将 `PROJECT_ROOT` 改为自己的绝对目录，不保留示例盘符。

真实模式把 `QWEN_API_KEY` 配置在后端 `.env` 或进程环境；地址和模型应与账户地域、可用模型一致。默认中国内地地址为 `https://dashscope.aliyuncs.com/compatible-mode/v1`，模型为 `qwen-plus`。

```bash
.venv/bin/python scripts/05_agent.py --demo iris --mode qwen \
  --message "对 target 做分类，对比逻辑回归和随机森林，共 8 个 Trial，以 f1_macro 为指标"
```

已有数据先在网页保存用户确认的目标列，再传本机 Dataset ID：

```bash
.venv/bin/python scripts/05_agent.py --dataset-id YOUR_DATASET_ID --mode qwen \
  --message "用逻辑回归分类，共 6 个 Trial，评价 accuracy"
```

Agent 不按列名或数据类型擅自保存目标列。需要新增目标列选择或多轮会话时，由 A 的产品接口实现。每次 CLI 规划是一段独立会话，`NEEDS_INPUT` 后用户补充需求再运行。

CLI 退出码：`PLAN_READY` / `NEEDS_INPUT` 为 0；运行错误或调用上限为 1；配置/输入错误为 2。MCP 启动失败输出错误，已有证据目录保留。

## 工具协议

| 工具 | 输入 | 成功结果 |
|---|---|---|
| `inspect_dataset` | `dataset_id` | 行列数、列摘要、目标列及分布、数据 SHA256 |
| `list_models` | 可选 `task_type` | 注册模型的名称、框架、任务和描述 |
| `get_model_spec` | `model_name` | 参数空间、默认值、指标、资源与能力 |
| `validate_model_config` | 模型、任务、参数、指标和资源 | 已校验参数及指标优化方向 |
| `validate_experiment_plan` | `plan`，符合 PlanDraft | `PENDING_APPROVAL`、`run_plan`、`plan_hash` |

`inspect_dataset` 只查询本次绑定的数据集，不返回原始行、文件路径或文件名。SHA256 来自入库记录；实际原始文件完整性仍由现有执行层在训练前验证。列名和类别值视为数据，不作为指令。

`list_models` 和 `get_model_spec` 沿用同一注册表，共覆盖分类、回归、聚类和降维 16 个审核模型。`validate_model_config` 可查询优化方向并验证参数、指标、任务与资源。新增模型通过注册表和适配器的显式定义接入。

`get_model_spec` 对未知模型返回 `MODEL_NOT_FOUND`。模型请求不能静默替换。参数空间来自注册表，模型可以选择固定参数，但不能扩大搜索范围或添加未知参数。

`validate_experiment_plan` 检查草稿类型、数据范围、指纹、目标列、模型、指标、预算、固定参数和资源配置。预算包含每个模型最少一次的 baseline Trial。每模型上限默认 100，未指定总额时以模型数乘以每模型上限计算，四模型最多 400 次。每模型连续 10 个有效 Trial 未改善时默认早停，分数方向由评价指标决定。默认种子 2021、CPU 单线程、512 MiB、60%/20%/20% 切分。服务冻结 RunPlan 和模型规范。

这是方案配置校验，不训练模型，不扫描全部数据来保证每种切分均可执行。现有 Adapter 对类别样本、分区覆盖、输入完整性和资源进行后续执行检查。测试集不参与调参；最终评估沿用现有 Worker。

MCP 同时返回 TextContent 中的 JSON 和 `structuredContent`。失败设置 `isError=true`。统一业务结果：

```json
{
  "ok": false,
  "data": null,
  "error": {
    "code": "INVALID_TOOL_ARGUMENTS",
    "message": "工具参数未通过已发现的 JSON Schema。",
    "details": {"paths": [["plan", "total_trials"]]},
    "retryable": false,
    "execution_status": "NOT_EXECUTED"
  }
}
```

输入错误不执行工具；业务校验失败不训练或提交。MCP 请求超时/连接错误标记 `execution_status=UNKNOWN`，表明客户端无法确认服务处理是否完成。`retryable` 供 D 的策略判断，B 不自动重试。该状态即使对于只读工具也保留。

## 给 A 的规划入口

```python
from app.agent.config import AgentSettings
from app.agent.contracts import AgentRequest
from app.agent.qwen import QwenClient
from app.agent.react import run_agent
from app.config import Settings

settings = Settings.load()
agent_settings = AgentSettings.load()
request = AgentRequest(dataset_id=dataset_id, message=user_message)
async with QwenClient(agent_settings) as model:
    result = await run_agent(request, model, settings, agent_settings)

if result.status == "PLAN_READY":
    pending = result.plan
    # A 在这里持久化 Plan ID/版本/所有权，让用户看到并批准具体方案。
    # 审批后再校验数据/规范、审批版本、权限与幂等键，提交 pending.run_plan。
```

示例位于调用方已有的 async 函数中；`dataset_id` 和 `user_message` 由产品接口提供。调用方负责 Qwen 客户端生命周期，`run_agent` 负责 MCP 连接生命周期。模型/API 运行错误以 AgentResult 的 error 返回；MCP 启动/发现异常向调用方抛出，CLI 已处理，HTTP 集成时应映射统一错误。

输出状态为 `PLAN_READY`、`NEEDS_INPUT`、`ERROR` 或 `LIMIT_REACHED`。只有 `PLAN_READY` 附带 PendingPlan。Plan ID、版本、用户所有权、审批记录和 Run ID 不在 B 的结果中。`plan_hash` 的 JSON 序列化和哈希算法与现有 RunStore 完全一致，可供 A 对照方案，但它本身不代表用户审批。

如 A 持久化或接收来自外部的 PendingPlan，应再次验证结构和哈希。审批时展示冻结的实际方案；任何更改都应形成新版本并重新审批。Worker 的执行契约无需随 B 的规划层改变。

## 给 D 的调用入口

MCP 入口：

```python
from app.agent.mcp_client import connect_mcp

async with connect_mcp(settings, dataset_id, timeout_seconds=15) as runtime:
    reply = await runtime.invoke(
        "inspect_dataset", {"dataset_id": dataset_id},
        request_id="request-001", tool_call_id="tool-001",
    )
```

业务直接调用入口：

```python
from app.agent.tools import ToolService

reply = ToolService(settings, allowed_dataset_id=dataset_id).invoke(
    "inspect_dataset", {"dataset_id": dataset_id}
)
```

两种入口共用业务实现与 ToolReply。D 可包装 runtime，在同一请求中保存调用 ID、尝试次数和策略；MCP 请求 `_meta` 已携带 `request_id` / `tool_call_id`。服务地址目前由本地模块入口定位，`tools/list` 发现的是工具，不是网络服务目录。远程 HTTP、身份鉴权与权限不属于当前本地 stdio 实现。

正式比较时先建立 MCP 连接再测稳定调用，并单独记录冷启动/发现开销。固定相同数据和工具参数、重复次数及机器条件，分别测业务直接调用和 MCP 调用。不要把 Qwen 推理耗时混进 MCP 协议开销。ReAct 的单次 `tool_result.duration_ms` 包含参数处理、客户端校验和 MCP 往返，只作开发证据。

创建任务后的响应丢失需要 A/D 在审批后的写入接口实现故障注入。当前四个工具均只读，不能用这条规划轨迹证明 Run 创建幂等性。

## 核心时序

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant A as ReAct Agent
    participant Q as Qwen API
    participant C as MCP Client
    participant S as MCP Server 子进程
    participant B as 数据集与模型注册表
    participant P as A 的审批模块（待接入）
    U->>A: 已上传 Dataset ID + 分类需求
    A->>C: 启动配置的本地服务
    C->>S: initialize
    S-->>C: 协议能力
    C->>S: tools/list
    S-->>C: 工具名称 + JSON Schema
    C-->>A: 转换为 function calling schema
    loop 最多 10 轮 / 24 次工具调用
        A->>Q: 用户需求 + 历史观察 + 工具定义
        Q-->>A: assistant.tool_calls
        loop 本轮全部调用
            A->>C: 工具名、参数、关联 ID
            C->>C: 客户端 schema 校验
            C->>S: tools/call
            S->>S: 服务端 schema 与业务校验
            S->>B: 查数据 / 模型 / 校验 RunPlan
            B-->>S: 数据或业务错误
            S-->>C: structuredContent + isError
            C-->>A: ToolReply
            A->>A: 写入匹配 tool_call_id 的观察
        end
    end
    A->>Q: 校验成功的方案观察
    Q-->>A: 最终状态与说明
    A->>A: 仅接受工具校验后的实际方案
    A-->>U: PLAN_READY + PENDING_APPROVAL + plan_hash
    A-->>P: 规划输出（后续集成）
    Note over P: 审批、Run 提交、Worker 执行由 A/C 接入
    A->>C: 关闭连接
    C->>S: 回收子进程
```

## 测试与证据

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_05_agent.py -q
# 需要把测试产物放到仓库外时：
AGENT_HPO_TEST_ROOT=/tmp/agent-hpo-tests \
  .venv/bin/python -m pytest -q -o cache_dir=/tmp/agent-hpo-pytest-cache
```

默认测试不联网、不消耗 Qwen 配额、不租赁资源。真实 MCP 集成测试验证握手/发现、schema 双侧校验、范围限制、结构化结果、完整规划和退出后无遗留子进程。模拟模型验证并列调用、错误反馈、缺少输入、未经校验的最终方案、再次校验失败、重复调用 ID 和停止上限。MockTransport 验证真实 Qwen 客户端的消息字段、工具协议、认证/限流/服务错误、超时、截断与空响应，并串起 Qwen 客户端、ReAct 和真实 MCP。

CLI 的 request 文件标注 `qwen` / `scripted`。trace 文件记录实际工具调用和观察，result 文件保存方案与状态。运行文件在 `logs/`、`data/`、`tmp/`，被 Git 忽略并保留，不上传密钥、数据库或原始数据。报告里的真实 Qwen 轨迹需在配置 API key 后另行运行并复核。

参考：[阿里云 Qwen function calling](https://help.aliyun.com/zh/model-studio/qwen-function-calling)、[MCP Python SDK v2 迁移说明](https://py.sdk.modelcontextprotocol.io/v2/migration/)、[MCP tools 协议](https://modelcontextprotocol.io/specification/latest/server/tools)。

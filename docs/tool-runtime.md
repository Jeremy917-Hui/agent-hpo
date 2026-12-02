# Tool Runtime：超时、重试与故障注入（issue #3）

成员 D 的交付说明。代码在 `app/tool_runtime.py`、`app/tool_calls.py`、`app/tool_faults.py`，
测试在 `tests/test_05_tool_runtime.py`，实验脚本为 `scripts/05_tool_faults.py` 与
`scripts/06_tool_latency.py`。本模块不导入 FastAPI、Optuna、sklearn 或 Qwen，只包裹一个可替换的调用入口。

## 1. 三层概念

| 层 | 作用 | 代码 |
|---|---|---|
| 传输 `transport` | 只负责“把请求送到对面并拿回结构化 dict” | `DirectTransport`、`HttpTransport`（脚本内）、B 的 MCP 客户端 |
| 运行时 `ToolRuntime` | 超时、重试次数、退避、错误分类、调用记录 | `ToolRuntime.invoke` |
| 证据 `ToolCallStore` | SQLite `tool_call_records` + 追加写入 `logs/tool_calls.jsonl` | `app/tool_calls.py` |

`transport(payload, idempotency_key, timeout_seconds) -> dict` 是唯一需要替换的接口，
所以直接调用、HTTP、MCP 走同一套超时和重试逻辑，测量结果可比。

## 2. 错误语义：`effect` 比 `retryable` 更重要

超时之后唯一重要的是：**对面到底执行了没有**。因此每个错误都带 `code`、`retryable` 和 `effect`。

| effect | 含义 | 是否可重试 |
|---|---|---|
| `NOT_EXECUTED` | 请求没有进入执行（连接被拒、限流、schema 校验失败） | 可以，同键重试 |
| `UNCERTAIN` | 可能已经执行（客户端超时、连接中断、写后 5xx） | 不能盲目重试，必须先按幂等键核对 |
| `DEFINITE` | 收到了明确答复，成功或明确拒绝（权限、未审批、幂等冲突） | 不能重试 |

错误目录（`ERROR_CATALOG`，测试与文档共用同一张表）：

| code | retryable | effect | 触发场景 |
|---|---|---|---|
| `TOOL_NOT_FOUND` | 否 | DEFINITE | 工具发现失败 |
| `INVALID_ARGUMENTS` | 否 | NOT_EXECUTED | schema 校验失败，服务端未执行 |
| `UNAUTHENTICATED` | 否 | DEFINITE | 缺少凭据 |
| `PERMISSION_DENIED` | 否 | DEFINITE | 权限不足 |
| `NOT_APPROVED` | 否 | DEFINITE | 方案未审批或审批版本过期 |
| `IDEMPOTENCY_CONFLICT` | 否 | DEFINITE | 同键不同载荷 |
| `TOOL_TIMEOUT` | 是 | UNCERTAIN | 客户端等待响应超时 |
| `TOOL_UNAVAILABLE` | 是 | NOT_EXECUTED | 连接被拒 / 服务未就绪 |
| `TOOL_RATE_LIMITED` | 是 | NOT_EXECUTED | 限流，未执行 |
| `TOOL_INTERNAL` | 是 | UNCERTAIN | 服务端内部错误或连接中断 |
| `RETRY_EXHAUSTED` | 否 | UNCERTAIN | 次数或总预算用尽，`details` 带 `last_code` |
| `TOOL_CONTRACT_VIOLATION` | 否 | DEFINITE | 返回值不是约定的结构化 dict |

服务端返回的结构化错误（例如 `RunStore` 的 `LOCAL_QUEUE_FULL`）会保留原 code，并标为
`DEFINITE`：服务端已经处理并明确拒绝，重试不会改变结果。本地未知异常标为
`TOOL_INTERNAL` 且不重试——那是代码缺陷，不是网络抖动；网络异常由传输层映射成
`TOOL_UNAVAILABLE` / `TOOL_TIMEOUT`。

## 3. 重试预算

`RetryPolicy` 同时限制三件事，任何一条先到就停：

- `max_attempts`：总投递次数（默认 3）；
- `timeout_seconds`：单次等待上限（默认 5s）；
- `total_budget_seconds`：整个调用的总时间（默认 20s），退避后预计超过预算就直接停；
- 退避为 `min(base × 2^(n-1), max)` 加抖动，避免多个 Worker 同步重试。

超时通过守护线程 + `join(timeout)` 实现。超时后放弃的是**等待**，不是服务端线程：
写请求可能仍然提交成功，这正是“Run 已写入、客户端响应超时”的真实语义，也是它必须
被标成 `UNCERTAIN` 的原因。

## 4. 幂等与核对

- `write=True` 时运行时会生成或沿用幂等键，**所有重试复用同一个键**；
- `reconcile(key)` 是核对入口：查询服务端是否已有该键的记录，有就返回，运行时把状态标为
  `RECONCILED`，直接采用服务端的结果；
- 没有 `reconcile` 时，不确定的写请求停在 `UNKNOWN`，交给调用方查 Run 状态，绝不盲目重发。

**核对和落盘自己失败时，不让调用方“看不见”。** 这两处都是要碰数据库的，正好是最容易出事的地方：

- `reconcile` 抛异常（库不可达、查询超时）时，运行时不把异常抛给调用方，而是保留原始的
  `UNCERTAIN`，把 `reconcile_error` 并入错误 `details` 后继续按策略处理。否则调用方只看到
  “调用失败了”，会再提交一次。
- 证据落盘失败（磁盘满、库被锁）时，调用本身仍按结果返回，记录留在内存并把
  `store_error` 写在记录里。写请求可能已经在服务端生效，此时抛异常同样会诱发重发。

调用方拿到的四种终态：`OK`、`RECONCILED`、`ERROR`（明确失败）、`UNKNOWN`（必须先查状态）。

## 5. 证据字段

每条记录有 `tool_call_id`，并按契约带上 `request_id`、`run_id`、`worker_id`、`trial_number`、
`approval_id`，可与 Run、Worker、Trial 事件用同一组 id 关联。此外记录：

- `attempts[]`：每次投递的开始时间、耗时、错误码、effect；
- `duration_ms`、`server_ms`、`client_overhead_ms`（单次调用时才有值，重试场景下不含退避）；
- `payload_sha256`、`result_sha256`：不落原始载荷和原始结果，避免把用户数据和模型输出写进日志；
- `idempotency_key`：与 `hpo_runs.idempotency_key` 同名，可直接 JOIN；
- `store_error`：仅在证据落盘失败时出现，说明这条记录只存在于内存里，报告里不能当作已留证。

## 6. 复现命令（Windows，Python 3.11）

```powershell
cd <自己的 agent-hpo 克隆目录>
$env:TEMP=(Get-Location).Path + '\tmp'; $env:TMP=$env:TEMP

# 全量测试（含新增 20 项）
.\.venv\Scripts\python.exe -m pytest -q

# 故障注入：Run 已写入、客户端响应超时（自建 Iris 数据集，无需手动准备）
.\.venv\Scripts\python.exe scripts/05_tool_faults.py --demo iris

# 直接调用 vs HTTP 调用：成功率与 P50/P95
.\.venv\Scripts\python.exe scripts/06_tool_latency.py --iterations 200
```

`05_tool_faults.py` 依次验证四件事，任何一项不符就返回非零：

1. 注入“写入成功、响应丢失”后状态为 `UNKNOWN`，且只投递一次；
2. 同键同载荷重试返回**原 Run ID**，数据库里该键仍只有 1 条；
3. 同键改载荷返回 `IDEMPOTENCY_CONFLICT`，不新增 Run；
4. 同样注入但提供核对入口时收敛为 `RECONCILED`，服务端仍只有 1 条 Run。

证据写入 `logs/tool_runtime/fault_injection_<UTC>.json`，同时写入 `logs/tool_calls.jsonl`。
默认会取消实验创建的 Run（`--keep` 可保留）。

`06_tool_latency.py` 默认自己拉起本地服务（随机端口，结束即关闭），也可用 `--base-url`
指定已启动的服务。输出 JSON + CSV，CSV 每行一次调用，可直接用于画图。
`--transports custom --call-module pkg.mod:func` 用来接入 B 的 MCP 客户端：MCP 服务就绪后
只需提供 `func(payload, key, timeout) -> dict`，不需要改动测量脚本。

## 7. 当前边界与已知不足

**测量本身会改变测量结果。** `ToolRuntime` 每调用一次就写一条 SQLite 记录加一行 JSONL，实测这部分
约 1 ms：`models.list` 直接调用 P50 在记录时约 1.5 ms，`--no-record` 时约 0.4 ms。做延迟对比时要么
关掉记录，要么明确声明“含证据落盘”。这两种数不能混在一张表里。

**单次测量不可用于报告。** 本机同一脚本连跑三次，HTTP P50 分别是 6.3 / 3.1 / 2.7 ms，第一次明显受
冷启动和机器负载影响。正式数据至少重复 5 次、丢掉第 1 次、报告各次的中位数与范围，并写清 CPU 型号、
核数、电源模式。目前文档里的数字只是“脚本能跑通”的验证值。

**进程内注入不等于真实跨进程超时。** `05_tool_faults.py` 用 `DirectTransport` 模拟“服务端写完、
响应丢失”，验证的是状态机与幂等语义，不是真实网络丢包。它可以直接包住真实传输
（`FaultTransport(HttpTransport(...), [Fault("execute_then_timeout")])`），但当前 M3 的 HTTP 入口
只有读接口，写入口要等总工 A 的 #1 落地后才能跑真正的跨进程版本。这一点必须在报告里写明。

**没有核对 Worker 事件。** 脚本只核对 `hpo_runs` 的创建次数，没有 Worker 事件时间线，因为实验里
不启动 Worker。issue 里“核对 Run ID、创建次数和 Worker 事件”中的第三项要等 #4 的 Worker 事件接口。

**超时放弃的是等待线程，线程本身还在跑。** 守护线程在超时后被丢下，服务端写完才结束。这是真实语义，
但高频超时会积累短时线程；当前没有并发上限，只受 `total_budget_seconds` 约束。

**存储不适合多进程高并发。** 每次调用开一个 SQLite 连接并 fsync，8 Worker 并发时会成为瓶颈，也会
污染性能数据。多 Worker 阶段需要批量写或换 PostgreSQL，属于 #4 的范围。

**`logs/tool_calls.jsonl` 不轮转。** 长时间压测会把文件写大；单次实验几百行没问题，正式压测前要清空
或按 Run 分文件。

**结果是本机数字，不是结论。** `server_ms` 只有进程内传输能拿到；HTTP 传输只能给“HTTP P50 − direct P50”
的派生值，已在输出里标 `derived`。

**其余边界：** 本模块不实现 MCP 协议、鉴权和审批，只记录调用方传入的 `approval_id`，鉴权与 Run 入口
仍归总工 A；服务端“是否已执行”只能由业务状态核对确认，`reconcile` 由调用方提供；计时统一用
`perf_counter`，因为 Windows 上 `time.monotonic()` 分辨率约 15.6 ms，会把亚毫秒调用全记成 0。


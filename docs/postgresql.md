# PostgreSQL 与多 Worker

App 与 Optuna 使用不同的 PostgreSQL 数据库。CSV、模型文件和报告继续存放在项目资料目录，MLflow 使用自己的追踪库。本机便携 PostgreSQL 只通过 `127.0.0.1:55432` 接受连接。

## 启动与配置

```powershell
Set-Location E:\agent-hpo
powershell -ExecutionPolicy Bypass -File .\scripts\09_start_postgresql.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\01_start.ps1
```

其他机器安装 `requirements-postgres.txt` 的 Psycopg 依赖，自行建两个数据库并在本机 `.env` 设置 `HPO_APP_DATABASE_URL`、`HPO_OPTUNA_STORAGE_URL`（Optuna 使用 `postgresql+psycopg://`）、`HPO_LOCAL_WORKERS`。本地 Worker 数支持 1–8。两个 URL 都留空时使用 SQLite 单 Worker。

从 SQLite 迁移时先结束现有实验并停止向旧库提交；令目标数据库为空或包含完全相同的历史记录。使用所设 PostgreSQL URL 运行以下命令，可保留 SQLite 快照并逐表校验。生产 CSV、模型和报告仍使用原路径。

```powershell
.\.venv\Scripts\python.exe scripts\08_migrate_postgresql.py --snapshot-dir tmp\backups\sqlite-before-postgres
```

## 并发与恢复

- 本地协调进程按 Run 顺序取出队列项，准备数据分区并创建或恢复 Optuna Study。各独立 Trial Worker 在同一 Study 拉取任务，共用本机 CPU 和内存。每个进程同时执行一个 Trial，方案默认使用单线程模型计算。Dashboard 的 Worker 上限是实际可启动的并发额度，训练中的进程数会随状态变化。
- 申领时持有按 Run 隔离的 PostgreSQL 事务锁。在同一持锁区核对已消耗的全局预算、取得唯一 Trial 并登记 Worker。Trial 的训练和评价在事务外并发运行。默认基线、失败和剪枝都占用 Run 提交的配额。
- Worker 每两秒写心跳。协调进程发现进程退出或心跳过期后，将未确认结果的 Trial 标记为失败，再分配预算中剩余的 Trial。过期 Worker 的迟到结果无法提交。若协调进程退出，后端可让同一 Run 重新入队并核对已记账 Trial。
- 遇到 PostgreSQL 暂时断连时，协调进程退出并保留自己的数据库席位。后端恢复连接后核对退出的协调进程，将同一 Run 放回队列。新协调进程沿用原 Study，保留已入账结果，待核对的失败 Trial 仍占用原预算。实验使用两个独立测试数据库，并在它们的连接路径上注入故障。见[课程对照实验](course-experiments.md)。
- 当前已支持单机上的独立进程并发。跨设备运行仍需远端 Worker 通道、认证和数据/产物路径映射。

### 矩池云实例的 SSH 验证

先在矩池云客户端租用实例并等到状态为运行中。打开 Dashboard，填入本地操作令牌，在「矩池云算力 → 已租实例的 SSH 连接」读取实例，选择实例后验证 SSH。后端通过 `instance_list` 核对实例属于当前账号且处于运行中，再调用矩池云的 `terminal_open`，成功后用 `terminal_close` 关闭本次验证会话。这个入口只操作自己创建的测试会话。

当前客户端的实例查询会移除原始凭据。SSH 连接由矩池云客户端使用本地凭据完成，API 返回验证状态及实例基本信息。Dashboard 可以展示 MCP 返回且能解析的 SSH 地址和端口。客户端如要求人工确认主机密钥，请先在客户端核对指纹，再输入已确认的指纹。SSH 可用之后，云端部署与跨主机 Worker 仍是独立步骤。

开发接口为 `GET /api/matpool/ssh/instances` 和 `POST /api/matpool/ssh/check`，均需操作令牌。复现测试使用模拟实例和会话，覆盖凭据不进入 HTTP 响应、停机实例拦截、指纹确认及会话关闭。

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_06_dashboard_extensions.py -k matpool
```

可使用独立的 PostgreSQL 测试数据库设置 `HPO_TEST_APP_DATABASE_URL` 和 `HPO_TEST_OPTUNA_STORAGE_URL`，运行 `pytest -q -s tests/test_08_postgres.py`。该组功能验收验证并发、预算和恢复。固定负载实验给出实际速度和内存观测，见[课程对照实验](course-experiments.md)。

本机 PostgreSQL 17.12 验收通过 1、2、4、8 个 Worker 的 12-Trial 用例。2、4、8 个 Worker 的 Trial 时间区间实际重叠。4-Worker 用例强制结束一个进程后，Study 最终记录 11 个完成、1 个失败，预算保持 12。取消用例验证了取消后的 Trial 状态。历史数据迁移逐项核对 3 个数据集、2 个 Run、11 条 Trial 记录和 2 个 Optuna Study。

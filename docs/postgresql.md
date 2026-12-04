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

### 本地 Dashboard 与矩池云 Worker

先在矩池云客户端登录并启用本地 MCP。连接已运行的 Linux x86_64 / Python 3.11 实例后，在 Windows 项目目录准备远端 Worker。只有一台符合条件的运行中实例时，可以省略 `--instance-id`。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/11_prepare_matpool_worker.py
```

脚本通过已验证的客户端终端部署训练代码，在同区 `/mnt/agent-hpo-worker` 复用固定版本的 Linux 依赖，并设置仅允许启动 Worker 的 SSH 专用连接。连接授权可用 72 小时，到期或换实例时用同一脚本重新绑定。依赖首次安装完成后保留在网盘，本次测得 214,606,901 字节（约 215 MB）。私钥、本地 PostgreSQL 连接配置和 API Key 保存在本机。云端通过 SSH 接收已审批数据和训练指令。

生成方案前，在 Dashboard 的「训练位置」选择矩池云 Worker，再选并发数。PostgreSQL 模式下显示 1、2、4、8 个 Worker 档位，超出当前实例有效 CPU 数的档位不可选。每个进程同时训练一个单线程 Trial。远端实验始终需要手动审批，本机保留队列、Optuna Study、Trial 预算和回传结果。模型预算沿用每模型最多 100 个 Trial 和连续 10 个有效 Trial 未改善早停的默认规则。云端连接失败时保留错误和已入账结果。多轮实验的独立测试同样需要所绑定的云端实例在线。

连接实例时读取 CPU 亲和性、可见的 cgroup CPU 配额和内存配额。实例 `2155020` 的实测配置为 8 个可用 CPU 和 40 GiB 容器内存。方案会显示单个 Trial 的线程数、内存估算预算和并发预算合计。4 个 Worker 各按 2 GiB 估算时，合计为 8 GiB；8 个时为 16 GiB。这些数值用于调度和数据内存估算校验，实际内存取决于数据、预处理、模型和运行时开销。

2026-12-03 的 Iris 验收使用实例 `2155020`，主机 `qK4jAV`。人工确认后完成 8 个 Trial，最佳验证 Macro F1 为 0.9666，最终独立测试 Macro F1 为 0.8997。训练文件与报告已回传，重复审批返回同一个 Run。验收 Run 为 `run_000005_20261203T135636Z_a545b326`。

### 同一云实例的 1 与 4 Worker 对照

2026-12-03 在同一已租实例依次运行 1 和 4 个 Worker。两组都用 scikit-learn 的 Digits 数据集（1,797 行、64 个特征），固定使用 250 棵树的单线程随机森林、种子 2021 和相同的数据划分，各跑 32 个 Trial。仅本对照关闭早停，以保持两组工作量一致。

| 云端 Worker | 完成 Trial | 最高同时训练数 | 首次拟合开始至末次拟合结束 | 整轮耗时 |
|---:|---:|---:|---:|---:|
| 1 | 32 | 1 | 38.50 秒 | 114.98 秒 |
| 4 | 32 | 4 | 9.88 秒 | 86.91 秒 |

云机的拟合时间记录证实进程 587、591、595、599 有四路重叠，各完成 8 个 Trial。训练搜索窗口加速约 3.90 倍，整轮加速约 1.32 倍。两组末尾都要重训、评估和回传约 20 MB 模型文件，从重训进程就绪到整轮完成分别耗时 56.4 秒和 57.5 秒。两组的验证 Macro F1 均为 0.9638，独立测试 Macro F1 均为 0.9549。本次只各运行一轮，耗时用于说明该实例上的观测结果。 [对照实验原始记录](evidence/cloud-workers-20261203.json)

在相同数据、参数和 32 个 Trial 的追加验收中，8 个 Worker 各完成 4 个 Trial，同时拟合峰值为 8。搜索窗口缩至 5.87 秒，整轮耗时为 101.02 秒。8 个进程全部就绪耗时约 31.6 秒，4 个进程约 11.6 秒。这个短任务里，启动所增加的时间超过了搜索窗口节省的时间。 [8 Worker 原始记录](evidence/cloud-workers-8-20261203.json)

### 多个云实例的调度设计

当前支持同一实例上的多个 Worker。跨主机版本由本机登记每台已租实例的标识、可用 CPU、内存、连接凭据和 Worker 上限。审批方案记录允许使用哪些实例、各自的并发数以及全局 Trial 预算。比如，两台 8 vCPU 实例每台安排 4 个单线程 Worker，总并发就是 8。实际可用槽位还受每 Trial 内存、预留资源和剩余 Trial 数约束。

多个实例上的训练进程共用本地协调器。协调器继续通过 PostgreSQL 为同一个 Optuna Study 原子领取不同的 Trial，并限制全局预算。每个节点首次执行该 Run 时同步一次数据，后续 Worker 复用同一份经指纹校验的数据。节点失联时收回其任务租约，记录已占用的 Trial，并由其他节点继续领取未分配的预算。过期租约返回的结果不得覆盖已确认结果。结果和模型产物仍由本机归档。

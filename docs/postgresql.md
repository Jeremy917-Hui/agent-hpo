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

- 本地协调进程按 Run 顺序取出队列项，准备数据分区并创建或恢复 Optuna Study。各独立 Trial Worker 在同一 Study 拉取任务，每个 Worker 内部的模型计算线程为 1。
- 申领时持有按 Run 隔离的 PostgreSQL 事务锁。在同一持锁区核对已消耗的全局预算、取得唯一 Trial 并登记 Worker。Trial 的训练和评价在事务外并发运行。默认基线、失败和剪枝都占用 Run 提交的配额。
- Worker 每两秒写心跳。协调进程发现进程退出或心跳过期后，将未确认结果的 Trial 标记为失败，再分配预算中剩余的 Trial。过期 Worker 的迟到结果无法提交。若协调进程退出，后端可让同一 Run 重新入队并核对已记账 Trial。
- 当前已支持单机上的独立进程并发。跨设备运行仍需远端 Worker 通道、认证和数据/产物路径映射。

可使用独立的 PostgreSQL 测试数据库设置 `HPO_TEST_APP_DATABASE_URL` 和 `HPO_TEST_OPTUNA_STORAGE_URL`，运行 `pytest -q -s tests/test_08_postgres.py`。功能验收验证预算、同时执行和 Worker 恢复，正式加速比需要另行固定数据规模和参数测量。

本机 PostgreSQL 17.12 验收通过 1、2、4、8 个 Worker 的 12-Trial 用例。2、4、8 个 Worker 的 Trial 时间区间实际重叠。4-Worker 用例强制结束一个进程后，Study 最终记录 11 个完成、1 个失败，预算保持 12。取消用例验证了取消后的 Trial 状态。历史数据迁移逐项核对 3 个数据集、2 个 Run、11 条 Trial 记录和 2 个 Optuna Study。

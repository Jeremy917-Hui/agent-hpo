# 本机功能验收

验收日期 2026-12-03。数据使用公开 Iris，本机 Windows，固定随机种子 2021，训练、验证、测试划分为 90、30、30 行。此页记录功能验收，正式性能测量见 [#7](https://github.com/Jeremy917-Hui/agent-hpo/issues/7)。

## 商用模型、MCP 和多轮反馈

商用模型使用阿里云百炼 `deepseek-v4.1-flash-1017`，HPO MCP 使用本机 stdio。FastAPI、审批、SQLite、Optuna 和 Worker 均走实际代码。每轮使用相同的 Macro F1 和验证划分，第一轮 4 个 Trial 均标记为默认基线。

| 轮次 | Run ID | 模型 | 完成 Trial | MCP 调用 | 最优验证 Macro F1 |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | `run_000001_20261203T093342Z_bfc1c78a` | LogisticRegression、RandomForestClassifier、SVC、HistGradientBoostingClassifier | 4 | 7 | 0.966583 |
| 2 | `run_000002_20261203T093405Z_8a8256a9` | RandomForestClassifier | 5 | 6 | 0.966583 |
| 3 | `run_000003_20261203T093421Z_8a8c8107` | SVC | 3 | 8 | 0.966583 |

第一轮依次观察数据、发现分类模型、获取四个模型规格并校验计划。第二轮要求只保留此前领先模型。第三轮要求参考前两轮，选择此前未精调的模型。各轮独立测试字段均为空。结束后按验证分数锁定第一轮的随机森林，平分时优先保留先出现的配置，独立测试 Macro F1 为 **0.899749**。重复请求返回同一份评估结果。单次 Iris 验收用于验证流程，对多轮调参的效果需另外做对照实验。

```mermaid
sequenceDiagram
    participant U as Dashboard / API 客户端
    participant A as FastAPI / ReAct
    participant M as HPO MCP
    participant O as Orchestrator
    participant W as Optuna / Worker
    U->>A: 数据集与自然语言需求
    A->>M: tools/list
    M-->>A: 工具名称与参数 Schema
    A->>M: 检查数据、查询模型与校验方案
    M-->>A: 结构化结果
    A-->>U: 待审批方案
    U->>O: 版本、指纹、操作令牌与幂等键
    O-->>U: 202 与 Run ID
    W->>O: 领取已审批 Run
    W-->>O: Trial 状态和验证结果
    U->>A: 带当前 Run ID 请求下一轮
    A->>O: 读取此前验证证据摘要
```

复现时在 Dashboard 上传或导入 Iris，选择自然语言模式，首轮要求「比较四个分类模型的默认参数，总预算 4 个 Trial，使用 Macro F1」。完成后用下一轮入口将预算集中到验证领先候选。第三轮可要求对另一个候选做比较。达到预期后结束迭代并查看最终测试结果。复现新系列时 Run ID 和商用模型回复可能变化。

## 审批响应超时

`scripts/07_milestone_acceptance.py` 使用固定演示回复和真实 MCP、HTTP 服务与单 Worker。审批在服务端已写入后，HTTP 代理延迟响应直到客户端超时。相同请求键重试取回 `run_000001_20261203T093153Z_cd42190e`。数据库只有 **1 个 Run**，Worker 完成 **8 个 Trial**。

```powershell
.\.venv\Scripts\python.exe -B scripts/07_milestone_acceptance.py
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_09_iterations.py
```

PostgreSQL 并发、Worker 退出和取消的隔离复现入口见 [PostgreSQL 与多 Worker](postgresql.md)。

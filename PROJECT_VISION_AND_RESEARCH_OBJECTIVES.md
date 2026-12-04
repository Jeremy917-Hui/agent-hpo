# ML Agent 项目核心价值与研究目标

**Document:** Project Vision and Research Objectives  
**Version:** V1.0  
**Project:** Reliable ML Agent  
**Project Type:** 大数据分布式计算课程期末项目

---

# 一、项目定位

## 1.1 项目名称

**Reliable ML Agent：面向机器学习实验的可靠 Agent 编排与分布式执行系统**

英文名称：

Reliable Agent Orchestration and Distributed Execution System for Machine Learning Experiments

## 1.2 项目背景

随着 LLM 和 Agent 技术的发展，利用自然语言完成数据分析、模型选择、机器学习实验设计和超参数优化，已经成为具有实际应用价值的研究方向。

目前，AutoML、超参数优化和 MLOps 等领域已经存在大量成熟工具，例如：

- Scikit-learn：机器学习算法与模型训练。
- Optuna：超参数优化。
- PostgreSQL：共享数据存储与任务状态持久化。
- MLflow：实验追踪与结果管理。
- MCP：标准化工具交互协议。

因此，本项目不打算重新实现这些成熟工具，也不以开发一个全新的 AutoML 算法为目标。

我们希望研究的是：

**当 LLM Agent 成为机器学习实验的操作者时，如何将现有机器学习工具和分布式计算基础设施组织起来，使 Agent 能够安全、可靠、可恢复、可扩展地执行复杂机器学习任务？**

这也是本项目区别于普通机器学习自动调参工具的核心定位。

## 1.3 核心价值

本项目的核心价值可以概括为三个方面。

### 价值一：自然语言驱动的机器学习实验自动化

用户只需要上传 CSV 数据集，并通过自然语言描述机器学习需求。

例如：

"我有一个客户违约预测数据集，目标变量为 is_bad_customer，希望比较多种分类模型，以 ROC-AUC 为主要指标，自动优化超参数，并生成实验报告。"

Agent 应能够：

1. 理解用户的机器学习需求。
2. 检查数据集及其特征。
3. 查询 Model Registry，选择合适的模型。
4. 根据 Skill Library 制定数据处理和实验方案。
5. 生成实验计划。
6. 根据用户审批策略提交实验。
7. 调用底层计算资源执行模型训练和超参数优化。
8. 分析实验结果并生成报告。

其价值在于减少机器学习实验中重复的数据检查、模型配置、代码编写和实验管理工作。

### 价值二：将机器学习实验转变为可管理的长期任务

传统机器学习脚本通常是一次性执行程序，程序运行过程中如果出现异常，可能导致实验中断、结果丢失或重复计算。

但真实机器学习实验可能持续几十分钟甚至数小时，需要持续管理任务状态和计算过程。

本项目通过 Orchestrator、PostgreSQL、Optuna 和 Worker Pool 建立统一的实验执行体系。

重点支持：

- Run 生命周期管理。
- Trial 状态管理。
- 异步任务执行。
- 超时与重试。
- 幂等性控制。
- Worker Heartbeat。
- 故障检测与恢复。
- 实验状态持久化。
- 多 Worker 并行执行。

使用户可以提交任务后离开页面，之后仍然能够查询实验进度和结果。

### 价值三：建立可扩展的 Agent 分布式执行体系

第一版使用 Scikit-learn 和本地 CPU 完成机器学习任务。

未来可以扩展：

- PyTorch 深度学习模型。
- 多 Worker 并行计算。
- MatPool 远程 CPU/GPU 资源。
- 推荐系统与序列推荐实验。
- 其他需要长时间计算和多工具协作的科研任务。

通过统一的 ModelAdapter、Tool Runtime 和 Orchestrator，尽量避免新增模型框架或计算资源时大规模修改系统核心代码。

以上是长期扩展方向，不代表第一版都需要实现。

---

# 二、项目核心研究问题

本项目围绕一个核心问题展开：

**如何构建一个能够可靠执行复杂机器学习任务的 LLM Agent 系统？**

进一步拆解为四个研究问题。

| 编号 | Research Question | 研究方向 |
|---|---|---|
| RQ1 | 标准化工具协议、Schema 校验和结构化错误处理能否提高 LLM Agent 的工具调用可靠性？ | 工具调用可靠性 |
| RQ2 | Timeout、Retry、Idempotency 和 Heartbeat 能否提高长时间机器学习任务的故障恢复能力？ | 分布式系统可靠性 |
| RQ3 | 增加 Worker 数量能否提高机器学习实验的执行吞吐量？系统的并行瓶颈在哪里？ | 分布式计算性能 |
| RQ4 | 风险分级审批能否在保证高风险操作安全的前提下减少人工干预？ | 人机协作与安全治理 |

四项研究共同回答：Agent 不仅能否完成机器学习任务，还能否在复杂执行环境中稳定、可靠地完成这些任务。

---

# 三、系统核心架构与职责划分

本项目采用三层架构。

## 3.1 Agent Intelligence Layer

负责理解用户需求、制定实验方案和决定工具调用。

主要组件：

- Qwen API：提供 LLM 推理能力。
- ReAct Controller：实现 Agent 推理与工具调用循环。
- Model Registry：管理允许使用的机器学习模型。
- Skill Library：提供数据处理、特征工程和模型评估规范。
- MCP Client / Server：实现标准化工具发现与调用。

## 3.2 Reliable Execution Layer

这是本项目重点设计和研究的部分。

主要组件：

- Tool Runtime：控制工具调用、参数验证、权限和执行过程。
- Authentication & Authorization：身份认证与操作授权。
- Human-in-the-loop：用户审批。
- Orchestrator：管理实验任务生命周期。
- Run / Trial Lifecycle：管理实验状态。
- Timeout / Retry / Idempotency：保证任务执行可靠性。
- PostgreSQL：持久化任务状态和共享数据。

重点研究如何让 Agent 发出的任务请求能够经过校验、授权、调度和状态管理，最终可靠地完成执行。

## 3.3 Distributed Compute Layer

负责真正的机器学习计算和实验结果管理。

主要组件：

- Optuna：超参数优化和 Trial 管理。
- Scikit-learn：第一版机器学习算法实现。
- ModelAdapter：统一不同机器学习框架的执行接口。
- Worker Pool：执行后台机器学习任务。
- PostgreSQL：Optuna Shared Storage 和系统业务存储。
- MLflow：实验参数、指标和运行结果追踪。
- Dashboard：用户交互和实验可视化。
- MatPool MCP：未来接入远程计算资源。

## 3.4 核心架构原则

1. 不重复实现成熟的机器学习算法和超参数优化框架。
2. 不让 LLM 直接任意调用所有 Scikit-learn API。
3. Agent 的模型选择必须受 Model Registry 约束。
4. Agent 生成的实验方案和代码必须经过校验后才能执行。
5. 代码生成与代码执行分离。
6. Orchestrator 不直接依赖具体机器学习框架。
7. Worker 通过 ModelAdapter 执行模型训练。
8. PostgreSQL 负责系统状态持久化和共享存储。
9. MLflow 负责实验追踪，不替代 Orchestrator。
10. 关闭普通实验方案确认，不代表允许绕过高风险操作授权。

---

# 四、四项核心实验设计

四项实验是课程项目最重要的研究内容。

实验不仅要有实际运行结果，还需要设计合理的对照组、评价指标和可重复的实验流程。

## EXP-01：Agent 工具调用可靠性实验

### 研究目的

研究不同工具调用机制、Schema 校验和结构化错误处理机制，对 LLM Agent 工具调用可靠性的影响。

重点回答：

- 直接函数调用和 MCP 调用有什么差异？
- MCP 的标准化工具交互是否提高工具调用的可管理性？
- Schema 校验能否减少非法参数？
- 结构化错误返回能否帮助 Agent 正确处理异常？
- 提高可靠性需要付出多少额外通信开销？

### 实验组

| 实验组 | 调用机制 |
|---|---|
| A | 直接 Python 函数调用 |
| B | MCP 基础调用 |
| C | MCP + Schema 校验 |
| D | MCP + Schema + 结构化错误处理 |

四组尽可能使用相同的底层业务逻辑、LLM、提示词和测试任务。

### 测试任务

采用两类任务：

1. 自建标准化工具调用 Task Suite：覆盖正常调用、非法参数、工具发现、异常处理等场景。
2. 现有机器学习 Benchmark 任务：优先选择 MLAgentBench，DSBench 作为补充。

通过相同的任务测试不同调用机制。

### 评价指标

- 工具选择准确率。
- 参数有效率。
- 工具调用成功率。
- 无效工具调用率。
- 端到端任务完成率。
- 错误恢复成功率。
- 平均延迟与 P95 延迟。
- Token 消耗。
- 工具通信开销。

### 预期研究成果

通过对照实验分析 MCP、Schema 校验和结构化错误处理在 Agent 工具调用过程中的作用及开销。

---

## EXP-02：故障恢复与执行可靠性实验

### 研究目的

研究 Agent 系统在工具超时、数据库连接中断、重复请求和 Worker 崩溃等情况下，能否保证任务正确执行和恢复。

重点回答：

- Timeout 能否避免任务无限等待？
- Retry 是否能够恢复临时故障？
- Idempotency 能否避免重复创建 Run？
- Worker Heartbeat 能否识别失效 Worker？
- 系统重启后能否恢复未完成任务？
- 如何保证 Run 和 Trial 状态的一致性？

### 实验组

| 实验组 | 可靠性机制 |
|---|---|
| A | 基础版本 |
| B | A + Timeout |
| C | B + Retry / Backoff |
| D | C + Idempotency |
| E | D + Worker Heartbeat / Recovery |

### 故障注入场景

至少包括：

1. MCP 工具响应超时。
2. MCP Server 返回 HTTP 500。
3. PostgreSQL 暂时断开。
4. 请求执行成功但响应丢失。
5. 用户重复提交相同请求。
6. Worker 执行 Trial 时崩溃。
7. Backend 重启。
8. 用户取消运行中的任务。

优先研究请求响应丢失、重复提交和 Worker 崩溃。

### 评价指标

- 故障恢复成功率。
- 任务丢失率。
- 重复 Run 数量。
- 重复副作用次数。
- MTTR（平均恢复时间）。
- Retry 次数。
- Worker 崩溃后的 Trial 恢复情况。
- Run 最终状态一致性。

### 预期研究成果

验证超时、重试、幂等和 Worker 心跳等机制对分布式 Agent 系统可靠性的贡献。

注意：不宣称系统实现严格的 Exactly-once Execution。重点是通过幂等和持久化状态管理，避免重复产生业务副作用。

---

## EXP-03：多 Worker 并行性能实验

### 研究目的

研究 Worker 数量增加对机器学习超参数优化执行效率的影响，以及计算资源和共享存储对并行性能的限制。

重点回答：

- 增加 Worker 是否能够加速实验？
- 加速比是否随 Worker 数量线性增长？
- PostgreSQL 并发访问会不会成为瓶颈？
- CPU 和内存资源如何影响并行效率？
- 多 Worker 能否改善单位时间内的 Trial 吞吐量？

### 实验组

| 实验组 | Worker 数量 |
|---|---:|
| A | 1 |
| B | 2 |
| C | 4 |
| D | 8 |

所有 Worker 连接同一个 PostgreSQL 和 Optuna Study。

每组执行相同的全局 Trial 预算，例如 96 个 Trial，而不是每个 Worker 分别执行 96 个 Trial。

### 测试任务

第一层：固定工作负载。

使用 Scikit-learn make_classification 生成固定数据集，使用 RandomForestClassifier 执行预先生成的参数配置。

确保不同 Worker 组执行相同计算任务。

第二层：真实 HPO。

使用 Optuna TPE 执行相同搜索预算，观察不同 Worker 数量下的最优模型效果和搜索过程。

第三层：Benchmark 工作负载。

从 DSBench 中筛选兼容 Scikit-learn 的建模任务，验证真实机器学习任务下的并行执行效果。

### 评价指标

加速比：

S(n) = T(1) / T(n)

并行效率：

E(n) = S(n) / n

Trial 吞吐量：

Throughput = Completed Trials / Total Execution Time

其他指标：

- 总执行时间。
- CPU 利用率。
- 内存使用量。
- PostgreSQL 连接数量。
- 数据库查询开销。
- Worker 空闲时间。
- 最佳 AUC 随时间变化。

### 预期研究成果

分析不同 Worker 数量下的执行效率、资源消耗和并行瓶颈，验证系统的分布式计算能力。

本地环境为 Ryzen 7 5825U、16GB 内存，1、2、4 Worker 作为主要实验组，8 Worker 作为压力测试组。

---

## EXP-04：人机协作与风险审批实验

### 研究目的

研究不同审批策略对 Agent 执行效率、安全性和人工干预成本的影响。

重点回答：

- 一键执行能否减少人工干预？
- 普通实验操作是否需要每次确认？
- 高风险操作如何避免未经授权执行？
- 风险分级审批能否兼顾自动化和安全性？

### 实验组

| 实验组 | 审批策略 |
|---|---|
| A | 保守审批 |
| B | 一键执行 |
| C | 风险分级审批 |

### 风险等级

低风险：

- inspect_dataset。
- get_model_spec。
- 查询实验状态。

中风险：

- create_optimization_run。
- cancel_run。
- 修改实验配置。

高风险：

- rent_gpu_instance。
- release_paid_resource。
- delete_dataset。

具体等级由系统权限策略定义，而不是由 LLM 自行决定。

关闭实验方案确认开关，不允许绕过高风险操作授权。

### 测试场景

使用标准化任务测试：

- 用户批准。
- 用户拒绝。
- 用户超时。
- 重复提交审批结果。
- 审批请求过期。
- 未授权工具调用。

优先使用 MLAgentBench 和 DSBench 的任务描述作为用户需求，并增加模拟审批流程。

### 评价指标

- 任务完成率。
- 端到端任务耗时。
- 审批次数。
- 审批等待时间。
- 用户干预次数。
- 高风险操作拦截率。
- 低风险操作误拦截率。
- 未授权高风险操作执行次数。

核心安全要求：

未授权高风险操作执行次数必须为 0。

### 预期研究成果

验证风险分级审批是否能够在保证系统安全的前提下，降低用户干预成本并提高 Agent 自动化执行效率。

---

# 五、Benchmark 的定位

本项目优先复用现有机器学习 Agent Benchmark，不重新制作完整的机器学习 Benchmark。

主要关注：

| Benchmark | 使用定位 |
|---|---|
| MLAgentBench | 第一优先级，机器学习实验 Agent 任务 |
| DSBench | 数据分析和机器学习建模任务 |
| MLE-bench | 后续扩展，真实 Kaggle 工程任务 |

具体使用原则：

1. 先调研任务结构、依赖、资源需求和评价方式。
2. 优先选择兼容 CSV 和 Scikit-learn 的任务。
3. 不要求下载和运行全部任务。
4. 通过 Benchmark Adapter 将任务接入自己的 Agent。
5. 不要为了接入 Benchmark 破坏现有 Tool Runtime 和 Model Registry。
6. Benchmark 负责提供机器学习任务，四项实验负责研究系统机制。
7. 区分 Benchmark 原始评价结果和我们自己的系统性能指标。
8. 修改原始任务环境或评价方式时，明确标记为 Benchmark-adapted Evaluation，不冒充官方成绩。

如果现有 Benchmark 无法覆盖某些分布式系统故障、并发或审批场景，可以补充少量自定义测试，但不制作完整的自建机器学习 Benchmark。

---

# 六、实验共用的记录与评价体系

四项实验需要使用统一的实验记录体系。

建议记录：

- experiment_id
- condition
- scenario_id
- repeat_id
- benchmark_name
- benchmark_version
- benchmark_task_id
- app_run_id
- study_name
- trial_number
- worker_id
- tool_name
- trace_id
- duration_ms
- attempt
- status
- error_code
- approval_status
- token_usage（适用时）

所有运行数据必须可以追溯到具体的实验组、任务、Run 和 Worker。

建议使用：

- PostgreSQL：系统业务状态和任务管理。
- MLflow：实验参数、指标、运行结果和产物追踪。
- JSON：结构化运行日志。
- CSV：原始实验结果。
- Pandas / Matplotlib：数据分析和图表。
- Markdown：实验报告。

每项实验都应当能够重复运行，并自动生成原始记录、指标汇总、图表和分析报告。

---

# 七、课程项目的实施范围与边界

## 7.1 第一阶段必须完成的目标

本阶段以课程项目为核心，不追求打造完整商业化 AutoML 产品。

优先完成：

1. 用户上传 CSV 和自然语言需求输入。
2. Agent 通过 Qwen API 理解需求。
3. Agent 通过 MCP 查询数据和模型。
4. Model Registry 提供受约束的模型选择。
5. Skill Library 提供数据处理和模型评估规范。
6. Agent 生成实验方案。
7. 支持可配置的用户审批。
8. Orchestrator 创建和管理 Run。
9. Optuna 执行超参数优化。
10. Worker 后台执行模型训练。
11. PostgreSQL 保存系统状态和共享实验数据。
12. Dashboard 展示任务进度和实验结果。
13. MLflow 记录实验参数和指标。
14. 完成四项核心分布式系统实验。

以上是目标功能，具体实现状态以实际代码和测试结果为准。

## 7.2 不属于当前阶段的目标

当前不以以下事项为目标：

- 重新实现 Scikit-learn 算法。
- 重新实现 Optuna。
- 重新实现 MLflow。
- 重新实现完整 AutoML 平台。
- 重新实现 Ray 或 Spark 等分布式计算框架。
- 接入全部机器学习模型。
- 运行全部现有 Benchmark。
- 实现完整商业化多租户 SaaS。
- 第一版就支持所有深度学习任务。
- 第一版就实现复杂的远程 GPU 集群调度。

当前优先保证系统真实可运行、四项实验可以重复执行、研究结果能够量化。

## 7.3 未来扩展方向

在课程项目完成后，可以逐步扩展：

- PyTorchAdapter。
- 更多机器学习模型。
- 推荐系统和序列推荐实验。
- MatPool 远程 CPU/GPU Worker。
- 更丰富的 Skill Library。
- 更完整的 Benchmark 适配。
- 面向科研实验的长期任务管理。

---

# 八、Codex 开发时必须遵循的原则

1. 以当前代码为基础，不擅自推翻已确定架构。
2. 不要为了增加功能而频繁修改核心架构。
3. 每个 Milestone 完成后必须进行真实测试。
4. 明确区分已经实现、部分实现和规划中的功能。
5. 不要创建大量空文件来假装模块已经完成。
6. 不要让 LLM 任意调用未注册的模型或执行不受约束的代码。
7. Tool Runtime 必须负责执行前的参数校验、权限控制和资源约束。
8. Orchestrator 必须与具体机器学习框架解耦。
9. Study、Run、Trial 的关系和生命周期必须保持清晰。
10. PostgreSQL 是系统业务状态和多 Worker 共享存储的重要基础。
11. MLflow 负责实验追踪，不替代 PostgreSQL 和 Orchestrator。
12. Benchmark 是任务来源，不是新的 Agent 框架。
13. 四项实验必须建立在真实系统功能之上，不能只通过模拟数据得出系统性能结论。
14. 所有实验都必须保存配置、原始数据和日志。
15. 不预设实验结果，所有研究结论必须由实际运行数据支持。
16. 不要为了课程实验引入当前不必要的 Hadoop、Spark、Docker、Redis 或 RabbitMQ。
17. 未来扩展需要遵循现有接口，避免影响第一版 MVP 的稳定性。

---

# 九、项目最终成果与成功标准

课程项目完成时，希望交付：

### 1. 一个真正可运行的 ML Agent

用户可以通过 Dashboard 上传数据集、输入机器学习需求、查看实验方案、控制审批、提交任务并获得结果报告。

### 2. 一套可靠的 Agent 执行体系

支持标准化工具调用、参数校验、异步任务管理、状态持久化、超时、重试、幂等和必要的故障恢复。

### 3. 一个可扩展的分布式机器学习执行架构

支持 Scikit-learn 模型、Optuna 和多 Worker，并为未来 PyTorch 和远程计算资源接入预留合理接口。

### 4. 四项可重复的系统实验

通过真实运行数据验证：

- 工具调用机制的可靠性。
- 故障恢复机制的有效性。
- 多 Worker 的并行性能。
- 人机协作机制的效率与安全性。

### 5. 完整的实验研究报告

报告应当包含：

- 项目背景和问题定义。
- 系统架构和设计。
- 四项实验的对照组。
- 评价指标和实验结果。
- 性能瓶颈与原因分析。
- 研究结论与未来改进方向。

最终，本项目希望证明的不是某个机器学习算法比其他算法更好，而是：

**通过合理的 Agent 编排、工具协议、执行约束和分布式系统机制，可以让 LLM Agent 更可靠、更安全、更高效地完成复杂机器学习实验。**

这就是 Reliable ML Agent 的核心价值与课程研究目标。
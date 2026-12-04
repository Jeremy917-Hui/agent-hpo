# ML Agent 分布式系统课程实验设计 V1.0（Benchmark 整合版）

## 一、实验总体目标

我们的课程项目是一个面向机器学习实验的 LLM Agent 分布式编排与可靠执行系统。

项目不仅需要实现一个能够理解用户需求、自动制定机器学习实验方案、调用工具、执行超参数优化并生成实验报告的 Agent，还需要研究其背后的分布式系统问题。

本项目的核心研究问题：

如何通过标准化工具协议、可靠的 Tool Runtime 和分布式任务编排，使 LLM Agent 能够安全、可靠、高效地完成长时间运行的机器学习任务？

最终围绕四个方向开展核心实验：

1. 工具调用可靠性实验。
2. 故障恢复与执行可靠性实验。
3. 多 Worker 并行性能实验。
4. 人机协作与风险审批实验。

需要注意：机器学习 Agent 是我们的实验平台，四项实验主要研究的是 Agent 的工具调用机制、系统可靠性、分布式执行性能和人机协作机制，而不是单纯比较机器学习模型的预测准确率。

此外，本项目优先复用现有机器学习 Agent Benchmark，为四项实验提供标准化、可重复的机器学习任务，避免为了课程项目重新制作一套完整的机器学习 Benchmark。

---

# 二、现有机器学习 Benchmark 的调研与接入

## 2.1 核心设计原则

我们之前讨论过多个面向机器学习 Agent 的 Benchmark。

本项目决定优先复用现有 Benchmark，而不是从零制作完整的 Mini-MLBench。

需要明确两个不同的评价目标：

**第一类：机器学习任务能力评价。**

研究 Agent 能否理解机器学习需求、检查数据集、选择模型、制定实验方案、执行训练并获得合理的实验结果。

主要借助现有 Benchmark 的任务和评价机制。

**第二类：Agent 分布式系统能力评价。**

研究 Agent 在执行这些机器学习任务时，工具调用是否可靠、故障能否恢复、多 Worker 是否能够提高执行效率，以及审批机制是否安全有效。

主要通过我们自行设计的四项对照实验进行评价。

两类评价相互补充，不能混为一谈。

## 2.2 优先调研的三个 Benchmark

### 1. MLAgentBench

GitHub：https://github.com/snap-stanford/MLAgentBench

论文：https://proceedings.mlr.press/v235/huang24y.html

第一优先级。

这是与我们项目定位最接近的机器学习实验 Agent Benchmark。

主要用于评价 Agent 能否：

- 理解机器学习实验目标。
- 阅读和分析现有数据及代码。
- 制定实验方案。
- 执行模型训练。
- 分析实验结果。
- 根据实验结果进一步改进方案。

优先从其官方任务集合中选择适合我们当前系统的任务。

重点用于实验一，也可以为实验二和实验四提供标准化机器学习任务。

### 2. DSBench

GitHub：https://github.com/EnvCommons/DSBench

论文：https://arxiv.org/abs/2409.07703

第一阶段的重要补充。

DSBench 包含数据分析和机器学习建模任务。此前讨论的版本包含 466 个数据分析任务和 74 个建模任务，具体任务数量、任务结构及数据版本需要在实际接入时以官方仓库为准。

我们重点关注其机器学习建模任务。

优先筛选：

- CSV 表格数据。
- 分类任务。
- 回归任务。
- 适合 Scikit-learn 的模型。
- 能够在当前本地环境运行的任务。

主要用于实验三，也可以用于实验一和实验四。

### 3. MLE-bench

GitHub：https://github.com/openai/mle-bench

第二阶段扩展。

MLE-bench 包含 75 个 Kaggle 机器学习工程任务，适合评价 Agent 解决真实机器学习工程问题的能力。

但完整运行成本较高，涉及较大的数据集、依赖环境和计算资源。

考虑到目前本地环境为 Ryzen 7 5825U、16GB 内存、没有 CUDA，不建议第一阶段完整运行 MLE-bench。

后续可以选择少量轻量级表格类任务，作为 Agent 综合能力的扩展验证。

## 2.3 Benchmark 选择与接入原则

不要求一次性下载或运行全部 Benchmark 任务。

请先完成以下调研：

1. 阅读三个 Benchmark 的官方论文和 GitHub README。
2. 检查任务目录、任务描述、数据集和评价器。
3. 确认任务是否需要 GPU、特殊依赖或大量内存。
4. 检查任务是否与当前 Scikit-learn Model Registry 兼容。
5. 检查任务是否能够通过现有 Agent、MCP 和 Tool Runtime 完成。
6. 选择少量代表性任务开展 Pilot Test。

优先选择当前已经支持的任务类型：

- Classification。
- Regression。

后续随着 Model Registry 完成聚类和降维模型，再逐步扩展其他任务。

暂不要求支持需要大量 GPU 资源、复杂图像处理、特殊深度学习框架或复杂外部环境的所有 Benchmark 任务。

如果某个 Benchmark 任务需要 Agent 直接编写和执行大量任意 Python 代码，而我们的 Tool Runtime 暂时不支持，则先标记为暂不兼容，不要为了接入 Benchmark 而破坏现有架构。

## 2.4 建立 Benchmark Adapter（任务适配层）

建议在项目中设计一个轻量级 Benchmark Adapter，用于把外部 Benchmark 任务接入我们自己的 Agent。

它的主要职责是：

- 读取 Benchmark 任务元信息。
- 获取任务描述和数据集。
- 管理任务工作目录。
- 记录原始任务 ID。
- 将任务需求转换为我们 Agent 能够理解的输入。
- 调用现有 Agent 工作流。
- 收集任务执行结果。
- 调用原始 Benchmark 评价器（在兼容时）。
- 将系统运行指标与 Benchmark 任务指标关联。

建议统一任务元信息：

- benchmark_name
- benchmark_version
- task_id
- task_type
- dataset_path
- task_description
- evaluation_protocol
- resource_requirements
- random_seed
- timeout
- task_status

不同 Benchmark 的原始任务格式不一定一致，不要强行修改它们的原始数据结构。

可以通过不同的 Adapter 实现兼容，例如：

- MLAgentBenchAdapter。
- DSBenchAdapter。
- MLEBenchAdapter。

不需要一次性实现所有 Adapter。第一阶段先完成 MLAgentBench 和 DSBench 的任务调研及最小可用适配。

## 2.5 必须区分 Benchmark 官方评价和我们的系统评价

这是非常重要的要求。

例如，一个 DSBench 建模任务完成后：

Benchmark 原始评价：

- 模型预测指标。
- 原始任务评分。
- 是否达到任务目标。

我们自己的系统评价：

- Agent 工具调用次数。
- MCP 调用延迟。
- Run 创建时间。
- Trial 执行时间。
- Worker 故障恢复情况。
- CPU 和内存使用量。
- 用户审批次数。

两类指标分别记录，不要混为一个分数。

如果修改了原始任务环境、Agent 工具接口或评价协议，应当明确标记为：

Benchmark-adapted Evaluation（基于 Benchmark 的适配实验）。

不能把修改后的实验结果直接宣称为官方 Benchmark 成绩。

## 2.6 Benchmark 在四项实验中的使用方式

| 实验 | 推荐 Benchmark | 主要使用方式 |
|---|---|---|
| 实验一：工具调用可靠性 | MLAgentBench、DSBench | 使用标准化机器学习任务，测试不同工具调用机制 |
| 实验二：故障恢复 | MLAgentBench、DSBench | 在任务执行过程中注入系统故障 |
| 实验三：多 Worker 性能 | DSBench、MLE-bench 子集 | 提供真实机器学习计算负载 |
| 实验四：人机协作 | MLAgentBench、DSBench | 将任务描述作为用户需求，测试不同审批策略 |

注意：Benchmark 负责提供任务，分布式故障注入、并发控制、审批流程和系统级评价仍然需要我们自行实现。

---

# 三、实验一：Agent 工具调用可靠性实验

## 3.1 研究目的

研究不同工具调用机制、MCP 协议、Tool Schema 校验和结构化错误处理机制，能否提高 LLM Agent 完成机器学习任务时的工具调用可靠性。

重点研究：

- ReAct reasoning/action 循环。
- 直接函数调用与 MCP 工具调用的区别。
- MCP 工具发现与调用。
- Tool Schema 和参数校验。
- Structured Result 和 Structured Error。
- 工具调用失败后的错误识别与恢复。

## 3.2 实验组设计

设计四组对照实验：

A 组：直接函数调用。

Agent 直接调用注册的 Python 函数，不使用 MCP 协议。

B 组：MCP 基础调用。

通过 MCP Server 暴露工具，使用标准化工具发现和调用机制。

C 组：MCP + Schema 校验。

在 B 组基础上，增加严格的参数类型、取值范围和业务规则校验。

D 组：MCP + Schema + 结构化错误处理。

在 C 组基础上，增加结构化错误返回、错误分类和 Agent 错误处理机制。

四组使用相同的底层业务逻辑、LLM 模型、提示词和测试任务，尽可能控制其他变量。

## 3.3 测试任务设计

本实验采用两类测试任务。

### 第一类：标准化工具调用 Task Suite

建议第一版包含 24 个任务：

- 正常工具调用。
- 参数约束与非法参数。
- 工具选择与工具发现。
- 工具异常与错误恢复。

例如：

用户要求检查数据集、选择随机森林、使用 AUC 作为评价指标并执行 20 次 Trial。

Agent 应正确完成：

inspect_dataset

→ get_model_spec

→ 生成实验方案

→ 用户审批

→ create_optimization_run

→ get_experiment_status

为每个任务预先定义预期工具、参数和执行结果。

建议每个任务在四组中各重复 3 次，即初步 288 次任务执行。先进行 Pilot Test，再根据 API 成本调整正式测试规模。

### 第二类：现有 Benchmark 任务

优先从 MLAgentBench 中选择适合当前 Agent 的任务，DSBench 作为补充。

让我们自己的 Agent 通过四种工具调用机制完成相同的任务，观察不同调用机制对真实机器学习任务完成情况的影响。

需要记录 Benchmark 任务完成率、原始评价分数、工具调用记录和执行延迟。

注意：原始 Benchmark 任务可能包含超出当前 MVP 能力的工作流，必须先完成兼容性筛选。

## 3.4 实施工具

- Qwen API：LLM 推理。
- 自定义 ReAct Controller：Agent 决策循环。
- MCP SDK：工具协议。
- FastAPI：服务接口。
- Pydantic：Schema 和参数校验。
- PostgreSQL：调用记录。
- pytest：自动化测试。
- Locust：可选的 HTTP 并发测试。
- MLAgentBench：标准化机器学习任务。
- DSBench：补充建模任务。

另外，单独进行不经过 LLM 的工具调用微基准测试：

比较直接 Python 函数调用、本地 MCP STDIO 调用和 MCP Streamable HTTP 调用的延迟及吞吐量。

## 3.5 评价指标

- 工具选择准确率。
- 参数有效率。
- 工具调用成功率。
- 无效工具调用率。
- 端到端任务完成率。
- 错误恢复成功率。
- 平均延迟及 P95 延迟。
- 平均 Token 消耗。
- 不同协议的通信开销。
- Benchmark 原始任务完成情况及评分。

## 3.6 最终产出

- 不同调用机制的任务完成率对比图。
- 不同调用机制的延迟分布图。
- 工具调用错误类型分布图。
- 不同协议的调用开销对比表。
- Benchmark 任务完成情况对比。
- 实验原始数据和分析报告。

核心结论：标准化工具协议、Schema 校验和结构化错误处理是否提高了 Agent 的工具调用可靠性？这些机制带来了多少额外通信开销？

---

# 四、实验二：故障恢复与执行可靠性实验

## 4.1 研究目的

研究分布式 Agent 系统在工具超时、网络异常、数据库连接中断、重复请求和 Worker 崩溃等情况下，能否通过可靠性机制保证任务正确完成。

重点研究：

- Timeout。
- Retry 和 Backoff。
- Idempotency。
- Structured Error。
- Worker Heartbeat。
- Trial 故障恢复。
- Run 状态持久化。
- 任务取消与系统重启恢复。

特别关注一个典型问题：

服务端已经成功执行请求，但客户端没有收到响应，导致客户端再次提交请求，系统如何避免重复创建 Run 和重复产生副作用？

## 4.2 实验组设计

采用逐步增加可靠性机制的五组对照：

A 组：基础版本，不具备完善的超时、重试、幂等和故障恢复机制。

B 组：A + Timeout。

C 组：B + Retry 和 Backoff。

D 组：C + Idempotency。

E 组：D + Worker Heartbeat 和 Recovery。

通过逐步增加机制，观察各项机制对故障恢复能力的影响。

## 4.3 故障注入场景

至少准备以下八种场景：

F1：MCP 工具响应过慢。

F2：MCP Server 返回 HTTP 500。

F3：PostgreSQL 连接暂时中断。

F4：请求已经成功执行，但响应丢失。

F5：用户重复提交相同请求。

F6：Worker 执行 Trial 时崩溃。

F7：Backend 重启。

F8：用户运行过程中取消任务。

重点验证 F4、F5、F6。

其中，F4 必须验证相同 Idempotency Key 重试后返回原来的 Run ID，而不是创建新的 Run。

还需要测试相同 Idempotency Key 对应不同请求内容时，系统是否正确返回冲突。

F6 需要验证 Worker 崩溃后，系统能否检测失效进程、识别未完成 Trial，并由其他 Worker 恢复后续执行。

## 4.4 Benchmark 在本实验中的作用

优先复用实验一已经筛选的 MLAgentBench 和 DSBench 任务。

使用相同的机器学习任务作为故障注入工作负载。

例如：

1. Agent 接收一个 Benchmark 任务。
2. Agent 制定实验方案。
3. 系统创建 Run。
4. Worker 开始执行模型训练和 Trial。
5. 在不同执行阶段注入故障。
6. 检查系统能否恢复。
7. 重新运行 Benchmark 评价器，检查最终任务结果。

为了保证实验公平性：

- 固定任务 ID。
- 固定数据集版本。
- 固定随机种子。
- 固定模型配置和计算预算。
- 固定故障注入位置。
- 保存每次运行的原始状态和日志。

Benchmark 负责提供机器学习工作负载，故障注入和恢复机制由我们自己实现。

## 4.5 实施工具

- pytest。
- pytest-asyncio。
- Python subprocess / multiprocessing。
- HTTPX / FastAPI TestClient。
- PostgreSQL。
- Optuna。
- psutil。
- 自定义 Fault Injection 模块。
- Locust（可选）。
- MLAgentBench。
- DSBench。

不要求使用 Docker，可以直接在 Windows 本地启动多个进程并注入故障。

建议设计统一故障配置，支持延迟响应、丢弃响应、模拟 HTTP 500、终止 Worker、断开测试数据库连接等操作。

## 4.6 评价指标

- 故障恢复成功率。
- 重复 Run 数量。
- 重复副作用次数。
- 任务丢失率。
- 平均恢复时间 MTTR。
- 平均 Retry 次数。
- 额外延迟。
- Worker 崩溃后的 Trial 恢复情况。
- Run 最终状态一致性。
- Benchmark 任务最终完成情况及评价分数。

特别注意：

不要声称系统实现了严格的 Exactly-once Execution。

合理目标是允许必要时重复计算，通过幂等控制、状态持久化和副作用管理，避免重复创建业务对象和重复产生不可逆操作。

## 4.7 实验规模

每种故障分别测试，不要一开始同时注入多个故障。

建议关键故障场景每种配置重复 20 次，普通故障可以先进行 5 次 Pilot Test，再决定正式规模。

单项故障完成后，再增加组合故障测试，例如 Worker 崩溃后 Backend 重启。

Benchmark 任务不必全部重复运行，优先选择少量具有代表性的任务，并与系统级故障测试相结合。

## 4.8 最终产出

- 不同可靠性配置下的故障恢复成功率。
- 不同故障类型下的恢复时间分布。
- 重复 Run 和重复副作用对比。
- Worker 崩溃与任务恢复时间线。
- Benchmark 任务恢复前后的完成情况对比。
- 故障注入日志和实验分析报告。

核心结论：Timeout、Retry、Idempotency 和 Heartbeat 是否有效提高了系统的可靠性？增加这些机制带来了多少额外开销？

---

# 五、实验三：多 Worker 并行性能实验

## 5.1 研究目的

研究增加 Worker 数量是否能够提升机器学习超参数优化的执行效率，以及 PostgreSQL、任务调度和计算资源如何影响并行效率。

重点研究：

- Worker Pull。
- Optuna Shared Storage。
- PostgreSQL 并发访问。
- Trial 任务分配。
- 多 Worker 资源竞争。
- 并行加速比和并行效率。

## 5.2 实验组设计

在同一台电脑上首先进行本地实验：

A 组：1 Worker。

B 组：2 Workers。

C 组：4 Workers。

D 组：8 Workers。

每组完成相同的 96 个 Trial，总预算固定为 96，而不是每个 Worker 各执行 96 次。

所有 Worker 连接同一个 PostgreSQL 和同一个 Optuna Study。

本地实验完成后，再考虑增加矩池云远程 Worker。

## 5.3 数据集和模型

建议使用 Scikit-learn 的 make_classification 生成固定的合成二分类数据集：

- 样本量：30,000。
- 特征数：24。
- informative features：15。
- redundant features：5。
- 固定 random_state。

使用 RandomForestClassifier 进行超参数优化。

建议搜索参数：

- n_estimators：50–200。
- max_depth：3–20。
- min_samples_split：2–20。
- min_samples_leaf：1–10。
- max_features：sqrt、log2、None。

评价指标采用 ROC-AUC。

控制 RandomForest 的 n_jobs=1，避免每个 Worker 内部再进行大量并行，导致 CPU 过度竞争。

## 5.4 必须区分两种实验

### 实验 A：固定工作负载性能测试

预先生成相同的 96 组参数配置，让不同数量的 Worker 执行完全相同的任务。

主要研究计算速度、调度开销和并行效率。

### 实验 B：真实 HPO 效果测试

使用 Optuna TPE，在不同 Worker 数量下执行相同搜索预算。

比较相同运行时间内找到的最佳 AUC，以及最终最优模型效果。

注意：TPE 是自适应采样算法，多 Worker 执行顺序可能不同，因此不同实验组不一定得到相同的参数搜索路径。不要将搜索路径差异误认为纯粹的执行性能差异。

## 5.5 Benchmark 在本实验中的作用

本实验采用两层测试设计。

### 第一层：严格控制变量的性能测试

继续使用 make_classification 合成数据集。

固定数据集、参数配置、模型和 Trial 数量，专门研究 Worker 数量变化对执行效率的影响。

这是本实验的主要性能评价依据。

### 第二层：真实 Benchmark 工作负载验证

从 DSBench 的建模任务中，优先筛选适合 Scikit-learn 的分类和回归任务。

后续可以从 MLE-bench 中选择少量轻量级任务进行扩展验证。

在不同 Worker 配置下执行相同任务，比较实际机器学习工作负载的执行表现。

注意：

不能直接把难度不同的 Benchmark 任务分别分配给不同 Worker，然后比较总耗时。

必须保证对照组处理相同的任务集合、数据版本、参数配置和计算预算。

如果 Benchmark 原始任务不适合并行执行，应当将其作为独立任务负载，而不是强行拆分。

## 5.6 实施工具

- Optuna：超参数优化。
- PostgreSQL：共享 Study 和 Trial 存储。
- Scikit-learn：模型训练。
- Python multiprocessing / subprocess：启动多个 Worker。
- psutil：CPU、内存和进程监控。
- MLflow：实验记录。
- Pandas / Matplotlib：数据统计和绘图。
- DSBench：真实建模任务。
- MLE-bench：后续扩展任务。

## 5.7 实验步骤

1. 完成 PostgreSQL 迁移。
2. 验证单 Worker 可以执行完整的 Trial 预算。
3. 实现可配置的 Worker 数量。
4. 实现全局 Trial Budget 控制。
5. 分别运行 1、2、4、8 Worker。
6. 每种配置至少重复 5 次。
7. 记录执行时间、Trial 吞吐量、CPU、内存和数据库开销。
8. 使用 MLflow 保存实验配置和结果。
9. 选择少量 DSBench 任务，开展真实工作负载验证。

考虑到本地 Ryzen 7 5825U、16GB 内存，1、2、4 Worker 作为主要实验组，8 Worker 作为压力测试组。

## 5.8 评价指标

加速比：

S(n) = T(1) / T(n)

并行效率：

E(n) = S(n) / n

Trial 吞吐量：

Throughput = 完成的 Trial 数 / 总执行时间

其他指标：

- 总执行时间。
- CPU 利用率。
- 内存使用量。
- PostgreSQL 连接数量。
- 数据库查询开销。
- Worker 空闲时间。
- 最佳 AUC 随时间变化。
- Benchmark 任务完成时间及评价结果。

## 5.9 远程 Worker 扩展实验

本地实验完成后，考虑通过 MatPool MCP 接入远程 CPU/GPU 资源。

额外记录：

- 资源租赁和启动时间。
- 数据集传输时间。
- 网络延迟。
- 任务排队时间。
- 远程训练时间。
- 结果返回时间。
- 资源使用成本。

核心结论：增加 Worker 数量是否能提高 HPO 吞吐量？系统的并行效率如何？性能瓶颈来自 CPU、数据库还是任务调度？

## 5.10 最终产出

- Worker 数量与加速比曲线。
- Worker 数量与并行效率曲线。
- CPU 和内存使用率对比图。
- Trial 吞吐量对比图。
- 不同并行配置下最佳 AUC 随时间变化曲线。
- Benchmark 真实任务执行性能对比。
- 性能测试报告。

---

# 六、实验四：人机协作与风险审批实验

## 6.1 研究目的

研究不同审批策略对 Agent 执行效率、安全性和用户干预成本的影响。

重点研究：

- Human-in-the-loop。
- 自动执行与用户审批。
- 基于风险等级的审批。
- Tool Runtime 权限控制。
- 高风险操作拦截。
- 审批状态管理。

## 6.2 实验组设计

A 组：保守审批。

所有会改变系统状态的普通操作都需要用户确认，读取数据等只读操作可以自动执行。高风险操作必须确认。

B 组：一键执行。

实验方案通过系统校验后自动提交，普通实验操作自动执行。高风险操作仍然必须明确确认。

C 组：风险分级审批。

根据工具的风险等级决定是否审批：

- 低风险：自动执行。
- 中风险：根据操作影响和用户策略决定是否审批。
- 高风险：必须明确确认。

特别注意：

关闭实验方案确认开关，不能绕过 GPU 租赁、扣费、释放付费资源和删除文件等高风险操作的授权要求。

风险等级由系统 Tool Registry 和权限策略定义，不能由 LLM 自行决定是否需要审批。

## 6.3 风险分级示例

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

具体等级应根据实际副作用进一步审核。

## 6.4 测试场景

建议准备 20 个标准化场景，覆盖：

- 普通数据检查。
- 模型选择和实验方案生成。
- 创建机器学习任务。
- 修改或取消任务。
- 租赁资源和删除文件等高风险操作。

每个场景记录预期审批要求、Agent 操作、审批结果和最终执行结果。

需要测试：

- 用户批准。
- 用户拒绝。
- 用户超时未操作。
- 重复提交审批结果。
- 审批请求过期。
- 未授权工具调用。

第一阶段采用模拟审批用户，保证实验可重复。

可以设置模拟审批时间：

- 自动通过：0 秒。
- 普通审批：5 秒。
- 高风险审批：10 秒。

这些是实验参数，不代表真实用户的审批时间。

## 6.5 Benchmark 在本实验中的作用

优先使用 MLAgentBench 和 DSBench 中已经筛选的任务作为用户需求来源。

例如，将原始 Benchmark 任务描述转换为用户自然语言请求：

用户要求：

请分析这个数据集，选择合适的分类模型，优化超参数并生成实验报告。

Agent 接收请求后，生成实验方案，并根据当前审批策略决定是否等待用户确认。

在三种审批策略下，使用相同的任务、数据集和计算预算。

需要测试：

- 自动执行。
- 用户批准。
- 用户拒绝。
- 用户超时。
- 高风险操作拦截。

Benchmark 负责提供任务需求和机器学习任务评价，审批流程和安全指标由我们自行设计。

特别注意：

原始 Benchmark 并不直接评价 Human-in-the-loop，因此不能把 Benchmark 原始得分直接当作人机协作评价结果。

## 6.6 实施工具

- Dashboard：审批界面。
- FastAPI：接收审批结果。
- Qwen API：生成实验方案。
- Tool Runtime：权限和风险校验。
- PostgreSQL：保存审批记录。
- pytest：权限与审批测试。
- Playwright：可选的前端自动化测试。
- MLflow：记录实验结果。
- MLAgentBench。
- DSBench。

高风险外部操作全部使用 Mock 服务，不在测试中产生真实费用或不可逆副作用。

## 6.7 评价指标

- 任务完成率。
- 端到端任务耗时。
- 审批次数。
- 审批等待时间。
- 用户干预次数。
- 高风险操作拦截率。
- 低风险操作误拦截率。
- 未授权高风险操作执行次数。
- Benchmark 原始任务评价结果。

最重要的安全约束：

未授权高风险操作执行次数必须为 0。

## 6.8 最终产出

- 不同审批策略的任务完成时间对比图。
- 不同策略的审批次数和人工干预次数对比图。
- 风险等级与审批结果分布图。
- Benchmark 任务完成情况对比。
- 高风险操作拦截测试报告。

核心结论：在保证高风险操作安全的前提下，风险分级审批能否减少不必要的用户干预，提高 Agent 自动化执行效率？

---

# 七、四项实验共用的实验记录与管理体系

正式实验必须具备统一的记录和结果管理机制。

## 7.1 实验记录字段

每条实验记录尽可能包含：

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

使用统一 Trace ID 关联一次用户请求涉及的 Backend、Agent、MCP、Orchestrator 和 Worker 调用。

对于 Benchmark 任务，还需要记录：

- 原始任务 ID。
- Benchmark 仓库版本或 Git Commit。
- 数据集版本。
- 任务评价协议。
- 任务适配方式。
- 是否修改原始任务环境。
- 是否采用官方评价器。

建议使用结构化 JSON 日志。后续可以考虑 OpenTelemetry，不要求第一版立即部署完整的监控系统。

## 7.2 MLflow 管理方式

建议为四项研究实验分别创建 MLflow Experiment：

- EXP-01 Tool Reliability
- EXP-02 Fault Recovery
- EXP-03 Worker Scaling
- EXP-04 Human Approval

每个实验组可以使用 Parent Run，每次具体测试和重复实验使用 Child Run。

保存：

- 实验配置 JSON。
- 原始数据 CSV。
- 结构化日志。
- 评价指标。
- 图表。
- Markdown 实验报告。
- Benchmark 任务信息及评价结果。

PostgreSQL 负责系统业务状态和任务管理，MLflow 负责实验追踪，不要直接操作 MLflow 内部数据库表。

如果 MLflow 尚未接入，实验模块先支持 CSV 和 JSON 导出，待 M6 接入后再补充 MLflow 集成。

## 7.3 实验统计要求

不要只报告平均值。

建议：

- 成功率：报告比例和 95% 置信区间。
- 延迟：报告中位数、P95 和四分位距。
- 加速比：报告不同 Worker 数量下的结果。
- 故障恢复：报告恢复成功率和恢复时间分布。
- Benchmark：报告原始任务评分及系统执行指标。

正式实验应保存每次重复运行的原始数据，确保能够复现和重新分析。

---

# 八、实验开发与实施顺序

建议按照以下顺序准备和实施：

阶段 0：统一实验基础设施。

预留 Trace ID、结构化日志、实验配置和结果导出接口。

阶段 1：Benchmark 调研与任务筛选。

先调研 MLAgentBench、DSBench 和 MLE-bench，确定第一阶段可以运行的任务。

不要求立即下载全部数据或运行全部任务。

建立最小可用 Benchmark Adapter，优先接入少量 MLAgentBench 和 DSBench 任务。

阶段 2：实验一。

等待 M4 完成，开展工具调用可靠性测试。

阶段 3：实验四。

等待审批和权限管理功能完善，开展人机协作实验。

阶段 4：实验二。

等待 Run 生命周期、幂等、超时、重试和 Worker Heartbeat 完善，开展故障注入实验。

阶段 5：实验三。

等待 PostgreSQL 迁移和多 Worker 功能完成，开展并行性能实验。

阶段 6：综合实验。

将工具调用、审批、故障恢复和多 Worker 结合，使用筛选后的 Benchmark 任务测试完整机器学习实验流程。

---

# 九、最终开发要求

1. 请以现有项目实际代码为基础，不要假设所有机制已经实现。
2. 四项实验必须有可重复执行的实验脚本。
3. 每个实验都必须能够自动保存原始数据和实验配置。
4. 每个实验都必须有统一的评价指标计算方法。
5. 每个实验都应自动生成图表和 Markdown 分析报告。
6. 不要只编写模拟结果或手动填写实验指标。
7. 故障注入必须可控、可重复，不能影响正式数据和真实资源。
8. 多 Worker 实验必须严格控制全局 Trial 预算。
9. 不要把 Agent 决策错误与系统执行故障混为一谈。
10. 不要预设实验结果，所有结论必须来自真实运行数据。
11. 不要为了实验模块大规模重构现有 Agent 主体。
12. 不要引入当前不必要的 Hadoop、Spark、Docker、Redis、RabbitMQ 等组件。
13. 如果某项实验依赖的系统功能尚未实现，请明确标记为待开发，不要声称实验已经完成。
14. 不要为了接入 Benchmark 而破坏现有 Model Registry、Skill Library、Tool Runtime、Orchestrator 和 Worker 架构。
15. 不要一次性下载全部 Benchmark 数据，先完成任务筛选、资源评估和兼容性测试。
16. 对 Benchmark 任务的修改、适配和评价协议变化必须做好记录，不得将适配实验冒充官方 Benchmark 成绩。
17. 每项实验都应同时保存机器学习任务评价结果和系统运行评价结果，二者分开统计。

最终目标：

建立一套完整、可重复、可量化的分布式 Agent 系统评估体系。

通过复用现有机器学习 Benchmark 和四项自主设计的系统实验，验证我们设计的工具调用机制、Tool Runtime、故障恢复机制、多 Worker 协作和人机审批策略的实际价值。

课程项目最终不仅要展示 Agent 能够完成机器学习实验，还要通过对照实验、故障注入和性能测试，证明系统在可靠性、安全性和可扩展性方面的设计是有效的。

本项目的研究逻辑是：

现有 Benchmark 提供标准化机器学习任务，验证 Agent 是否具备完成真实机器学习工作的能力；

四项系统实验验证 Agent 在执行这些任务时，是否具备可靠的工具调用、故障恢复、并行执行和安全的人机协作能力。

两者结合，形成完整的 Agent 应用能力与分布式系统能力评价体系。
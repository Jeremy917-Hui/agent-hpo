# Agent-HPO 正式实验总结

本项目围绕 W14-A 的工具协议与运行时问题展开。Agent 通过 ReAct 发现工具、读取模型规格并提出方案，审批事务负责约束写入，Worker 在共享 Trial 预算内执行。实验把协议开销、错误恢复、写入副作用、并行性能和真实预测质量放在同一套执行链上验证。

## 1. 工具协议和分布式机制

| 机制 | 实现 | 观察结果 |
| --- | --- | --- |
| Schema 与结构化返回 | MCP 发现工具定义，C/D 在 RPC 前检查；服务端继续检查业务限制 | 两种只读工具、三条路径的 1,200 次结果一致。无效参数和未知工具探针可在客户端拦截 |
| 服务定位与能力发现 | 明确配置服务入口，握手后通过 `tools/list` 发现能力；ReAct 累计目录证据 | Bank Marketing 中，D 组凭错误详情恢复目录缺项。修复累计逻辑后，Bank 和 Ames 的相关题共 8 次复测全部通过 |
| Authentication 与审批 | HTTP 区分只读和操作凭据，审批绑定参与者、版本、计划哈希和资源策略 | 无令牌返回 401，用只读凭据写入返回 403。过期、版本失配与超出自动审批额度的请求没有新增 Run |
| Idempotency 与 timeout | 审批事务写入后保存幂等键与 Run ID，客户端识别响应超时 | 首次 HTTP 响应在提交后丢失，同键重试获得原 Run，只有一份 Run 和八个 Trial。异方案复用该键返回 409 |
| Retry 与执行恢复 | 区分可重试性和副作用确定性，采用总时限、有限次数和退避；Worker 故障后按原预算继续 | Worker 退出和两库短时断开各重复三次，恢复进度中位数分别为 2.594、21.859 秒，无重复编号或超预算。云端断一条 SSH 后成功 89/90，2.766 秒后完成数继续增长 |

热会话下 `list_models` 的 P50 为 Python 1.437 ms、MCP stdio 5.105 ms、MCP 回环 HTTP 6.888 ms。真实 Iris 规划的一次样本中，模型 API 往返共 8.437 s，工具共 0.141 s。288 次 Bank 规划中 A、B、C、D 分别通过 67、68、68、72 次，每组 72 次。D 的结果主要来自对一个实际目录缺陷的恢复，另一个较容易的 Iris 错误反馈对照中两组均为 12/12。结构化错误的收益与任务和故障类型有关。详见[完整协议、故障与审批实验](../course-experiments.md)。

## 2. 六项外部监督任务

12 月 4 日至 5 日共核对 **90 个计划 Run，89 份合规方案或固定配置，88 个有效官方分数**。两次未出分都保留在原组分母。对实际获批的 89 次执行，应用数据库与 Optuna 共核对 **7,120 个编号，6,876 个成功 Trial，244 个失败 Trial**。76 个 Run 同时满足有效提交和 80 个成功 Trial。在独立目录将所有 88 份预测重新交给固定版本的评分器，88 个分数均与原记录一致。[冻结协议](../evidence/benchmark-formal-20261204/protocol.json) · [逐轮结果与账本来源](../evidence/benchmark-analysis-20261205/benchmark-summary.json) · [独立重评分收据](../evidence/benchmark-analysis-20261205/scoring-replay.json)

| 组别 | 合规 / 计划 | 有效提交 / 计划 | 成功 Trial / 已分配 | 规划 Token 合计 |
| --- | ---: | ---: | ---: | ---: |
| A 直调 | 17/18 | 17/18 | 1,296/1,360 | 1,265,000 |
| B MCP SDK | 18/18 | 18/18 | 1,380/1,440 | 1,246,986 |
| C 客户端预校验 | 18/18 | 18/18 | 1,380/1,440 | 1,281,802 |
| D 结构化错误 | 18/18 | 17/18 | 1,380/1,440 | 1,259,082 |
| 固定 Optuna | 18/18 | 18/18 | 1,440/1,440 | 0 |

五组使用相同任务划分、随机种子 2021–2023、总上限 80 Trial 和每实例 4 个单线程 Worker。A–D 使用 `deepseek-v4.1-flash-1017`，关闭 Skill。固定 Optuna 把该组全部预算分配给分类或回归的 XGBoost。Agent 可从注册表中选一家或多家模型，多个模型共享总上限。固定 Optuna 衡量预选模型后搜索的表现。若要进一步检验模型家族分配能力，可以以同一任务和种子并列增加多模型自适应 Optuna。

| 任务 | 官方指标 | A | B | C | D | 固定 Optuna |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| House-price | MAE ↓ | 17,685.16 | 17,414.79 | 18,307.70 | 17,584.86 | **17,215.96** |
| Playground S4E2 | Accuracy ↑ | **0.90607** | 0.90487 | **0.90607** | 0.90559 | 0.90462 |
| Playground S4E4 | RMSLE ↓ | 0.15187 | 0.15163 | 0.15144 | **0.15144** | 0.15201 |
| Porto Seguro | Normalized Gini ↑ | 0.27981 | 0.28095 | **0.28226** | 0.27639 | 0.28197 |
| Santander Satisfaction | ROC-AUC ↑ | 0.84116 | 0.84160 | **0.84200** | 0.84165 | 0.84169 |
| Santander Transaction | ROC-AUC ↑ | 0.88918 | **0.89031** | 0.88904 | 0.88884 | 0.88885 |

表中取有效提交中位数，粗体依据未舍入值。房价 A 和 S4E2 D 的有效分数各两次，其他单元格三次。固定 Optuna 的房价 MAE 最低，但 B 在同种子下曾赢过固定组两轮。S4E4 四个 Agent 组的 12 次配对均取得较低 RMSLE，每轮均以 LightGBM 为胜出模型。Santander 交易预测上，B 的 AUC 中位数比固定组高约 0.00146，C 则三次配对均略高。这些比较依赖共享的外层测试集，适合呈现任务内变化以及预算与时间的取舍。[分组分数范围、单次耗时、Token 与配对统计](../evidence/benchmark-analysis-20261205/benchmark-groups.csv)

固定组在房价的全流程中位耗时约 54 s，四个规划组为 70–102 s。交易预测则相反，固定组中位耗时约 36.2 min，四组约 23.0–25.0 min。Trial 数相同，但模型与参数不同会改变拟合开销。训练时长和 Token 应随分数报告，计算量不能从 Trial 计数直接推出。

预算曲线采用终态时间排序。每到第 20、40、80 个已结束 Trial 记录到当时为止的最佳验证分数，失败也消耗名额。例如，固定组在 Santander 满意度的三个检查点中位数分别约为 0.85116、0.85195、0.85300，但其官方留出 AUC 中位数为 0.84169。80 次允许观察到后段仍有验证提升，官方分数仍需由独立测试计算。

### 失败与有效预算

| 层级 | 现象 | 保留方式 |
| --- | --- | --- |
| 规划 | 房价 A 第 1 次 `QWEN_CONNECTION_ERROR`，未获批 | 原规划记录与失败 outcome；不创建 Trial 账本 |
| 拟合 | Porto Seguro 的 240 次 `MODEL_MEMORY_LIMIT` 和 4 次 `CLOUD_WORKER_DISCONNECTED` | Trial 留在同一个 Study，占用原预算；其余候选仍可出分 |
| 终态导出 | S4E2 D 第 2 次有 80 个成功 Trial，但收尾返回 `CLOUD_WORKER_PROTOCOL` | 保留原失败 outcome，从应用与 Optuna 只读补存 [80 条一致记录](../evidence/benchmark-formal-20261204/2155020/playground-series-s4e2__D__r2/ledger-recovered.json) |

Porto Seguro 只有固定组的 3 轮有 80 个成功 Trial。A、B、C、D 组分别完成 176、180、180、180 次，分母均为 240。估算器按名义列的保守类别上界计算密集编码内存，触发 4 GiB 的单 Trial 计划限额。这是拟合前的资源判定。实例实际内存、进程准备峰值 RSS 和计划上限各有不同含义。报告保留该组官方分数及成功 Trial 数，使这个差异可见。

### 数据接入与评分

| 任务 | 训练 / 验证 / 测试 | 输入大小 | 来源 |
| --- | ---: | ---: | --- |
| House-price | 934 / 234 / 292 | 0.45 MiB | MLAgentBench 从原 Kaggle 训练表按原顺序 80/20 划分 |
| Playground S4E2 | 13,284 / 3,322 / 4,152 | 2.69 MiB | DSBench 处理后重划分 |
| Playground S4E4 | 57,993 / 14,499 / 18,123 | 5.15 MiB | DSBench 处理后重划分 |
| Porto Seguro | 380,935 / 95,234 / 119,043 | 176.66 MiB | DSBench 处理后重划分 |
| Santander Satisfaction | 48,652 / 12,164 / 15,204 | 72.56 MiB | DSBench 处理后重划分 |
| Santander Transaction | 128,000 / 32,000 / 40,000 | 289.55 MiB | DSBench 处理后重划分 |

发布版本、数据体量、SHA-256、标签隔离、划分种子、名义列与缺失处理均登记。Spaceship Titanic 单独跑通评分，未进入六任务比较。把冒烟和正式任务共 7 份数据在新目录重新准备，模型输入、评分标签的 SHA-256 及三类分区行数全部一致。DSBench 已核对竞赛来源映射与发布重划分数据的文件指纹。该批未逐文件与原 Kaggle 包比对。正式阶段在同区私有缓存检验输入 SHA-256，交易预测试跑准备峰值约 4.65 GiB，Porto Seguro 约 2.66 GiB，均为单个进程的准备观测。[兼容性与数据血缘](../evidence/benchmark-preflight-20261204.json) · [实际分区和输入指纹](../evidence/benchmark-data-prepared-20261204.json) · [数据准备复跑](../evidence/benchmark-analysis-20261205/data-preparation-replay.json)

## 3. 并行与补测范围

Bank Marketing 的 1、2、4、8 Worker 每档三次。四 Worker 的全流程中位数 61.685 s 最短，对比单 Worker 提升 1.37 倍。八 Worker 的 Trial 窗口中位数 7.918 s 最短，提升 6.25 倍。前者测量取得报告的时间，后者测量应用账本上的 Trial 窗口。[Bank 固定负载记录](../evidence/bank-matpool-2155530-repeats-20261204.json)

OpenML HIGGS、Nomao 按用户确认排除，没有混入正式结果。另以已核验的 Santander Satisfaction 作为第二种云端固定负载，保留 1 Worker 试跑、配置与逐次拟合时间。试跑 8/8 成功，实际拟合窗口 116.744 s，最大已观测准备 RSS 2.14 GiB。该补测用同一台实例、固定 8 个 XGBoost Trial、单线程、关闭早停，记录每轮全流程、远端拟合窗口、吞吐及峰值并发。[补测配置及逐轮记录](../evidence/cloud-scaling-satisfaction-20261205-r2/)

| Worker | 远端窗口中位数（秒） | 全流程中位数（秒） | 全流程范围（秒） | Trial/秒中位数 | 峰值并发 | 失败 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 114.93 | 293.87 | 291.00–316.61 | 0.0272 | 1 | 0 |
| 2 | 57.99 | 238.41 | 236.69–263.48 | 0.0336 | 2 | 0 |
| 4 | 30.03 | 213.79 | 210.58–237.60 | 0.0374 | 4 | 0 |
| 8 | 15.92 | 205.41 | 202.41–216.30 | 0.0389 | 8 | 0 |

四档各十轮，320 个 Trial 全部成功，应用与 Optuna 账本一致。实际拟合窗口的最高加速是 8 Worker 的 7.22 倍，全流程的最高加速是 8 Worker 的 1.43 倍。所有配置中，单个 Worker 数据准备峰值 RSS 的最大观测为 2.14 GiB。Bank 的窗口使用应用 Trial 开始到终态，此次使用远端拟合起止。[全量分档统计与逐轮索引](../evidence/cloud-scaling-satisfaction-20261205-r2/summary.json)

Wine 和 Digits 分别以单 Worker、12 Trial 跑通聚类和降维。Wine 选择 KMeans，留出集轮廓系数 0.26179。Digits 选择 TruncatedSVD，留出集邻域保真度 0.99602。两个案例覆盖无监督流程的规划、审批、执行与结果导出。[无监督结果](../evidence/benchmark-unsupervised-20261204/summary.json)

## 4. 复跑与交付

本地验收优先使用 README 中的依赖锁与启动方式。2026 年 12 月 5 日运行 87 项定向回归测试，全部通过。全量测试发现 Iris 多分类的基线 CSV 多出了二分类 Gini 记录。修正离线基线的指标适用范围后，复跑为 164 项通过、8 项跳过。正式 Benchmark 的 Gini 和 RMSLE 评分记录均保留。[首次全量检查](../evidence/benchmark-analysis-20261205/full-suite-initial.log) · [修正后全量检查](../evidence/benchmark-analysis-20261205/full-suite-verified.log)

| 核验目标 | 脚本与索引 |
| --- | --- |
| 工具协议、反馈、故障与审批 | [实验手册 §8–12](../course-experiments.md) |
| 数据准备 | [16_prepare_benchmark_data.py](../../scripts/16_prepare_benchmark_data.py)，依照预检清单核对上游后执行 |
| 跑批及双账本核对 | [17_run_benchmark.py](../../scripts/17_run_benchmark.py)，使用新输出路径和隔离工作区 |
| 固定负载并行 | [18_cloud_worker_scaling.py](../../scripts/18_cloud_worker_scaling.py)，固定参数与各轮路径见补测配置 |
| 正式结果聚合 | [19_summarize_benchmark.py](../../scripts/19_summarize_benchmark.py)，要求 90 个唯一 Run 并检查所有获批 Run 的账本 |
| 用留存提交重评分 | [20_replay_benchmark_scores.py](../../scripts/20_replay_benchmark_scores.py)，逐份核对固定评分器和预测文件 SHA-256 |
| 并发补测聚合 | [21_summarize_cloud_scaling.py](../../scripts/21_summarize_cloud_scaling.py)，校验每轮固定方案和实际账本 |

正式日志副本、摘要、失败原始状态与 SHA-256 校验单已汇集到[本地归档](../evidence/benchmark-formal-20261204/operator-archive/final-20261205)。各任务的[提示词与统一约束](../evidence/benchmark-formal-20261204/prompt-catalog-20261204.md)可以与对应的 planning.json 对照。提交仓库的证据包包含可复算的配置、账本与汇总。预测文件、原始比赛数据和评分端标签在本地实验目录保留。

"use strict";

let approval = null;
let activeRun = null;
let selectedTarget = null;
let targetIssue = null;
let trackingEnabled = false;
let pollTimer = null;
let runSequence = 0;
let followup = null;
let shownRun = null;
let llmConfigured = false;
let cloudWorkerLimit = 1;
let cloudMemoryMib = null;
const demoText = "对该数据集的 target 做分类，对比逻辑回归和随机森林，总共 8 个 Trial，以 f1_macro 为指标。";
const modelNames = {LogisticRegression: "逻辑回归", RandomForestClassifier: "随机森林"};
const runLabels = {QUEUED: "排队中", RUNNING: "训练中", CANCELLING: "正在取消", COMPLETED: "已完成", FAILED: "失败", CANCELLED: "已取消"};
const trialLabels = {WAITING: "等待", RUNNING: "运行", COMPLETE: "成功", FAIL: "失败", PRUNED: "已剪枝"};
const targetErrors = new Set(["TARGET_CONFIRMATION_REQUIRED", "TARGET_MISMATCH", "INVALID_CLASSIFICATION_TARGET", "INSUFFICIENT_CLASS_SAMPLES", "NUMERIC_TARGET_REQUIRED", "EXTERNAL_LABELS_REQUIRED"]);
const showScore = value => value == null ? "—" : Number(value).toFixed(4);
const showModel = value => modelNames[value] || value || "—";
const showMemory = mib => mib % 1024 === 0 ? `${mib / 1024} GiB` : `${mib} MiB`;

function operatorHeaders(extra = {}) {
  const token = byId("operator-token").value.trim();
  if (!token) throw new Error("请先输入本地操作令牌。");
  return {"Content-Type": "application/json", Authorization: "Bearer " + token, ...extra};
}

async function perform(button, status, fn) {
  button.disabled = true;
  try {
    await fn();
  } catch (error) {
    message(status, error.message, true);
  } finally {
    button.disabled = false;
  }
}

function searchRangeText(range, log) {
  return range.low + " – " + range.high + (log ? "（对数）" : "");
}

function changedSearchRanges(plan) {
  return Object.entries(plan.search_space_overrides || {}).flatMap(([model, overrides]) =>
    Object.entries(overrides).map(([parameter, requested]) => {
      const spec = plan.model_specs[model];
      const original = spec.parameter_space[parameter];
      return {model, parameter, requested, original,
        expanded: requested.low < original.low || requested.high > original.high};
    }));
}

function showPlan(result) {
  approval = null;
  byId("approval-panel").hidden = true;
  message("plan-message", result.message, result.status !== "PLAN_READY");
  if (targetErrors.has(result.error?.code)) byId("target-guide").hidden = false;
  renderTable("trace-table", ["规划步骤", "工具", "结果", "错误码", "耗时（ms）"], result.trace
    .filter(item => item.event === "tool_result")
    .map(item => [item.round, item.tool_name, item.result.ok ? "通过" : item.result.error.message,
      item.result.error?.code || "—", item.duration_ms]));
  byId("trace-panel").hidden = !result.tool_calls;
  if (!result.approval || !result.plan) return;
  const plan = result.plan.run_plan;
  const parallelTrials = Math.min(plan.cloud_workers || 1, plan.total_trials);
  const memoryBudget = plan.execution.memory_limit_mb;
  const changedRanges = changedSearchRanges(plan);
  approval = {...result.approval, datasetId: plan.dataset_id, target: plan.target_column, iteration: plan.iteration, key: crypto.randomUUID()};
  const requiresExpansionApproval = changedRanges.some(range => range.expanded);
  byId("approval-policy").textContent = requiresExpansionApproval ? "本轮包含超出默认范围的区间，需要手动确认。"
    : plan.cloud_target ? "确认后会把本轮数据交给所选云端 Worker。"
    : approval.requested_policy !== approval.effective_policy ? "本次方案超过自动提交范围，需要手动确认。"
    : approval.effective_policy === "automatic" ? "本次方案符合自动提交条件。" : "等待操作员确认。";
  renderTable("plan-table", ["设置", "值"], [
    ["数据集", plan.dataset_id], ["任务", tasks[result.plan.task_type]], ["目标 / 参考标签", plan.target_column || "无"],
    ["候选模型", plan.models.map(showModel).join("、")],
    ["训练位置", plan.cloud_target ? `${plan.cloud_target.label} · 实例 ${plan.cloud_target.instance_id}` : "本机 Worker"],
    ["每 Trial 资源", `CPU · ${plan.execution.cpu_threads} 线程 · ${showMemory(memoryBudget)} 内存估算预算`],
    ...(plan.execution.feature_selection_k ? [["特征选择", `最多保留 ${plan.execution.feature_selection_k} 个编码后特征`]] : []),
    ...(plan.cloud_target ? [
      ["云端并发上限", `${plan.cloud_workers || 1} 个 Worker · 最多同时跑 ${parallelTrials} 个 Trial`],
      ["并发内存预算合计", `${showMemory(parallelTrials * memoryBudget)}${cloudMemoryMib ? ` · 实例配额 ${showMemory(cloudMemoryMib)}` : ""}`],
    ] : []),
    ...(plan.iteration ? [["实验迭代", `第 ${plan.iteration.number} 轮 / 最多 ${plan.iteration.limit} 轮`]] : []),
    ["本次规划请求", result.mode === "scripted" ? "离线演示 · 0 次 LLM 请求" : `${result.rounds} 次 LLM 请求`],
    ["优化指标", `${metricLabels[plan.metric] || plan.metric}（${plan.direction === "minimize" ? "越低越好" : "越高越好"}）`], ["Trial 总预算", plan.total_trials],
    ...(plan.trial_budget ? [["每模型 Trial 上限", plan.trial_budget.per_model], ["早停", plan.trial_budget.early_stopping_patience == null
      ? "关闭" : `连续 ${plan.trial_budget.early_stopping_patience} 个有效 Trial 未改善`]] : []),
    ["随机种子", plan.execution.random_seed], ["搜索时限", plan.timeout_seconds + " 秒"],
    ["训练 / 验证 / 测试", [1 - plan.execution.validation_fraction - plan.execution.test_fraction,
      plan.execution.validation_fraction, plan.execution.test_fraction].map(x => (x * 100).toFixed(0) + "%").join(" / ")],
  ]);
  const fixed = Object.entries(plan.fixed_parameters).flatMap(([model, options]) =>
    Object.entries(options).map(([key, value]) => [showModel(model), key, value]));
  renderTable("fixed-table", ["模型", "固定参数", "审批值"], fixed);
  byId("fixed-table").hidden = !fixed.length;
  const spaces = Object.entries(plan.model_specs).flatMap(([model, spec]) =>
    Object.entries(spec.parameter_space).map(([key, value]) => {
      const original = value.kind === "categorical"
        ? value.choices.map(item => item === null ? "None" : item).join("、")
        : searchRangeText(value, value.log);
      const change = changedRanges.find(range => range.model === model && range.parameter === key);
      const effective = change ? searchRangeText(change.requested, value.log) + (change.expanded ? " · 超出默认" : "") : "沿用默认";
      const limit = spec.search_limits?.[key];
      return [showModel(model), key, original, plan.fixed_parameters[model]?.[key] !== undefined ? "固定值" : effective,
        limit ? searchRangeText(limit, value.log) : "—"];
    }));
  renderTable("space-table", ["模型", "超参数", "默认范围", "本轮方案", "允许扩展至"], spaces);
  byId("plan-space-panel").open = changedRanges.length > 0;
  byId("approval-panel").hidden = false;
}

function syncFeatureSelection() {
  const task = followup?.plan?.task_type || byId("plan-task").value;
  const disabled = ["clustering", "dimensionality_reduction"].includes(task);
  byId("feature-selection-option").hidden = disabled;
  byId("feature-selection-k").disabled = disabled;
}

function setFollowup(run) {
  followup = run;
  if (run) byId("feature-selection-k").value = run.plan.execution.feature_selection_k ?? "";
  syncFeatureSelection();
  approval = null;
  byId("approval-panel").hidden = true;
  byId("trace-panel").hidden = true;
  byId("followup-context").hidden = !run;
  byId("iteration-option").hidden = Boolean(run);
  for (const id of ["plan-task", "agent-mode", "manual-approval", "demo-data"]) byId(id).disabled = Boolean(run);
  byId("plan-button").textContent = run ? "生成下一轮方案" : "生成方案";
  byId("task-message").placeholder = run ? "例如，保留验证分数最高的模型，用 20 个 Trial 继续调参。"
    : "例如，比较两种分类模型，用 Macro F1，最多跑 8 次。";
  if (run) byId("followup-label").textContent = `第 ${run.iteration.number + 1} 轮 · Agent 会参考前 ${run.iteration.number} 轮的验证结果，继续使用原目标和指标。`;
}

byId("clear-followup").addEventListener("click", () => {
  setFollowup(null);
  message("plan-message", "已回到新实验规划。");
});

document.addEventListener("hpo-dataset-selected", event => {
  selectedTarget = event.detail.target;
  targetIssue = event.detail.issue;
  message("plan-readiness", targetIssue?.message || "", Boolean(targetIssue));
  byId("target-guide").hidden = !targetIssue;
  if (followup && (followup.plan.dataset_id !== event.detail.id || followup.plan.target_column !== selectedTarget)) {
    setFollowup(null);
    message("plan-message", "已切换数据或目标列。接下来会生成新系列的首轮方案。");
  }
  if (approval && (approval.datasetId !== event.detail.id || approval.target !== selectedTarget)) {
    approval = null;
    byId("approval-panel").hidden = true;
    message("plan-message", "数据集或目标列已变化，请重新生成方案。");
  }
});

byId("target-column").addEventListener("change", event => {
  const unsaved = (event.currentTarget.value || null) !== selectedTarget;
  message("plan-readiness", unsaved ? "目标列已改选。请保存新目标列，再生成方案。" : (targetIssue?.message || ""), unsaved || Boolean(targetIssue));
  byId("target-guide").hidden = !unsaved && !targetIssue;
});
byId("target-guide").querySelector("a").addEventListener("click", () => byId("target-column").focus());

byId("demo-data").addEventListener("click", event => perform(event.currentTarget, "plan-message", async () => {
  message("plan-message", "正在导入 Iris…");
  const result = await api("/api/experiments/demo-dataset", {method: "POST", headers: operatorHeaders()});
  byId("plan-task").value = "classification";
  await loadDatasets();
  await showDataset(result.dataset_id);
  byId("agent-mode").value = "scripted";
  syncSkillsToggle();
  byId("task-message").value = demoText;
  message("plan-message", "Iris 已导入并选择目标列。可以生成离线演示方案。");
}));

function syncSkillsToggle() {
  byId("skills-enabled").disabled = byId("agent-mode").value === "scripted";
}

byId("agent-mode").addEventListener("change", event => {
  if (event.currentTarget.value === "scripted") {
    byId("plan-task").value = "classification";
    byId("plan-task").dispatchEvent(new Event("change"));
    byId("task-message").value = demoText;
  }
  syncSkillsToggle();
});

byId("plan-task").addEventListener("change", () => {
  syncFeatureSelection();
  if (byId("plan-task").value !== "classification" && byId("agent-mode").value === "scripted") {
    byId("agent-mode").value = "qwen";
    if (byId("task-message").value === demoText) byId("task-message").value = "";
    syncSkillsToggle();
  }
  approval = null;
  byId("approval-panel").hidden = true;
});

byId("feature-selection-k").addEventListener("input", () => {
  approval = null;
  byId("approval-panel").hidden = true;
});

byId("execution-location").addEventListener("change", () => {
  byId("cloud-worker-count-option").hidden = byId("execution-location").value !== "cloud";
  approval = null;
  byId("approval-panel").hidden = true;
});

byId("cloud-worker-count").addEventListener("change", () => {
  approval = null;
  byId("approval-panel").hidden = true;
});

byId("plan-form").addEventListener("submit", event => {
  event.preventDefault();
  perform(byId("plan-button"), "plan-message", async () => {
    if (!selectedId) throw new Error("请先选择数据集并保存目标列。");
    if ((byId("target-column").value || null) !== selectedTarget) throw new Error("请先保存新目标列，再生成方案。");
    if (targetIssue) throw new Error(targetIssue.message);
    const draftDataset = selectedId, draftTarget = selectedTarget, task = byId("plan-task").value;
    const executionLocation = byId("execution-location").value;
    const cloudWorkers = executionLocation === "cloud" ? Number(byId("cloud-worker-count").value) : 1;
    const featureInput = byId("feature-selection-k");
    const featureCount = featureInput.disabled || featureInput.value === "" ? null : featureInput.valueAsNumber;
    const featureInputValue = featureInput.value;
    const parent = followup?.run_id || null;
    approval = null;
    byId("approval-panel").hidden = true;
    byId("trace-panel").hidden = true;
    message("plan-message", "生成方案中…");
    const result = await api("/api/experiments/plans", {
      method: "POST", headers: operatorHeaders(), body: JSON.stringify({
        dataset_id: draftDataset, mode: byId("agent-mode").value, message: byId("task-message").value.trim(),
        task_type: task || null,
        execution_location: executionLocation,
        cloud_workers: cloudWorkers,
        feature_selection_k: featureCount,
        approval_policy: byId("manual-approval").checked ? "manual" : "automatic",
        skills_enabled: !byId("skills-enabled").disabled && byId("skills-enabled").checked,
        ...(parent ? {parent_run_id: parent} : {iteration_limit: Number(byId("iteration-limit").value)}),
      }),
    }).catch(error => {
      if (targetErrors.has(error.code)) byId("target-guide").hidden = false;
      throw error;
    });
    if (parent !== (followup?.run_id || null) || draftDataset !== selectedId || draftTarget !== selectedTarget || task !== byId("plan-task").value || (byId("target-column").value || null) !== draftTarget || executionLocation !== byId("execution-location").value || (executionLocation === "cloud" && cloudWorkers !== Number(byId("cloud-worker-count").value))) {
      throw new Error("数据集或目标列已变化。请保存目标列并重新生成方案。");
    }
    if (featureInputValue !== featureInput.value) throw new Error("特征选择已变化，请重新生成方案。");
    showPlan(result);
    if (approval?.effective_policy === "automatic" && !byId("manual-approval").checked) {
      approval.automaticAttempted = true;
      await submitApproval(true);
    }
  });
});

async function submitApproval(automatic) {
  if (!approval) return;
  if ((byId("target-column").value || null) !== approval.target) {
    throw new Error("目标列已改选。请保存新目标列并重新生成方案。");
  }
  const submitted = approval;
  const {plan_id, version, plan_hash, key} = submitted;
  const result = await api("/api/experiments/plans/" + plan_id + "/approve", {
    method: "POST", headers: operatorHeaders({"Idempotency-Key": key}),
    body: JSON.stringify({version, plan_hash, automatic}),
  });
  if (result.worker_start_pending && approval === submitted) {
    message("plan-message", "Run 已创建，Worker 尚未启动。可再次点击，用同一请求键重试。", true);
  } else if (approval === submitted) {
    setFollowup(null);
    message("plan-message", `${automatic ? "已自动提交" : "已提交"} ${result.run_id}`);
  }
  await loadRuns(result.run_id);
  selectRun(result.run_id);
  loadRuntime();
}
byId("approve-button").addEventListener("click", event => perform(event.currentTarget, "plan-message", () =>
  submitApproval(Boolean(approval?.automaticAttempted && !byId("manual-approval").checked))));

const workerLabels = {BUSY: "训练中", IDLE: "空闲", STOPPED: "已停止", LOST: "已失联", FAILED: "失败"};
const localDate = value => value ? new Date(value).toLocaleString("zh-CN", {hour12: false}) : "—";
async function loadRuntime() {
  try {
    const state = await api("/api/experiments/runtime");
    const worker = state.active_worker;
    const busy = state.trial_workers.filter(item => item.state === "BUSY");
    const cloud = busy.filter(item => item.location === "cloud").length;
    const local = state.storage === "PostgreSQL" ? busy.length - cloud : Number(worker?.state === "BUSY");
    message("runtime-status", `${state.storage} · 训练中 ${local} 个本机 / ${cloud} 个云端 Worker`);
  } catch (error) { message("runtime-status", error.message, true); }
}

function workerLocation(worker) {
  return `${worker.hostname} · 进程 ${worker.worker_pid}`;
}

function showRunContext(run) {
  const target = run.plan.cloud_target;
  const cloud = run.cloud_worker;
  const cloudTrials = run.cloud_trial_workers || {};
  const facts = [
    ["Optuna Study", run.study_name], ["Run 协调进程", run.worker_id || "等待分配"],
    ["训练位置", target ? `${target.label} · 实例 ${target.instance_id}` : "本机 Worker"],
    ...(target ? [["云端并发上限", `${run.plan.cloud_workers || 1} 个 Worker`]] : []),
    ...(cloud ? [[Object.keys(cloudTrials).length ? "云端重训 Worker" : "云端 Worker", workerLocation(cloud)]] : []),
    ["协调进程状态", workerLabels[run.worker?.state] || run.worker?.state || "—"],
    ["Worker 更新", localDate(run.worker?.updated_at)], ["创建时间", localDate(run.created_at)],
    ["Trial 分布", `${run.completed_trials} 成功 · ${run.failed_trials} 失败 · ${run.pruned_trials} 剪枝`],
  ];
  byId("run-facts").replaceChildren(...facts.map(([label, value]) => {
    const box = document.createElement("div"), name = document.createElement("dt"), text = document.createElement("dd");
    name.textContent = label; text.textContent = value; box.append(name, text); return box;
  }));
  const workers = run.trial_workers || [];
  byId("trial-worker-panel").hidden = !workers.length;
  if (workers.length) renderTable("trial-workers-table", ["Worker", "状态", "Trial", "最后心跳"],
    workers.map(worker => [cloudTrials[worker.worker_id] ? workerLocation(cloudTrials[worker.worker_id]) : worker.worker_id.slice(-8), workerLabels[worker.state] || worker.state,
      worker.trial_number ?? "—", localDate(worker.updated_at * 1000)]));
  const audit = run.approval;
  byId("audit-panel").hidden = !audit;
  if (audit) {
    const policy = audit.approved_via === "automatic" ? "自动提交" : "人工确认";
    byId("audit-summary").textContent = `${policy} · ${localDate(audit.approved_at)} · 方案 v${audit.version} · Skill ${audit.skills.join("、") || "关闭"}`;
    renderTable("run-trace-table", ["轮次", "工具", "结果", "耗时（ms）"], audit.trace.map(item =>
      [item.round, item.tool, item.error || "通过", item.duration_ms]));
  }
}

function describeRun(run) {
  const plan = run.plan;
  return [
    run.dataset_name || plan.dataset_id,
    plan.target_column,
    plan.models.map(showModel).join(" / "),
    plan.metric,
  ].filter(Boolean).join(" · ");
}

function runOptionText(run) {
  const round = run.plan.iteration ? ` · 第 ${run.plan.iteration.number} 轮` : "";
  return localDate(run.created_at) + " · " + (runLabels[run.status] || run.status) + round + " · " + describeRun(run);
}

async function loadRuns(selected = activeRun) {
  try {
    const result = await api("/api/runs");
    const options = result.runs.map(row => {
      const option = new Option(runOptionText(row), row.run_id);
      option.title = row.run_id;
      return option;
    });
    byId("run-selector").replaceChildren(new Option("选择已有实验", ""), ...options);
    byId("run-selector").value = selected || "";
  } catch (error) { message("run-message", error.message, true); }
}

function selectRun(id) {
  shownRun = null;
  activeRun = id || null;
  clearTimeout(pollTimer);
  const sequence = ++runSequence;
  byId("result-panel").hidden = true;
  byId("iteration-panel").hidden = true;
  message("iteration-message", "");
  byId("run-detail").hidden = !activeRun;
  message("run-message", "");
  message("tracking-message", "");
  showTracking(null);
  if (activeRun) refreshRun(activeRun, sequence);
}

async function refreshRun(id, sequence) {
  try {
    const [run, data] = await Promise.all([api("/api/runs/" + id), api("/api/runs/" + id + "/trials")]);
    if (sequence !== runSequence) return;
    shownRun = run;
    const live = ["QUEUED", "RUNNING", "CANCELLING"].includes(run.status);
    const option = Array.from(byId("run-selector").options).find(item => item.value === run.run_id);
    if (option) option.textContent = runOptionText(run);
    byId("run-title").textContent = id;
    showRunContext(run);
    const changes = changedSearchRanges(run.plan);
    byId("run-space-panel").hidden = !changes.length;
    if (changes.length) renderTable("run-space-table", ["模型", "超参数", "默认范围", "审批范围"], changes.map(range => [
      showModel(range.model), range.parameter, searchRangeText(range.original, range.original.log),
      searchRangeText(range.requested, range.original.log),
    ]));
    showIteration(run.iteration);
    byId("run-context").textContent = describeRun(run);
    byId("run-status").textContent = (runLabels[run.status] || run.status) + " · " +
      run.finished_trials + " / " + run.total_trials + " Trial";
    const progress = byId("trial-progress");
    progress.max = run.total_trials;
    progress.value = run.finished_trials;
    byId("cancel-button").hidden = !["QUEUED", "RUNNING"].includes(run.status);
    renderTable("trials-table", ["Trial", "模型", "状态", "验证分数", "训练（秒）", "Worker"], data.trials.map(row => {
      const cloud = row.cloud_fit || run.cloud_trial_workers?.[row.worker_id] || run.cloud_worker;
      return [row.number, showModel(row.model_name), trialLabels[row.state] || row.state, showScore(row.value), showScore(row.fit_seconds),
        row.worker_id ? (cloud ? workerLocation(cloud) : row.worker_id.slice(-8)) : "—"];
    }));
    message("run-message", run.error?.message || "", Boolean(run.error));
    if (live) pollTimer = setTimeout(() => refreshRun(id, sequence), 1500);
    if (run.status === "COMPLETED") {
      showTracking(run.tracking);
      const report = await api("/api/runs/" + id + "/report");
      if (sequence === runSequence) showReport(report);
    }
  } catch (error) {
    if (sequence === runSequence) message("run-message", error.message, true);
  }
}

function showIteration(iteration) {
  byId("iteration-panel").hidden = !iteration;
  if (!iteration) return;
  const {number, latest_round, limit, final_run_id, final_evaluation} = iteration;
  const outcome = final_evaluation ? `最终配置来自第 ${final_evaluation.round} 轮，独立测试已完成。`
    : final_run_id ? "最终配置已锁定，可重试完成评估。"
      : `系列最新第 ${latest_round} 轮，最多 ${limit} 轮。独立测试在结束迭代后进行。`;
  byId("iteration-summary").textContent = `当前第 ${number} 轮。${outcome}`;
  byId("continue-round").hidden = !iteration.can_continue || !llmConfigured;
  byId("finalize-series").hidden = !iteration.can_finalize;
  byId("show-final-run").hidden = !final_evaluation || final_run_id === activeRun;
  if (iteration.can_continue && !llmConfigured) message("iteration-message", "继续规划需要配置商用模型 API。");
}

byId("continue-round").addEventListener("click", event => perform(event.currentTarget, "iteration-message", async () => {
  const run = shownRun;
  if (!run?.iteration?.can_continue) return;
  operatorHeaders();
  byId("plan-task").value = run.plan.task_type;
  byId("agent-mode").value = "qwen";
  byId("manual-approval").checked = true;
  if (run.plan.cloud_target && !byId("execution-location").options[1].disabled) {
    byId("execution-location").value = "cloud";
    byId("cloud-worker-count-option").hidden = false;
    const counts = byId("cloud-worker-count");
    const previous = run.plan.cloud_workers || 1;
    if (previous <= cloudWorkerLimit) {
      if (!Array.from(counts.options).some(option => Number(option.value) === previous)) {
        counts.add(new Option(`${previous} 个（沿用上轮）`, String(previous)));
      }
      counts.value = String(previous);
    }
  }
  syncSkillsToggle();
  await showDataset(run.plan.dataset_id);
  if (selectedId !== run.plan.dataset_id || selectedTarget !== run.plan.target_column) {
    throw new Error("请先恢复原目标列，再根据该轮结果继续。");
  }
  setFollowup(run);
  const input = byId("task-message");
  input.value = "";
  message("plan-message", "请说明想怎么调整，或让 Agent 根据验证结果建议下一步。");
  input.focus();
}));

byId("finalize-series").addEventListener("click", event => perform(event.currentTarget, "iteration-message", async () => {
  const run = shownRun;
  if (!run?.iteration?.can_finalize) return;
  if (!run.iteration.final_run_id && !window.confirm("锁定全系列验证得分最佳的配置，进行独立测试。评估开始后本系列不能继续调参。确定结束？")) return;
  message("iteration-message", "正在评估最终配置…");
  const result = await api(`/api/runs/${run.run_id}/final-evaluation`, {method: "POST", headers: operatorHeaders()});
  await loadRuns(result.run_id);
  selectRun(result.run_id);
}));

byId("show-final-run").addEventListener("click", async () => {
  const id = shownRun?.iteration?.final_run_id;
  if (!id) return;
  await loadRuns(id);
  selectRun(id);
});

function showReport(payload) {
  const result = payload.summary;
  byId("result-panel").hidden = false;
  const stopped = result.early_stopped_models || [];
  const reason = result.completion_reason === "EARLY_STOPPING"
    ? `连续无改善，已提前结束搜索（完成 ${result.finished_trials} / ${result.trial_budget} 个 Trial）。`
    : "";
  byId("report-conclusion").textContent = [reason, stopped.length ? `触发早停的模型：${stopped.map(showModel).join("、")}。` : "", result.conclusion].filter(Boolean).join(" ");
  const summary = [showModel(result.model), `${metricLabels[result.metric] || result.metric}（${result.direction === "minimize" ? "↓" : "↑"}）`, showScore(result.validation_score)];
  const titles = ["入选模型", "指标", "最优验证分数"];
  if (result.final_evaluation) { titles.push("最终测试分数"); summary.push(showScore(result.final_evaluation.score)); }
  if (!result.iteration) {
    titles.push("默认测试分数", "优化后测试分数");
    summary.push(showScore(result.default_test_score), showScore(result.optimized_test_score));
  }
  renderTable("results-table", titles, [summary]);
  renderTable("compare-table", ["候选模型", "成功 Trial", "最优验证分数"], result.model_comparison.map(model =>
    [showModel(model.model), model.completed_trials, showScore(model.best_validation_score)]));
  renderTable("params-table", ["参数", "取值"], Object.entries(result.best_parameters));
  const selection = result.feature_selection;
  byId("selected-features-panel").hidden = !selection;
  if (selection) {
    byId("selected-features-title").textContent = `保留的特征 · ${selection.features.length} / ${selection.input_count}`;
    byId("selected-features").textContent = selection.features.join("、");
  }
  byId("agent-analysis").textContent = payload.analysis ? payload.analysis.text : "";
}

byId("run-selector").addEventListener("change", event => selectRun(event.currentTarget.value));
byId("refresh-runs").addEventListener("click", async () => {
  await loadRuns();
  if (activeRun) selectRun(activeRun);
});
byId("cancel-button").addEventListener("click", event => perform(event.currentTarget, "run-message", async () => {
  const id = activeRun;
  await api("/api/runs/" + id + "/cancel", {method: "POST", headers: operatorHeaders()});
  if (activeRun === id) selectRun(id);
}));
byId("analyze-button").addEventListener("click", event => perform(event.currentTarget, "report-message", async () => {
  const id = activeRun;
  message("report-message", "模型正在解读结果…");
  const report = await api("/api/runs/" + id + "/report", {method: "POST", headers: operatorHeaders()});
  if (activeRun === id) {
    showReport(report);
    message("report-message", "");
  }
}));
api("/api/experiments/capabilities").then(flags => {
  llmConfigured = flags.qwen_configured;
  if (shownRun) showIteration(shownRun.iteration);
  const label = byId("agent-mode").options[0];
  const cloudOption = byId("execution-location").options[1];
  byId("iteration-help").textContent += ` 自然语言模式下，每次生成方案最多请求 LLM ${flags.planning_model_call_limit} 次。`;
  if (flags.cloud_target) {
    cloudOption.disabled = false;
    cloudOption.textContent = `${flags.cloud_target.label} · 实例 ${flags.cloud_target.instance_id}`;
    cloudWorkerLimit = flags.cloud_worker_limit || 1;
    cloudMemoryMib = flags.cloud_memory_mib;
    const options = Array.from(byId("cloud-worker-count").options);
    for (const option of options) option.disabled = Number(option.value) > cloudWorkerLimit;
    byId("cloud-worker-count").value = options.filter(option => !option.disabled && Number(option.value) <= 4).at(-1).value;
    if (cloudMemoryMib) byId("cloud-worker-help").textContent += ` 实例内存配额 ${showMemory(cloudMemoryMib)}。`;
  }
  label.textContent = (flags.llm_model || "商用模型 API") + " · 自然语言";
  byId("analyze-button").disabled = !flags.qwen_configured;
  trackingEnabled = flags.tracking_enabled;
  byId("track-button").hidden = !trackingEnabled;
  if (!trackingEnabled) byId("tracking-help").textContent = "MLflow 尚未启用。可按项目说明开启本地追踪。";
  byId("approval-limit").textContent = `关闭后，至多 ${flags.automatic_max_trials} 个 Trial 的低风险本地 CPU 方案自动提交。`;
  if (!flags.matpool_enabled) {
    byId("matpool-discover").disabled = true;
    byId("ssh-discover").disabled = true;
    byId("market-refresh").disabled = true;
    message("market-status", "尚未连接矩池云。请确认客户端的只读 MCP 已开启。");
    message("matpool-message", "尚未启用。可在矩池云客户端开启只读 MCP 后连接。");
  }
  if (!flags.qwen_configured) {
    byId("agent-mode").value = "scripted";
    byId("task-message").value = demoText;
    message("plan-message", "未配置模型 API Key。可用离线 Iris 演示验证流程。");
  }
  syncSkillsToggle();
}).catch(error => message("plan-message", error.message, true));
loadRuns();
loadRuntime();
setInterval(loadRuntime, 6000);

function showTracking(receipt) {
  const link = byId("tracking-link");
  link.hidden = !receipt?.url;
  if (receipt?.url) link.href = receipt.url;
  else link.removeAttribute("href");
  if (receipt) message("tracking-message", `已同步 · ${receipt.mlflow_run_id}`);
}

byId("track-button").addEventListener("click", event => perform(event.currentTarget, "tracking-message", async () => {
  const id = activeRun;
  message("tracking-message", "正在同步实验、Trial 与模型文件…");
  const result = await api(`/api/runs/${id}/tracking`, {method: "POST", headers: operatorHeaders()});
  if (id === activeRun) showTracking(result);
}));

let resourceTools = [];
let resourceInputs = [];
const resourceNames = {rental_list_pools: "查询主机市场", domain_list: "查看可用区域", instance_list: "查看我的实例",
  rental_list_images: "查看镜像列表", rental_get_image_config: "查看镜像配置"};

function showResourceTool() {
  const tool = resourceTools.find(item => item.name === byId("matpool-tool").value);
  if (!tool) return;
  byId("matpool-description").textContent = tool.description || "使用该工具查询资源。";
  const fields = byId("matpool-fields");
  fields.replaceChildren();
  resourceInputs = [];
  for (const [name, definition] of Object.entries(tool.schema.properties || {})) {
    const label = document.createElement("label");
    label.textContent = definition.title || name;
    const category = name === "category" && definition.type === "integer" && ["rental_list_pools", "rental_list_images"].includes(tool.name);
    const input = document.createElement(category || definition.enum || definition.type === "boolean" ? "select" : "input");
    input.required = (tool.schema.required || []).includes(name);
    const options = category ? [0, 1] : definition.enum || (definition.type === "boolean" ? [true, false] : null);
    if (options) input.replaceChildren(new Option("请选择", ""), ...options.map(value =>
      new Option(category ? (value === 0 ? "GPU" : "CPU") : String(value), JSON.stringify(value))));
    else if (["integer", "number"].includes(definition.type)) {
      input.type = "number";
      input.step = definition.type === "integer" ? "1" : "any";
    } else if (definition.type !== "string") input.placeholder = "JSON 值";
    label.append(input);
    fields.append(label);
    resourceInputs.push({name, input, plain: !options && definition.type === "string"});
  }
}

byId("matpool-discover").addEventListener("click", event => perform(event.currentTarget, "matpool-message", async () => {
  byId("matpool-form").hidden = true;
  byId("matpool-output").hidden = true;
  message("matpool-message", "正在发现只读资源查询工具…");
  const payload = await api("/api/matpool/tools", {headers: operatorHeaders()});
  resourceTools = payload.tools.filter(tool => tool.name !== "rental_list_pools");
  byId("matpool-tool").replaceChildren(...resourceTools.map(tool => new Option(resourceNames[tool.name] || tool.name, tool.name)));
  byId("matpool-form").hidden = !resourceTools.length;
  message("matpool-message", resourceTools.length ? `已连接 · ${resourceTools.length} 个只读查询工具`
    : "MCP 已连接，当前未发现可调用的资源查询工具。可按项目说明核对工具名称和权限。");
  showResourceTool();
}));
byId("matpool-tool").addEventListener("change", () => {
  byId("matpool-output").hidden = true;
  showResourceTool();
});
byId("matpool-form").addEventListener("submit", event => {
  event.preventDefault();
  perform(byId("matpool-query"), "matpool-message", async () => {
    const tool = byId("matpool-tool").value;
    const args = Object.fromEntries(resourceInputs.filter(({input}) => input.value !== "").map(({name, input, plain}) => {
      try { return [name, plain ? input.value : JSON.parse(input.value)]; }
      catch { throw new Error(`「${name}」的格式无法读取。`); }
    }));
    const output = byId("matpool-output");
    output.hidden = true;
    message("matpool-message", "正在查询资源…");
    const result = await api("/api/matpool/query", {method: "POST", headers: operatorHeaders(), body: JSON.stringify({tool, arguments: args})});
    if (tool !== byId("matpool-tool").value) return;
    if (Array.isArray(result.data?.pools)) {
      const regions = Object.fromEntries((result.data.domainInfos || []).map(item => [item.domain, item.displayName]));
      const wrap = document.createElement("div"), table = document.createElement("table");
      wrap.className = "table-wrap";
      table.id = "matpool-pools";
      wrap.append(table);
      output.replaceChildren(wrap);
      renderTable(table.id, ["区域", "型号", "可用数"], result.data.pools.map(pool => [
        regions[pool.domain] || pool.domain, pool.gpu_model || "—", pool.max_available_units,
      ]));
    } else {
      const content = document.createElement("pre");
      content.textContent = result.data ? JSON.stringify(result.data, null, 2) : result.text.join("\n");
      output.replaceChildren(content);
    }
    output.hidden = false;
    message("matpool-message", "资源查询完成。");
  });
});

let marketOffers = [];
let marketObserved = null;
let marketRequest = 0;
const marketMoney = new Intl.NumberFormat("zh-CN", {style: "currency", currency: "CNY"});
const marketSize = value => value > 0 ? `${Math.round(value / 1024)} GB` : "—";

function filterOptions(id, values, placeholder) {
  const select = byId(id), previous = select.value;
  select.replaceChildren(new Option(placeholder, ""), ...[...new Set(values)].sort((a, b) =>
    a.localeCompare(b, "zh-CN", {numeric: true})).map(value => new Option(value, value)));
  select.value = [...select.options].some(option => option.value === previous) ? previous : "";
}

function renderMarket() {
  const region = byId("market-region").value, model = byId("market-model").value;
  const visible = marketOffers.filter(offer => (!region || offer.region === region) && (!model || offer.model === model)
    && (!byId("market-in-stock").checked || offer.available > 0));
  const ordered = [...visible].sort((a, b) => Number(b.available > 0) - Number(a.available > 0)
    || (a.hourly_price_cny ?? Infinity) - (b.hourly_price_cny ?? Infinity));
  byId("market-results").replaceChildren(...ordered.map(offer => {
    const card = document.createElement("article");
    card.className = "market-offer";
    card.dataset.soldOut = String(offer.available === 0);
    const facts = [[offer.model, offer.region],
      [offer.vram_mb ? marketSize(offer.vram_mb) : marketSize(offer.ram_mb), offer.vram_mb ? "显存" : "内存"],
      [offer.vram_mb ? marketSize(offer.ram_mb) : (offer.disk_gb ? offer.disk_gb + " GB" : "—"), offer.vram_mb ? "内存" : "存储"],
      [offer.hourly_price_cny == null ? "—" : marketMoney.format(offer.hourly_price_cny) + "/小时", "标准报价"],
      [offer.available == null ? "库存未知" : offer.available > 0 ? `${offer.available} 个单位可用` : "售罄", "库存"]];
    for (const [value, label] of facts) {
      const field = document.createElement("div"), strong = document.createElement("strong"), hint = document.createElement("small");
      strong.textContent = value;
      hint.textContent = label;
      if (label === "标准报价") strong.className = "market-price";
      field.append(strong, hint);
      card.append(field);
    }
    return card;
  }));
  if (marketObserved) message("market-status", `${visible.length} 项 · ${localDate(marketObserved)} 更新`);
}

async function loadMarket() {
  const sequence = ++marketRequest;
  const button = byId("market-refresh");
  button.disabled = true;
  marketOffers = [];
  marketObserved = null;
  renderMarket();
  message("market-status", "正在读取矩池云库存…");
  try {
    const data = await api("/api/matpool/market?category=" + byId("market-category").value, {headers: operatorHeaders()});
    if (sequence !== marketRequest) return;
    marketOffers = data.offers;
    marketObserved = data.observed_at;
    filterOptions("market-region", marketOffers.map(offer => offer.region), "全部区域");
    filterOptions("market-model", marketOffers.map(offer => offer.model), "全部型号");
    renderMarket();
  } catch (error) {
    if (sequence === marketRequest) message("market-status", error.message, true);
  } finally {
    if (sequence === marketRequest) button.disabled = false;
  }
}

byId("market-refresh").addEventListener("click", loadMarket);
byId("market-category").addEventListener("change", () => {
  if (byId("operator-token").value.trim()) loadMarket();
});
for (const id of ["market-region", "market-model", "market-in-stock"]) byId(id).addEventListener("change", renderMarket);

let sshInstances = [];
let expectedSshFingerprint = null;

function showSshInstance() {
  expectedSshFingerprint = null;
  byId("ssh-trust").hidden = true;
  byId("ssh-fingerprint").value = "";
  const selected = sshInstances.find(item => String(item.instance_id) === byId("ssh-instance").value);
  const ssh = selected?.ssh;
  message("ssh-address", ssh ? `SSH · ${ssh.username ? ssh.username + "@" : ""}${ssh.host}:${ssh.port}` : "");
}

byId("ssh-instance").addEventListener("change", () => {
  showSshInstance();
  message("ssh-message", "");
});

byId("ssh-discover").addEventListener("click", event => perform(event.currentTarget, "ssh-message", async () => {
  byId("ssh-instance").hidden = true;
  byId("ssh-check").hidden = true;
  sshInstances = [];
  showSshInstance();
  message("ssh-message", "正在查询已租实例…");
  const result = await api("/api/matpool/ssh/instances", {headers: operatorHeaders()});
  sshInstances = result.instances;
  byId("ssh-instance").replaceChildren(...sshInstances.map(item =>
    new Option(item.name ? `${item.name} · ${item.instance_id}` : `实例 ${item.instance_id}`, item.instance_id)));
  byId("ssh-instance").hidden = !sshInstances.length;
  byId("ssh-check").hidden = !sshInstances.length || !result.can_check;
  showSshInstance();
  message("ssh-message", !sshInstances.length ? "当前账号没有运行中的实例。"
    : result.can_check ? "请选择实例并验证 SSH。" : "已读取实例。矩池云客户端尚未开放 SSH 终端工具。");
}));

byId("ssh-check").addEventListener("click", event => perform(event.currentTarget, "ssh-message", async () => {
  const selected = byId("ssh-instance").value;
  if (!selected) return;
  const fingerprint = byId("ssh-fingerprint").value.trim();
  if (expectedSshFingerprint && fingerprint !== expectedSshFingerprint) {
    throw new Error("请先在矩池云客户端核对主机密钥，再输入与提示一致的指纹。");
  }
  message("ssh-message", "正在验证 SSH 登录…");
  const result = await api("/api/matpool/ssh/check", {
    method: "POST", headers: operatorHeaders(), body: JSON.stringify({
      instance_id: Number(selected), ...(fingerprint ? {trusted_fingerprint: fingerprint} : {}),
    }),
  });
  if (selected !== byId("ssh-instance").value) return;
  if (result.status === "trust_required") {
    expectedSshFingerprint = result.fingerprint;
    byId("ssh-trust").hidden = false;
    message("ssh-message", `首次连接，请在矩池云客户端核对指纹 ${result.fingerprint}。`);
    byId("ssh-fingerprint").focus();
    return;
  }
  showSshInstance();
  message("ssh-message", "SSH 验证通过，测试会话已关闭。");
}));

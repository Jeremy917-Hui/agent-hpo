"use strict";

let approval = null;
let activeRun = null;
let selectedTarget = null;
let pollTimer = null;
let runSequence = 0;
const demoText = "对该数据集的 target 做分类，对比逻辑回归和随机森林，总共 8 个 Trial，以 f1_macro 为指标。";
const modelNames = {LogisticRegression: "逻辑回归", RandomForestClassifier: "随机森林"};
const runLabels = {QUEUED: "排队中", RUNNING: "训练中", CANCELLING: "正在取消", COMPLETED: "已完成", FAILED: "失败", CANCELLED: "已取消"};
const trialLabels = {WAITING: "等待", RUNNING: "运行", COMPLETE: "成功", FAIL: "失败", PRUNED: "已剪枝"};
const showScore = value => value == null ? "—" : Number(value).toFixed(4);
const showModel = value => modelNames[value] || value || "—";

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

function showPlan(result) {
  approval = null;
  byId("approval-panel").hidden = true;
  message("plan-message", result.message, result.status === "ERROR");
  renderTable("trace-table", ["轮次", "工具", "结果", "耗时（ms）"], result.trace
    .filter(item => item.event === "tool_result")
    .map(item => [item.round, item.tool_name, item.result.ok ? "成功" : item.result.error.code, item.duration_ms]));
  byId("trace-panel").hidden = !result.tool_calls;
  if (!result.approval || !result.plan) return;
  const plan = result.plan.run_plan;
  approval = {...result.approval, datasetId: plan.dataset_id, target: plan.target_column, key: crypto.randomUUID()};
  renderTable("plan-table", ["设置", "值"], [
    ["数据集", plan.dataset_id], ["目标列", plan.target_column], ["候选模型", plan.models.map(showModel).join("、")],
    ["优化指标", plan.metric], ["Trial 总预算", plan.total_trials],
    ["随机种子", plan.execution.random_seed], ["搜索时限", plan.timeout_seconds + " 秒"],
    ["训练 / 验证 / 测试", [1 - plan.execution.validation_fraction - plan.execution.test_fraction,
      plan.execution.validation_fraction, plan.execution.test_fraction].map(x => (x * 100).toFixed(0) + "%").join(" / ")],
  ]);
  const fixed = Object.entries(plan.fixed_parameters).flatMap(([model, options]) =>
    Object.entries(options).map(([key, value]) => [showModel(model), key, value]));
  renderTable("fixed-table", ["模型", "固定参数", "审批值"], fixed);
  byId("fixed-table").hidden = !fixed.length;
  const spaces = Object.entries(plan.model_specs).flatMap(([model, spec]) =>
    Object.entries(spec.parameter_space).map(([key, value]) => [
      showModel(model), key, value.kind === "categorical"
        ? value.choices.map(item => item === null ? "None" : item).join("、")
        : value.low + " – " + value.high + (value.log ? "（对数）" : ""),
    ]));
  renderTable("space-table", ["模型", "超参数", "搜索范围"], spaces);
  byId("approval-panel").hidden = false;
}

document.addEventListener("hpo-dataset-selected", event => {
  selectedTarget = event.detail.target;
  if (approval && (approval.datasetId !== event.detail.id || approval.target !== selectedTarget)) {
    approval = null;
    byId("approval-panel").hidden = true;
    message("plan-message", "数据集或目标列已变化，请重新生成方案。");
  }
});

byId("demo-data").addEventListener("click", event => perform(event.currentTarget, "plan-message", async () => {
  message("plan-message", "正在导入 Iris…");
  const result = await api("/api/experiments/demo-dataset", {method: "POST", headers: operatorHeaders()});
  await loadDatasets();
  await showDataset(result.dataset_id);
  byId("agent-mode").value = "scripted";
  byId("task-message").value = demoText;
  message("plan-message", "Iris 已导入并选择目标列。可以生成离线演示方案。");
}));

byId("agent-mode").addEventListener("change", event => {
  if (event.currentTarget.value === "scripted") byId("task-message").value = demoText;
});

byId("plan-form").addEventListener("submit", event => {
  event.preventDefault();
  perform(byId("plan-button"), "plan-message", async () => {
    if (!selectedId) throw new Error("请先选择数据集并保存目标列。");
    const draftDataset = selectedId, draftTarget = selectedTarget;
    approval = null;
    byId("approval-panel").hidden = true;
    byId("trace-panel").hidden = true;
    message("plan-message", "生成方案中…");
    const result = await api("/api/experiments/plans", {
      method: "POST", headers: operatorHeaders(), body: JSON.stringify({
        dataset_id: draftDataset, mode: byId("agent-mode").value, message: byId("task-message").value.trim(),
      }),
    });
    if (draftDataset !== selectedId || draftTarget !== selectedTarget) throw new Error("当前数据集已经切换，请重新生成方案。");
    showPlan(result);
  });
});

byId("approve-button").addEventListener("click", event => perform(event.currentTarget, "plan-message", async () => {
  if (!approval) return;
  const {plan_id, version, plan_hash, key} = approval;
  const result = await api("/api/experiments/plans/" + plan_id + "/approve", {
    method: "POST", headers: operatorHeaders({"Idempotency-Key": key}),
    body: JSON.stringify({version, plan_hash}),
  });
  if (result.worker_start_pending) {
    message("plan-message", "Run 已创建，Worker 尚未启动。可再次点击，用同一请求键重试。", true);
  } else {
    approval = null;
    byId("approval-panel").hidden = true;
    message("plan-message", "已提交 " + result.run_id);
  }
  await loadRuns(result.run_id);
  selectRun(result.run_id);
}));

async function loadRuns(selected = activeRun) {
  try {
    const result = await api("/api/runs");
    byId("run-selector").replaceChildren(new Option("选择已有 Run", ""),
      ...result.runs.map(row => new Option((runLabels[row.status] || row.status) + " · " + row.run_id, row.run_id)));
    byId("run-selector").value = selected || "";
  } catch (error) { message("run-message", error.message, true); }
}

function selectRun(id) {
  activeRun = id || null;
  clearTimeout(pollTimer);
  const sequence = ++runSequence;
  byId("result-panel").hidden = true;
  byId("run-detail").hidden = !activeRun;
  message("run-message", "");
  if (activeRun) refreshRun(activeRun, sequence);
}

async function refreshRun(id, sequence) {
  try {
    const [run, data] = await Promise.all([api("/api/runs/" + id), api("/api/runs/" + id + "/trials")]);
    if (sequence !== runSequence) return;
    const live = ["QUEUED", "RUNNING", "CANCELLING"].includes(run.status);
    byId("run-title").textContent = id;
    byId("run-status").textContent = (runLabels[run.status] || run.status) + " · " +
      run.finished_trials + " / " + run.total_trials + " Trial";
    const progress = byId("trial-progress");
    progress.max = run.total_trials;
    progress.value = run.finished_trials;
    byId("cancel-button").hidden = !["QUEUED", "RUNNING"].includes(run.status);
    renderTable("trials-table", ["Trial", "模型", "状态", "验证分数", "训练（秒）"], data.trials.map(row =>
      [row.number, showModel(row.model_name), trialLabels[row.state] || row.state, showScore(row.value), showScore(row.fit_seconds)]));
    message("run-message", run.error?.message || "", Boolean(run.error));
    if (live) pollTimer = setTimeout(() => refreshRun(id, sequence), 1500);
    if (run.status === "COMPLETED") {
      const report = await api("/api/runs/" + id + "/report");
      if (sequence === runSequence) showReport(report);
    }
  } catch (error) {
    if (sequence === runSequence) message("run-message", error.message, true);
  }
}

function showReport(payload) {
  const result = payload.summary;
  byId("result-panel").hidden = false;
  byId("report-conclusion").textContent = result.conclusion;
  renderTable("results-table", ["入选模型", "指标", "最优验证分数", "默认测试分数", "优化后测试分数"], [[
    showModel(result.model), result.metric, showScore(result.validation_score),
    showScore(result.default_test_score), showScore(result.optimized_test_score),
  ]]);
  renderTable("compare-table", ["候选模型", "成功 Trial", "最优验证分数"], result.model_comparison.map(model =>
    [showModel(model.model), model.completed_trials, showScore(model.best_validation_score)]));
  renderTable("params-table", ["参数", "取值"], Object.entries(result.best_parameters));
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
  message("report-message", "Qwen 正在解读结果…");
  const report = await api("/api/runs/" + id + "/report", {method: "POST", headers: operatorHeaders()});
  if (activeRun === id) {
    showReport(report);
    message("report-message", "");
  }
}));
api("/api/experiments/capabilities").then(flags => {
  byId("analyze-button").disabled = !flags.qwen_configured;
  if (!flags.qwen_configured) {
    byId("agent-mode").value = "scripted";
    byId("task-message").value = demoText;
    message("plan-message", "未配置 Qwen API Key。可用离线 Iris 演示验证流程。");
  }
}).catch(error => message("plan-message", error.message, true));
loadRuns();

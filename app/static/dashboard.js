"use strict";
async function loadHealth() {
  const node = document.getElementById("health");
  try {
    const response = await fetch("/health");
    const data = await response.json();
    if (!response.ok) throw new Error("磁盘空间检查未通过");
    node.textContent = `后端在线 · Local Mode · 可用磁盘 ${data.free_disk_gib} GiB`;
  } catch (error) { node.textContent = `后端状态异常：${error.message}`; node.classList.add("error"); }
}
loadHealth();

let selectedId = null;
let loadingDetail = 0;
let selectedDataset = null;
const byId = (id) => document.getElementById(id);

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : "请求校验失败，请检查输入。");
    error.code = data.error?.code;
    throw error;
  }
  return data;
}

function message(id, text, error = false) {
  byId(id).textContent = text;
  byId(id).classList.toggle("error", error);
}

function renderTable(id, headers, rows) {
  const table = byId(id);
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  for (const label of headers) { const cell = document.createElement("th"); cell.textContent = label; head.append(cell); }
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) { const td = tr.insertCell(); td.textContent = value === null ? "∅" : String(value); }
  }
}

function showTargetReadiness(data) {
  const task = byId("plan-task").value;
  const issue = data[task + "_issue"];
  const okay = {classification: "目标列通过分类检查。", regression: "目标列通过回归检查。",
    clustering: "聚类的已保存标签仅用于外部评价。", dimensionality_reduction: "降维不会使用已保存的目标列。"};
  message("target-readiness", issue?.message || okay[task] || "目标列要求将在识别任务后检查。", Boolean(issue));
  const candidates = issue?.details?.candidates || [];
  byId("target-candidates").textContent = candidates.length
    ? `这些列的唯一值数量符合初步条件，请按预测目标核实：${candidates.map(item => `${item.column}（${item.unique_count} 个值）`).join("、")}` : "";
  document.dispatchEvent(new CustomEvent("hpo-dataset-selected", {
    detail: {id: data.dataset_id, target: data.target_column, issue},
  }));
}

byId("plan-task").addEventListener("change", () => {
  if (selectedDataset) showTargetReadiness(selectedDataset);
});

function renderDetail(data) {
  selectedId = data.dataset_id;
  selectedDataset = data;
  showTargetReadiness(data);
  byId("empty-state").hidden = true;
  byId("detail-content").hidden = false;
  byId("dataset-name").textContent = data.original_filename;
  byId("dataset-id").textContent = data.dataset_id;
  const delimiter = {",": "逗号", ";": "分号", "\t": "制表符", "|": "竖线"}[data.delimiter || ","];
  byId("dataset-stats").textContent = `${data.row_count} 行 · ${data.column_count} 列 · ${delimiter}分隔 · ${data.duplicate_rows} 条重复记录 · ${(data.size_bytes / 1024).toFixed(1)} KiB`;
  byId("task-hint").textContent = data.task_hint;
  const select = byId("target-column");
  select.replaceChildren(new Option("不选择目标列", ""));
  for (const column of data.columns) {
    const distinct = `${column.unique_count_is_lower_bound ? "≥" : ""}${column.unique_count} 个值`;
    const type = column.dtype === "numeric" ? "数值" : "文本";
    select.add(new Option(`${column.name} · ${type} · ${distinct}`, column.name));
  }
  select.value = data.target_column || "";
  renderTable("columns-table", ["列名", "推断类型", "缺失数量", "缺失比例", "非缺失唯一值"], data.columns.map(c => [c.name, c.dtype, c.missing_count, `${(c.missing_ratio * 100).toFixed(2)}%`, `${c.unique_count_is_lower_bound ? "≥" : ""}${c.unique_count}`]));
  renderTable("preview-table", data.columns.map(c => c.name), data.preview);
  byId("dataset-summary").textContent = JSON.stringify({encoding: data.encoding, sha256: data.sha256, missing_tokens: data.missing_tokens, target_summary: data.target_summary, numeric_columns: data.columns.filter(c => c.numeric_statistics).map(c => ({name: c.name, ...c.numeric_statistics}))}, null, 2);
  for (const node of byId("dataset-list").children) node.classList.toggle("active", node.dataset.id === selectedId);
}

async function showDataset(id) {
  const sequence = ++loadingDetail;
  message("target-message", "");
  try {
    const data = await api(`/api/datasets/${encodeURIComponent(id)}`);
    if (sequence === loadingDetail) renderDetail(data);
  } catch (error) { message("upload-message", error.message, true); }
}

async function loadDatasets() {
  try {
    const data = await api("/api/datasets");
    const list = byId("dataset-list");
    list.replaceChildren();
    if (!data.datasets.length) { list.textContent = "还没有数据集。"; return; }
    for (const dataset of data.datasets) {
      const button = document.createElement("button");
      button.type = "button"; button.className = "dataset"; button.dataset.id = dataset.dataset_id;
      button.textContent = `${dataset.original_filename} · ${dataset.row_count} 行 / ${dataset.column_count} 列`;
      button.classList.toggle("active", selectedId === dataset.dataset_id);
      button.addEventListener("click", () => showDataset(dataset.dataset_id)); list.append(button);
    }
  } catch (error) { byId("dataset-list").textContent = error.message; }
}

byId("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = byId("csv-file").files[0];
  if (!file) return;
  byId("upload-button").disabled = true;
  message("upload-message", "正在上传并检查，请稍候…");
  try {
    const query = new URLSearchParams({filename: file.name});
    const data = await api(`/api/datasets?${query}`, {method: "POST", headers: {"Content-Type": "text/csv"}, body: file});
    ++loadingDetail;
    renderDetail(data); await loadDatasets();
    message("upload-message", "上传成功。原始 CSV 和检查结果已保存在本机。");
    loadHealth();
  } catch (error) { message("upload-message", error.message, true); }
  finally { byId("upload-button").disabled = false; }
});

byId("target-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedId) return;
  const id = selectedId;
  const target = byId("target-column").value || null;
  byId("target-button").disabled = true;
  try {
    const data = await api(`/api/datasets/${id}/target`, {method: "PATCH", headers: {"Content-Type": "application/json"}, body: JSON.stringify({target_column: target})});
    if (selectedId === id) { renderDetail(data); message("target-message", "目标列已保存。"); }
  } catch (error) { message("target-message", error.message, true); }
  finally { byId("target-button").disabled = false; }
});
loadDatasets();

const tasks = {classification: "分类", regression: "回归", clustering: "聚类", dimensionality_reduction: "降维"};
const metricLabels = {accuracy: "准确率", precision_macro: "宏平均精确率", recall_macro: "宏平均召回率",
  f1_macro: "宏平均 F1", roc_auc: "ROC-AUC", average_precision: "平均精确率", mae: "MAE", mse: "MSE",
  rmse: "RMSE", r2: "R²", mape: "MAPE", silhouette: "轮廓系数", calinski_harabasz: "Calinski–Harabasz",
  davies_bouldin: "Davies–Bouldin", ari: "ARI", nmi: "NMI", explained_variance_ratio: "解释方差比例",
  reconstruction_error: "重建误差", trustworthiness: "邻域保持程度"};
const parameterLabels = {C: "正则化强度倒数", max_iter: "最大迭代次数", class_weight: "类别权重", n_estimators: "树的数量", max_depth: "最大树深", min_samples_split: "拆分节点的最少样本", min_samples_leaf: "叶节点的最少样本", max_features: "每次分裂比较的特征数"};
const parameterValue = value => value === null ? "自动 / 不限" : String(value);
let registeredModels = [];

function parameterView(model) {
  if (byId("parameter-view").value === "raw") {
    const spec = document.createElement("pre");
    spec.textContent = JSON.stringify(model, null, 2);
    return spec;
  }
  const list = document.createElement("div");
  list.className = "parameter-list";
  for (const [key, value] of Object.entries(model.parameter_space)) {
    const parameter = document.createElement("div");
    parameter.className = "parameter";
    const label = document.createElement("strong"), info = document.createElement("small");
    label.textContent = parameterLabels[key] || key;
    const range = value.kind === "categorical" ? value.choices.map(parameterValue).join("、")
      : `${value.low} – ${value.high}${value.log ? "（对数采样）" : ""}`;
    const condition = Object.entries(value.active_when || {}).map(([parent, choices]) => `${parent} = ${choices.join(" 或 ")}`).join("，");
    info.textContent = `${key} · 默认 ${parameterValue(value.default)} · ${range}${condition ? " · 仅当 " + condition : ""}`;
    parameter.append(label, info);
    list.append(parameter);
  }
  return list;
}

function renderModels() {
  const list = byId("model-list");
  const expanded = new Set(Array.from(list.querySelectorAll("details[open]"), group => group.dataset.task));
  list.replaceChildren();
  const types = new Set([...Object.keys(tasks), ...registeredModels.map(model => model.task_type)]);
  for (const task of types) {
    const visible = registeredModels.filter(model => model.task_type === task);
    const group = document.createElement("details"), summary = document.createElement("summary");
    const content = document.createElement("div");
    group.dataset.task = task;
    group.open = expanded.has(task);
    group.className = "model-group";
    content.className = "model-grid";
    summary.textContent = `${tasks[task] || task} · ${visible.length} 个模型`;
    group.append(summary, content);
    group.addEventListener("toggle", updateModelToggle);
    if (!visible.length) content.textContent = "暂无可运行的模型。";
    for (const model of visible) {
      const card = document.createElement("article");
      card.className = "model-card";
      const name = document.createElement("h3");
      name.textContent = {LogisticRegression: "逻辑回归", RandomForestClassifier: "随机森林"}[model.model_name] || model.model_name;
      const description = document.createElement("p");
      description.textContent = {
        LogisticRegression: "适合做分类基线，便于比较特征与预测结果的关系。",
        RandomForestClassifier: "用多棵决策树投票，适合处理特征之间较复杂的关系。",
      }[model.model_name] || model.description;
      const metrics = document.createElement("p");
      metrics.className = "muted";
      metrics.textContent = model.supported_metrics.map(metric => metricLabels[metric] || metric).join(" · ");
      const tag = document.createElement("span");
      tag.className = "task-chip";
      tag.textContent = `${tasks[model.task_type] || model.task_type} · ${model.framework} · ${model.model_name}`;
      card.append(name, tag, description, metrics, parameterView(model));
      if (byId("parameter-view").value === "rendered") {
        const rules = document.createElement("p");
        rules.className = "muted";
        rules.textContent = [model.execution_requirements.maximum_rows ? `最多 ${model.execution_requirements.maximum_rows} 行` : "",
          ...(model.validation_rules || [])].filter(Boolean).join(" · ");
        if (rules.textContent) card.append(rules);
      }
      content.append(card);
    }
    list.append(group);
  }
  updateModelToggle();
}

function updateModelToggle() {
  const groups = [...byId("model-list").querySelectorAll(".model-group")];
  const toggle = byId("toggle-models");
  toggle.disabled = !groups.length;
  toggle.textContent = groups.length && groups.every(group => group.open) ? "收起全部模型" : "展开全部模型";
}

byId("toggle-models").addEventListener("click", () => {
  const groups = [...byId("model-list").querySelectorAll(".model-group")];
  const open = groups.some(group => !group.open);
  groups.forEach(group => { group.open = open; });
  updateModelToggle();
});

async function loadModels() {
  try {
    const data = await api("/api/models");
    registeredModels = data.models;
    byId("registry-summary").textContent = `与 MCP 共用模型注册表 · ${registeredModels.length} 个可运行模型`;
    renderModels();
  } catch (error) { byId("model-list").textContent = error.message; }
}
byId("parameter-view").addEventListener("change", renderModels);
loadModels();

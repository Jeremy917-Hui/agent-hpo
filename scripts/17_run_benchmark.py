"""Execute the frozen benchmark on isolated application and Optuna ledgers."""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import runpy
import shutil
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna

from app.agent.config import AgentSettings
from app.agent.contracts import PendingPlan, plan_hash
from app.agent.mcp_client import connect_mcp
from app.agent.qwen import QwenClient
from app.baseline import load_dataset, write_json
from app.cloud_worker import load_cloud_profile
from app.config import SOURCE_ROOT, Settings
from app.hpo import storage_url
from app.models.base import ExecutionConfig, TaskType
from app.orchestrator import Orchestrator
from app.runs import TERMINAL, RunPlan, build_plan
from app.worker import keep_queue_running

HERE = Path(__file__).resolve().parent
DATA = SOURCE_ROOT / "docs/evidence/benchmark-data-prepared-20261204.json"
UNSUPERVISED = SOURCE_ROOT / "docs/evidence/benchmark-unsupervised-data-20261204.json"
SCORERS = SOURCE_ROOT / "tmp/benchmark-scorers-20261204"
COMPUTE = SOURCE_ROOT / "tmp/benchmark-compute-20261204"
LLM_VERSION = "deepseek-v4.1-flash-1017"
FORMAL_TRIALS = 80
TIMEOUT = 14400
REPEATS = 3
WORKERS = 4
ACTOR = "user-approved-course-benchmark"
GROUPS = ("A", "B", "C", "D", "optuna")
LANES = {
    2155530: ("house-price", "porto-seguro-safe-driver-prediction", "santander-customer-satisfaction"),
    2155020: ("playground-series-s4e2", "playground-series-s4e4", "santander-customer-transaction-prediction"),
}
PILOTS = {
    2155530: ("spaceship-titanic", "porto-seguro-safe-driver-prediction"),
    2155020: ("santander-customer-transaction-prediction",),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def register(store, name, task):
    source = SOURCE_ROOT / task["agent_input"]["workspace_path"]
    digest = task["agent_input"]["sha256"]
    receipt_file = store.settings.project_root / f"dataset-{name}.json"
    if receipt_file.is_file():
        saved = read_json(receipt_file)
        if saved["sha256"] != digest:
            raise ValueError(f"{name}: registered fingerprint changed")
        return saved
    staged = store.settings.tmp_dir / f"{name}-{time.time_ns()}.csv"
    with source.open("rb") as input_file, staged.open("xb") as output_file:
        shutil.copyfileobj(input_file, output_file, 1024 * 1024)
    if fingerprint(staged) != digest:
        raise ValueError(f"{name}: source fingerprint changed")
    print("REGISTER", name, staged.stat().st_size, flush=True)
    record = store.accept(staged, name + ".csv", staged.stat().st_size, digest, ",",
                          split_column=task["split_column"], submission_id_column=task.get("submission_id_column"))
    if task.get("target_column"):
        store.select_target(record["dataset_id"], task["target_column"])
    receipt = {"id": record["dataset_id"], "sha256": digest, "target": task.get("target_column"),
               "task_type": task["task_type"]}
    write_json(receipt_file, receipt)
    return receipt


def assert_submission(submission, answer, task):
    id_column, target = task["submission_id_column"], task["target_column"]
    with submission.open(encoding="utf-8", newline="") as a, answer.open(encoding="utf-8", newline="") as b:
        predicted, actual = csv.DictReader(a), csv.DictReader(b)
        if predicted.fieldnames != [id_column, target] or actual.fieldnames != [id_column, target]:
            raise ValueError(f"{task['task']}: submission columns differ from expected")
        count, seen = 0, set()
        for p, y in zip(predicted, actual, strict=True):
            if None in p or p[id_column] != y[id_column] or p[id_column] in seen or not p[target]:
                raise ValueError("Invalid submission rows or order")
            count += 1
            seen.add(p[id_column])
            if task["metric"] != "accuracy":
                value = float(p[target])
                if not math.isfinite(value):
                    raise ValueError("Non-finite prediction")
                if task["metric"] in {"roc_auc", "normalized_gini"} and not 0 <= value <= 1:
                    raise ValueError("Invalid positive-class probability")
                if task["metric"] == "rmsle" and value < 0:
                    raise ValueError("Negative RMSLE prediction")
    if count != task["partition_counts"]["test"]:
        raise ValueError("Unexpected submission row count")
    return count


def official_score(name, task, submission, scoring_dir):
    answer = SOURCE_ROOT / task["scorer_only"]["workspace_path"]
    if fingerprint(answer) != task["scorer_only"]["sha256"]:
        raise ValueError("Scorer reference fingerprint changed")
    rows = assert_submission(submission, answer, task)
    source = read_json(SCORERS / "manifest.json")[name]
    evaluator = SOURCE_ROOT / source["path"]
    if fingerprint(evaluator) != source["sha256"]:
        raise ValueError("Official evaluator fingerprint changed")
    sys.path.insert(0, str(SCORERS / "python"))
    compatibility = None
    try:
        if name in {"spaceship-titanic", "house-price"}:
            with answer.open("rb") as reference, (scoring_dir / "answer.csv").open("xb") as copy:
                shutil.copyfileobj(reference, copy)
            script = evaluator.read_text(encoding="utf-8")
            if name == "spaceship-titanic":
                script = script.replace("from datasets import load_dataset\n", "")
                compatibility = "Omitted unused Hugging Face datasets import"
            module_path = scoring_dir / evaluator.name
            module_path.write_text(script, encoding="utf-8")
            namespace = {"__name__": "benchmark_evaluator", "__file__": str(module_path)}
            exec(compile(script, str(evaluator), "exec"), namespace)
            value = namespace["get_score"](str(submission.parent))
        else:
            old_argv = sys.argv
            try:
                sys.argv = [str(evaluator), "--path", str(scoring_dir.parent), "--name", scoring_dir.name,
                            "--answer_file", str(answer), "--predict_file", str(submission), "--value", task["target_column"]]
                runpy.run_path(str(evaluator), run_name="__main__")
            finally:
                sys.argv = old_argv
            value = float((scoring_dir / "result.txt").read_text(encoding="utf-8"))
    finally:
        sys.path.remove(str(SCORERS / "python"))
    if not math.isfinite(value):
        raise ValueError("Official evaluator returned a non-finite score")
    return {"official_score": float(value), "submission_rows": rows, "official_evaluator": source,
            "evaluator_compatibility": compatibility}


def candidate_models(task):
    if "models" in task:
        return tuple(task["models"])
    if task["task_type"] == "regression":
        return ("XGBRegressor", "LGBMRegressor", "HistGradientBoostingRegressor", "LinearRegression")
    return ("XGBClassifier", "LGBMClassifier", "HistGradientBoostingClassifier", "LogisticRegression")


async def request_plan(suite, store, name, task, dataset, group, seed, budget, memory):
    options = candidate_models(task)
    fixed = {model: {"n_components": task["fixed_components"]} for model in options} if "fixed_components" in task else {}
    base = ExecutionConfig(device="cpu", cpu_threads=1, memory_limit_mb=memory, random_seed=seed)
    if group == "optuna":
        plan = build_plan(store.settings, dataset["id"], models=(options[0],), total_trials=budget,
                          trials_per_model=budget, early_stopping_patience=None,
                          metric=task["metric"], timeout_seconds=TIMEOUT, execution=base)
        return plan, {"status": "BASELINE_READY", "total_tokens": 0, "planning_ms": 0}
    message = (
        f"为 {name} 制定 {task['task_type']} 实验，目标列为 {task.get('target_column')}，"
        f"优化指标为 {task['metric']}。模型只能从 {', '.join(options)} 中选 1 到 {len(options)} 个。"
        f"方案 JSON 必须显式包含 total_trials={budget}、trials_per_model={budget} 和 early_stopping_patience=null。"
        f"全场所有模型合计最多 {budget} 个 Trial。trials_per_model 只是单模型上限，模型数量不会增加全场预算。"
        f"timeout_seconds={TIMEOUT}，execution 中 device=cpu，cpu_threads=1，"
        f"memory_limit_mb={memory}，random_seed={seed}，不使用额外特征筛选。"
        "沿用已登记的训练、验证、测试划分。按注册表可执行范围制定方案，并通过方案校验。"
    )
    if fixed:
        message += " 如选择降维模型，其 fixed_parameters 必须设置 n_components=" + str(task["fixed_components"]) + "。"
    if task["task_type"] in {"clustering", "dimensionality_reduction"}:
        message += "聚类和降维为无监督任务，输入没有标签，不要要求选择目标列。"
    usage = []
    agent_settings = AgentSettings.load()
    if agent_settings.model != LLM_VERSION:
        raise ValueError("Pinned LLM configuration differs")
    case = {"id": name, "kind": "benchmark", "message": message, "metric": task["metric"], "trials": budget,
            "models": (), "execution": {}}
    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(QwenClient(agent_settings))

        async def use(response):
            await response.aread()
            if response.is_success:
                usage.append(response.json().get("usage", {}))

        client.http.event_hooks["response"].append(use)
        mcp = await stack.enter_async_context(connect_mcp(store.settings, dataset["id"], agent_settings.tool_timeout_seconds)) if group != "A" else None
        result = await suite["run_case"](case, group, seed, dataset, store.settings, agent_settings, client, mcp, usage)
    pending = result["pending_plan"]
    if not pending:
        return None, result
    plan = RunPlan.model_validate(pending["run_plan"])
    valid = (plan.dataset_id == dataset["id"] and plan.dataset_sha256 == dataset["sha256"]
             and plan.target_column == dataset["target"] and plan.task_type.value == task["task_type"]
             and 1 <= len(plan.models) <= len(options) and set(plan.models) <= set(options) and plan.metric == task["metric"]
             and plan.total_trials == budget and plan.trial_budget and plan.trial_budget.per_model == budget
             and plan.trial_budget.early_stopping_patience is None and plan.timeout_seconds == TIMEOUT
             and all(getattr(plan.execution, field) == getattr(base, field)
                     for field in ("device", "cpu_threads", "memory_limit_mb", "random_seed", "feature_selection_k"))
             and plan.execution.split_column == task["split_column"]
             and plan.execution.submission_id_column == task.get("submission_id_column")
             and all(plan.fixed_parameters.get(model, {}).get("n_components") == fixed[model]["n_components"]
                     for model in plan.models if model in fixed))
    result["passed"] = bool(valid)
    if not valid:
        result["terminal_error"] = "BENCHMARK_PLAN_MISMATCH"
    return (plan if valid else None), result


def ledger(store, run, result, evidence_dir):
    study = optuna.load_study(study_name=run["study_name"], storage=storage_url(store.settings))
    app_trials = store.trial_records(run["run_id"])
    optuna_trials = study.get_trials()
    if [(r["number"], r["state"], r["value"]) for r in app_trials] != [
            (r.number, r.state.name, r.value) for r in optuna_trials]:
        raise ValueError("Application and Optuna Trial ledgers differ")
    if len(app_trials) > result["total_trial_budget"]:
        raise ValueError("Observed Trial budget overflow")
    write_json(evidence_dir / "trials.json", app_trials)
    complete = [row for row in app_trials if row["finished_at"]]
    complete.sort(key=lambda row: (row["finished_at"], row["number"]))
    reduce = min if result["direction"] == "minimize" else max
    curve = {}
    best = None
    for number, row in enumerate(complete, start=1):
        if row["state"] == "COMPLETE":
            best = row["value"] if best is None else reduce(best, row["value"])
        if number in {20, 40, 80}:
            curve[str(number)] = best
    return {"completed_trials": sum(row["state"] == "COMPLETE" for row in app_trials),
            "terminal_trials": len(complete), "failed_trials": sum(row["state"] == "FAIL" for row in app_trials),
            "best_validation_at": curve, "ledger_matches_optuna": True}


def cluster_score(store, plan, run, result, task):
    import joblib
    from sklearn.metrics import adjusted_rand_score
    from app.models.registry import get_adapter

    adapter = get_adapter(plan.model_specs[result["best_model"]]["framework"])
    data, _ = load_dataset(store, plan.dataset_id, None, TaskType.CLUSTERING)
    prepared = adapter.prepare_data(data, plan.execution)
    model = joblib.load(store.folder(run["run_id"]) / result["evaluations"]["optimized"]["model_artifact"])
    evaluated = adapter.evaluate(model, prepared.test, ("silhouette",))
    truth = SOURCE_ROOT / task["scorer_only"]["workspace_path"]
    if fingerprint(truth) != task["scorer_only"]["sha256"]:
        raise ValueError("Wine reference labels changed")
    with truth.open(encoding="utf-8", newline="") as source:
        reference = {int(row["input_row_index"]): row["reference_class"] for row in csv.DictReader(source)}
    assert set(reference) == set(prepared.test.row_indices)
    return {"ari": float(adjusted_rand_score([reference[i] for i in prepared.test.row_indices], evaluated.predictions)),
            "test_silhouette": evaluated.metrics["silhouette"]}


def execute_one(suite, store, output, name, task, dataset, group, repeat, seed, budget, cloud, phase):
    directory = output / f"{name}__{group}__r{repeat}"
    directory.mkdir(exist_ok=True)
    outcome_path = directory / "outcome.json"
    if outcome_path.is_file():
        return read_json(outcome_path)
    queued_path = directory / "queued.json"
    planning_path = directory / "planning.json"
    started = time.time()
    if queued_path.is_file():
        queue = read_json(queued_path)
        run_id = queue["run_id"]
        started = queue["started_epoch"]
        plan = RunPlan.model_validate(store.get(run_id)["plan"])
        planning = read_json(planning_path)
    else:
        if planning_path.is_file():
            planning = read_json(planning_path)
            plan = RunPlan.model_validate(planning["approved_candidate"]) if planning["approved_candidate"] else None
        else:
            plan, planning = asyncio.run(request_plan(suite, store, name, task, dataset, group, seed, budget, 4096 if cloud else 512))
            if plan and cloud:
                plan = plan.model_copy(update={"cloud_target": cloud.target, "cloud_workers": WORKERS})
            planning["approved_candidate"] = plan.model_dump(mode="json") if plan else None
            write_json(planning_path, planning)
        base = {"task": name, "group": group, "repeat": repeat, "seed": seed, "trial_budget": budget,
                "compliant": plan is not None, "llm_tokens": planning.get("total_tokens"),
                "planning_ms": planning.get("planning_ms")}
        if plan is None:
            outcome = {**base, "status": "PLANNING_FAILED", "failure_reason": planning.get("terminal_error"),
                       "completed_trials": 0, "valid_submission": False}
            write_json(outcome_path, outcome)
            print("PLANNING_FAILED", name, group, repeat, planning.get("terminal_error"), flush=True)
            return outcome
        pending = PendingPlan(run_plan=plan, plan_hash=plan_hash(plan), task_type=plan.task_type)
        batch = hashlib.sha256(str(output.resolve()).encode("utf-8")).hexdigest()[:16]
        key = directory.name + "_" + phase + "_" + batch
        receipt = store.save_plan(pending, ACTOR, policy="manual", skills=())
        run_id = store.approve(receipt["plan_id"], receipt["version"], receipt["plan_hash"], ACTOR, key)
        write_json(queued_path, {"run_id": run_id, "started_epoch": started, "plan_hash": pending.plan_hash})
    base = {"task": name, "group": group, "repeat": repeat, "seed": seed, "trial_budget": budget,
            "compliant": True, "llm_tokens": planning.get("total_tokens"), "planning_ms": planning.get("planning_ms"),
            "run_id": run_id, "instance_id": cloud.target.instance_id if cloud else None}
    print("RUN", name, group, repeat, run_id, flush=True)
    last = 0.0
    while True:
        keep_queue_running(store.settings, store)
        run = store.get(run_id)
        if run["status"] in TERMINAL:
            break
        now = time.monotonic()
        if now - last >= 60:
            last = now
            print("PROGRESS", run_id, run["status"], run["finished_trials"], "/", budget, flush=True)
        time.sleep(2)
    outcome = {**base, "status": run["status"], "elapsed_seconds": round(time.time() - started, 3),
               "failure_reason": run["error"], "completed_trials": run["completed_trials"], "valid_submission": False}
    if run["status"] == "COMPLETED":
        result = read_json(store.folder(run_id) / run["results_path"])
        outcome.update(ledger(store, run, result, directory))
        outcome.update(best_model=result["best_model"], best_validation_score=result["best_validation_score"],
                       stopping_reason=result["completion_reason"], cloud_worker=result.get("cloud_worker"),
                       cloud_trial_workers=result.get("cloud_trial_workers"),
                       test_metrics=(result["evaluations"]["optimized"]["test"] or {}).get("metrics"))
        if task.get("submission_id_column"):
            submission = store.folder(run_id) / result["evaluations"]["optimized"]["submission_path"]
            shutil.copyfile(submission, directory / "submission.csv")
            try:
                if phase != "pilot" or name == "spaceship-titanic":
                    grading = store.settings.tmp_dir / "grading" / directory.name
                    grading.mkdir(parents=True, exist_ok=False)
                    outcome.update(official_score(name, task, submission, grading))
                else:
                    outcome["submission_rows"] = assert_submission(
                        submission, SOURCE_ROOT / task["scorer_only"]["workspace_path"], task)
                outcome["valid_submission"] = True
            except Exception as error:
                outcome.update(status="SUBMISSION_FAILED", failure_reason=f"{type(error).__name__}: {error}")
        elif name == "wine":
            outcome.update(cluster_score(store, plan, run, result, task))
    write_json(outcome_path, outcome)
    print("FINISHED", name, group, repeat, outcome["status"], outcome["completed_trials"],
          outcome.get("official_score"), flush=True)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "formal", "unsupervised"), required=True)
    parser.add_argument("--instance", type=int)
    parser.add_argument("--task", action="append")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    phase = args.phase
    manifest = read_json(UNSUPERVISED if phase == "unsupervised" else DATA)
    tasks = manifest["tasks"]
    if phase == "unsupervised":
        names, groups, budget, repeats = tuple(tasks), ("D",), 12, 1
        root = COMPUTE / "unsupervised"
        settings = Settings(project_root=root, data_dir=root / "data", log_dir=root / "logs")
        cloud = None
    else:
        names = (LANES if phase == "formal" else PILOTS)[args.instance]
        groups = GROUPS if phase == "formal" else ("D", "optuna")
        budget, repeats = (FORMAL_TRIALS, REPEATS) if phase == "formal" else (4, 1)
        root = COMPUTE / str(args.instance)
        settings = replace(Settings.load(), project_root=root, data_dir=root / "data", log_dir=root / "logs", worker_count=1)
        cloud = load_cloud_profile(settings)
        if cloud is None or cloud.worker_limit < WORKERS:
            parser.error("Cloud profile with four CPU slots is required")
        schema_settings = root / "benchmark-db-scope.json"
        if not schema_settings.exists():
            scoped = runpy.run_path(str(HERE / "15_cloud_tuning_recovery.py"))["scoped_url"]
            suffix = root.name + "_" + str(time.time_ns())
            # Store the scope name without copying connection credentials into evidence.
            schema = "bench_" + suffix
            settings = replace(settings, app_database_url=scoped(settings.app_database_url, schema),
                               optuna_storage_url=scoped(settings.optuna_storage_url, schema))
            write_json(schema_settings, {"schema": schema})
        else:
            from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
            schema = read_json(schema_settings)["schema"]

            def use_scope(url):
                parts = urlsplit(url)
                params = dict(parse_qsl(parts.query, keep_blank_values=True))
                params["options"] = f"-csearch_path={schema}"
                return urlunsplit(parts._replace(query=urlencode(params)))

            settings = replace(settings, app_database_url=use_scope(settings.app_database_url),
                               optuna_storage_url=use_scope(settings.optuna_storage_url))
    if args.task:
        if not set(args.task) <= set(names):
            parser.error("Task is not assigned to this phase and instance")
        names = tuple(args.task)
    settings.prepare()
    args.output.mkdir(parents=True, exist_ok=True)
    store = Orchestrator(settings)
    store.initialize()
    suite = runpy.run_path(str(HERE / "12_tool_suite.py"))
    for name in names:
        tasks[name].setdefault("task_type", "regression" if tasks[name]["metric"] in {"mae", "rmsle"} else "classification")
        tasks[name].setdefault("task", name)
    config = {"phase": phase, "instance": args.instance, "worker_count": WORKERS if cloud else 1, "cpu_threads": 1,
              "trials": budget, "repeats": repeats, "groups": groups, "tasks": names, "llm_version": LLM_VERSION,
              "early_stopping_patience": None, "skills_enabled": False, "seeds": list(range(2021, 2021 + repeats)),
              "code_sha256": fingerprint(Path(__file__)), "data_manifest_sha256": fingerprint(UNSUPERVISED if phase == "unsupervised" else DATA),
              "cloud_release": cloud.release if cloud else None}
    config_file = args.output / "config.json"
    if config_file.is_file():
        assert read_json(config_file) == json.loads(json.dumps(config))
    else:
        write_json(config_file, config)
    outcomes = []
    for index, name in enumerate(names):
        task = tasks[name]
        dataset = register(store, name, task)
        for repeat in range(1, repeats + 1):
            offset = (index + repeat - 1) % len(groups)
            order = groups[offset:] + groups[:offset]
            if phase == "pilot":
                order = ("D",) if name == "spaceship-titanic" else ("optuna",)
            for group in order:
                outcomes.append(execute_one(suite, store, args.output, name, task, dataset, group, repeat,
                                            2020 + repeat, budget, cloud, phase))
    report = args.output / "summary.json"
    if not report.is_file():
        write_json(report, {"configuration": config, "outcomes": outcomes})
    store.stop_worker()
    print("SUMMARY", report, len(outcomes), flush=True)


if __name__ == "__main__":
    main()

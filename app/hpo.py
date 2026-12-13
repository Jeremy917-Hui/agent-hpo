"""Optuna execution through ModelAdapter; never imports a concrete ML framework."""

import csv
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from uuid import uuid4

import optuna
from optuna.trial import TrialState

from app.baseline import load_dataset, write_json
from app.cloud_worker import (CloudAdapter, CloudConnectionError, CloudDatasetFile, cloud_profile_for_plan, cloud_trial_workers,
                              part_indices, worker_versions, write_cloud_receipt)
from app.datasets import read_header
from app.db import postgres_disconnected
from app.models.base import ModelError, TaskType
from app.models.registry import get_adapter, get_model_spec, spec_snapshot_matches, validate_model_params
from app.runs import RunPlan, RunStore
from app.telemetry import EventLog, ResourceMonitor, utc_now


class TrialExecutionError(Exception):
    """A failed model evaluation consumes its Trial quota; it is not auto-retried."""


def submission_ids(data, column, indices):
    if not isinstance(data, CloudDatasetFile):
        index = data.columns.index(column)
        return [data.rows[row][index] for row in indices]
    requested, ids = set(indices), {}
    with data.path.open(encoding=data.encoding, newline="") as source:
        reader = csv.reader(source, delimiter=data.delimiter, strict=True)
        index = read_header(reader).index(column)
        for row_number, row in enumerate(row for row in reader if row):
            if row_number in requested:
                ids[row_number] = row[index]
    if len(ids) != len(indices):
        raise ModelError("INVALID_SUBMISSION", "提交所需的测试 ID 缺失。")
    return [ids[row] for row in indices]


def storage_url(settings):
    return settings.optuna_storage_url or "sqlite:///" + (settings.data_dir / "db" / "optuna.db").as_posix()


def trial_record(trial):
    def utc(value):
        return value.astimezone(timezone.utc).isoformat() if value else None

    info = {"number": trial.number, "state": trial.state.name, "value": trial.value,
            "model_name": trial.user_attrs.get("model_name", trial.params.get("model_name")),
            "parameters": trial.user_attrs.get("parameters", {}), "is_baseline": trial.user_attrs.get("is_baseline", False),
            "created_at": trial.user_attrs.get("created_at", utc(trial.datetime_start)),
            "started_at": utc(trial.datetime_start), "finished_at": utc(trial.datetime_complete),
            "duration_seconds": trial.duration.total_seconds() if trial.duration else None,
            "worker_id": trial.user_attrs.get("worker_id"), "metrics": trial.user_attrs.get("validation_metrics", {}),
            "fit_seconds": trial.user_attrs.get("fit_seconds"), "evaluation_seconds": trial.user_attrs.get("evaluation_seconds"),
            "error": trial.user_attrs.get("error")}
    if "cloud_fit" in trial.user_attrs:
        info["cloud_fit"] = trial.user_attrs["cloud_fit"]
    return info


def model_trial_progress(plan, trials):
    assigned = dict.fromkeys(plan.models, 0)
    stopped = set()
    for trial in trials:
        name = trial.user_attrs.get("model_name")
        if name in assigned and trial.state != TrialState.WAITING:
            assigned[name] += 1
    if plan.trial_budget is None or plan.trial_budget.early_stopping_patience is None:
        return assigned, stopped

    # Replay completions in order so an in-flight improvement cannot reopen a stopped model.
    best, stale = {}, dict.fromkeys(plan.models, 0)
    scores = sorted((t for t in trials if t.state == TrialState.COMPLETE and t.value is not None and math.isfinite(t.value)),
                    key=lambda t: (t.datetime_complete or datetime.min, t.number))
    for trial in scores:
        name = trial.user_attrs.get("model_name")
        if name not in assigned or name in stopped:
            continue
        value = trial.value if plan.direction == "maximize" else -trial.value
        if name not in best or value > best[name]:
            best[name], stale[name] = value, 0
        else:
            stale[name] += 1
            if stale[name] >= plan.trial_budget.early_stopping_patience:
                stopped.add(name)
    return assigned, stopped


def next_budget_model(plan, trials):
    assigned, stopped = model_trial_progress(plan, trials)
    available = [name for name in plan.models if name not in stopped and assigned[name] < plan.trial_budget.per_model]
    waiting = next((t for t in trials if t.state == TrialState.WAITING), None)
    if waiting is not None and waiting.user_attrs.get("model_name") in available:
        return waiting.user_attrs["model_name"]
    return min(available, key=assigned.__getitem__, default=None)


def trial_work_available(plan, trials):
    if sum(trial.state != TrialState.WAITING for trial in trials) >= plan.total_trials:
        return False
    return plan.trial_budget is None or next_budget_model(plan, trials) is not None


def sample_parameters(trial, model_name, fixed, *, component_limit=None, spec=None):
    spec = spec or get_model_spec(model_name)
    parameters = dict(fixed)
    for name, definition in spec.parameter_space.items():
        if name in fixed or not definition.is_active(parameters):
            continue
        key = model_name + "." + name
        if definition.kind == "float":
            value = trial.suggest_float(key, definition.low, definition.high, log=definition.log)
        elif definition.kind == "int":
            high = int(definition.high)
            if name == "n_components" and spec.task_type == TaskType.DIMENSIONALITY_REDUCTION and component_limit is not None:
                high = min(high, component_limit)
            value = trial.suggest_int(key, int(definition.low), high, log=definition.log)
        else:
            value = trial.suggest_categorical(key, definition.choices)
        parameters[name] = value
    return validate_model_params(spec, parameters)


class Objective:
    """Receives train/validation only: no test partition can enter optimization."""

    def __init__(self, plan, adapter, schema, train, validation, worker_id, events, store, run_id, sync_progress=True,
                 cloud_receipt=None):
        self.plan, self.adapter, self.schema = plan, adapter, schema
        self.train, self.validation = train, validation
        self.worker_id, self.events, self.store, self.run_id = worker_id, events, store, run_id
        self.sync_progress = sync_progress
        self.cloud_receipt = cloud_receipt
        self.search_specs = {name: plan.search_spec(name) for name in plan.models}

    def __call__(self, trial):
        if self.store.get(self.run_id)["cancel_requested"]:
            raise optuna.TrialPruned("Cancelled before fitting")
        if self.plan.trial_budget is None:
            name = trial.suggest_categorical("model_name", self.plan.models)
        else:
            name = trial.user_attrs.get("model_name")
            if name is None:
                prior = [item for item in trial.study.get_trials(deepcopy=False) if item.number != trial.number]
                name = next_budget_model(self.plan, prior)
                if name is None:
                    raise optuna.TrialPruned("No model has available Trial budget")
        if trial.user_attrs.get("model_name") != name:
            trial.set_user_attr("model_name", name)
        trial.set_user_attr("worker_id", self.worker_id)
        if "created_at" not in trial.user_attrs:
            trial.set_user_attr("created_at", utc_now())
        self.events.emit("trial_started", {"trial_number": trial.number, "model_name": name})
        if self.sync_progress:
            self.store.sync_trials(self.run_id, [trial_record(t) for t in trial.study.get_trials(deepcopy=False)])
        try:
            spec = self.search_specs[name]
            parameters = sample_parameters(trial, name, self.plan.fixed_parameters.get(name, {}),
                                           component_limit=min(len(self.schema.names), len(self.train.row_indices)), spec=spec)
            trial.set_user_attr("parameters", parameters)
            model = self.adapter.create_model(spec, parameters, self.schema, self.plan.execution)
            started = time.perf_counter()
            training = self.adapter.train(model, self.train, self.plan.execution,
                lambda event, details: self.events.emit(event, {"trial_number": trial.number, "model_name": name, **details}))
            trial.set_user_attr("fit_seconds", training.get("fit_seconds", time.perf_counter() - started))
            if self.cloud_receipt and "fit_started_at" in training:
                trial.set_user_attr("cloud_fit", {
                    "hostname": self.cloud_receipt["hostname"], "worker_pid": self.cloud_receipt["worker_pid"],
                    "started_at": training["fit_started_at"], "finished_at": training["fit_finished_at"],
                })
            trial.set_user_attr("training_warnings", training.get("warnings", []))
            evaluation_start = time.perf_counter()
            result = self.adapter.evaluate(model, self.validation, spec.supported_metrics)
            trial.set_user_attr("evaluation_seconds", time.perf_counter() - evaluation_start)
            trial.set_user_attr("validation_metrics", result.metrics)
            value = result.metrics[self.plan.metric]
            if value is None or not math.isfinite(value):
                raise ModelError("UNDEFINED_OBJECTIVE", result.metric_notes.get(self.plan.metric, "当前验证分区的目标指标不可计算。"))
            return value
        except Exception as error:
            if self.store.settings.app_database_url and postgres_disconnected(error):
                raise
            public = {"code": getattr(error, "code", type(error).__name__),
                      "message": str(error) if isinstance(error, ModelError) else "模型训练或验证失败。"}
            trial.set_user_attr("error", public)
            self.events.emit("trial_failed", {"trial_number": trial.number, **public})
            if isinstance(error, CloudConnectionError):
                raise
            raise TrialExecutionError(public["code"]) from error


def execute_run(settings, run_id, worker_id, after_trial=None):
    """Caller holds the exclusive local Worker slot. after_trial supports tests only."""
    store = RunStore(settings)
    run = store.get(run_id)
    if run["status"] != "RUNNING" or run["worker_id"] != worker_id:
        raise ModelError("RUN_NOT_CLAIMED", "Worker 尚未取得此 Run。", status_code=409)
    folder = store.folder(run_id)
    events = EventLog(folder / "events.jsonl", {"run_id": run_id, "worker_id": worker_id})
    events.emit("run_started")
    storage = study = None
    services = ExitStack()
    try:
        plan = RunPlan.model_validate(run["plan"])
        if plan.cloud_workers > 1 and not settings.app_database_url:
            raise ModelError("CLOUD_PARALLEL_REQUIRES_POSTGRES", "云端多 Worker 需要 PostgreSQL。")
        if plan.cloud_target:
            cloud_profile_for_plan(settings, plan)
        parallel = bool(settings.app_database_url and after_trial is None)
        if json.loads((folder / "plan.json").read_text(encoding="utf-8")) != plan.model_dump(mode="json"):
            raise ModelError("PLAN_CHANGED", "计划文件与提交快照不一致。")
        for name in plan.models:
            if not spec_snapshot_matches(name, plan.model_specs[name]):
                raise ModelError("REGISTRY_CHANGED", "模型定义与提交时快照不一致，请新建 Run。")
        remote_file = bool(plan.cloud_target and parallel)
        if remote_file:
            metadata = store.detail(plan.dataset_id)
            data = CloudDatasetFile(settings.datasets_dir / plan.dataset_id / "original.csv", metadata["encoding"],
                                    metadata.get("delimiter", ","), metadata["size_bytes"])
        else:
            data, metadata = load_dataset(store, plan.dataset_id, plan.target_column, plan.task_type)
        if metadata["sha256"] != plan.dataset_sha256:
            raise ModelError("DATASET_CHANGED", "数据与提交时快照不一致。")
        if remote_file:
            adapter = None
            with CloudAdapter(settings, plan, None) as discovery:
                cache_receipt = discovery.prepare_file(data)
                prepared = discovery.prepared
            events.emit("cloud_dataset_ready", cache_receipt)
            write_cloud_receipt(store, run_id, cache_receipt)
        else:
            adapter = get_adapter(plan.model_specs[plan.models[0]]["framework"])
            prepared = adapter.prepare_data(data, plan.execution)
        if prepared.validation is None or prepared.test is None:
            raise ModelError("INVALID_SPLIT", "当前 HPO 需要训练、验证和测试分区。")
        component_limit = min(len(prepared.schema.names), len(prepared.train.row_indices))
        for name, overrides in plan.search_space_overrides.items():
            components = overrides.get("n_components")
            if components and components.low > component_limit:
                raise ModelError("SEARCH_RANGE_DATA_LIMIT", f"{name} 的 n_components 受当前数据限制，最多为 {component_limit}。")
        splits = part_indices(prepared)
        split_path = folder / "split_indices.json"
        if split_path.exists():
            if json.loads(split_path.read_text()) != splits:
                raise ModelError("SPLIT_CHANGED", "恢复时的数据划分发生变化。")
        else:
            write_json(split_path, splits)
        events.emit("data_prepared", {key: len(value) for key, value in splits.items()})
        cloud_worker = None
        if plan.cloud_target is not None and not parallel:
            adapter = services.enter_context(CloudAdapter(settings, plan, prepared))
            cloud_worker = adapter.prepare(data)
            write_cloud_receipt(store, run_id, cloud_worker)
            events.emit("cloud_worker_ready", cloud_worker)
        connection_args = {"connect_timeout": 5} if settings.optuna_storage_url else {"timeout": 30}
        storage = optuna.storages.RDBStorage(storage_url(settings), engine_kwargs={"connect_args": connection_args})
        startup_trials = min(5, max(len(plan.models), plan.total_trials // 3))
        study = optuna.create_study(study_name=run["study_name"], storage=storage, direction=plan.direction,
            sampler=optuna.samplers.TPESampler(seed=plan.execution.random_seed, n_startup_trials=startup_trials),
            pruner=optuna.pruners.NopPruner(), load_if_exists=True)
        if study.user_attrs.get("plan_hash", run["plan_hash"]) != run["plan_hash"] or study.direction.name.lower() != plan.direction:
            raise ModelError("STUDY_CONFLICT", "Study 绑定的计划与此 Run 不一致。")
        study.set_user_attr("plan_hash", run["plan_hash"])
        study.set_user_attr("run_id", run_id)
        study.set_user_attr("sampler", {"name": "TPESampler", "seed": plan.execution.random_seed, "n_startup_trials": startup_trials})
        trials = study.get_trials(deepcopy=False)
        if not parallel and any(trial.state == TrialState.RUNNING for trial in trials):
            raise ModelError("TRIAL_RECOVERY_REQUIRED", "存在结果未确定的 RUNNING Trial，M3 不自动重放；保留现场供后续恢复。")
        if all(trial.state == TrialState.WAITING for trial in trials):
            # Reconcile a partially enqueued baseline batch before any worker claims it.
            enqueued = {trial.user_attrs.get("model_name") for trial in trials if trial.user_attrs.get("is_baseline")}
            for name in plan.models:
                if name in enqueued:
                    continue
                spec = plan.search_spec(name)
                defaults = validate_model_params(spec, plan.fixed_parameters.get(name, {}))
                parameters = {"model_name": name, **{name + "." + key: value for key, value in defaults.items()
                               if key not in plan.fixed_parameters.get(name, {})}}
                study.enqueue_trial(parameters, user_attrs={"is_baseline": True, "model_name": name, "created_at": utc_now()})
        trials = study.get_trials(deepcopy=False)
        consumed = sum(trial.state != TrialState.WAITING for trial in trials)
        if len(trials) > plan.total_trials or consumed > plan.total_trials:
            raise ModelError("TRIAL_BUDGET_CONFLICT", "Study 已有 Trial 超过冻结预算。")
        remaining = plan.total_trials - consumed
        objective = Objective(plan, adapter, prepared.schema, prepared.train, prepared.validation,
                              worker_id, events, store, run_id, cloud_receipt=cloud_worker)

        def callback(current_study, trial):
            history = current_study.get_trials(deepcopy=False)
            records = [trial_record(item) for item in history]
            store.sync_trials(run_id, records)
            events.emit("trial_finished", {"trial_number": trial.number, "state": trial.state.name, "value": trial.value})
            if after_trial:
                after_trial(current_study, trial)
            if store.get(run_id)["cancel_requested"] or (plan.trial_budget and not trial_work_available(plan, history)):
                current_study.stop()

        attempt_id = "attempt_" + uuid4().hex
        with ResourceMonitor(folder / (attempt_id + "_resources.jsonl")) as monitor:
            if parallel:
                from app.parallel import optimize_parallel
                optimize_parallel(settings, plan, prepared, run_id, worker_id, study, events,
                                  cloud_data=data if plan.cloud_target else None)
            elif remaining and trial_work_available(plan, trials) and not store.get(run_id)["cancel_requested"]:
                study.optimize(objective, n_trials=remaining, n_jobs=1, timeout=plan.timeout_seconds,
                               catch=(TrialExecutionError,), callbacks=[callback])
            history = study.get_trials(deepcopy=False)
            records = [trial_record(trial) for trial in history]
            store.sync_trials(run_id, records)
            if store.get(run_id)["cancel_requested"]:
                store.finish(run_id, "CANCELLED")
                events.emit("run_cancelled")
                return
            completed = [record for record in records if record["state"] == "COMPLETE"]
            if not completed:
                failure = next((record["error"]["message"] for record in records if record["error"]), "")
                raise ModelError("NO_SUCCESSFUL_TRIAL", "没有成功 Trial，无法生成最优模型。" + failure)
            best = study.best_trial
            name = best.user_attrs["model_name"]
            if plan.cloud_target is not None and parallel:
                adapter = services.enter_context(CloudAdapter(settings, plan, prepared))
                cloud_worker = adapter.prepare(data)
                write_cloud_receipt(store, run_id, cloud_worker)
                events.emit("cloud_refit_worker_ready", cloud_worker)
            final_dir = folder / attempt_id
            final_dir.mkdir(exist_ok=False)
            evaluations = {}
            for label, parameters in (("default", validate_model_params(name, plan.fixed_parameters.get(name, {}))),
                                      ("optimized", best.user_attrs["parameters"])):
                if store.get(run_id)["cancel_requested"]:
                    store.finish(run_id, "CANCELLED")
                    events.emit("run_cancelled")
                    return
                output = final_dir / label
                output.mkdir(exist_ok=False)
                spec = plan.search_spec(name) if label == "optimized" else get_model_spec(name)
                model = adapter.create_model(spec, parameters, prepared.schema, plan.execution)
                fit = adapter.train(model, prepared.train, plan.execution,
                    lambda event, details: events.emit(event, {"phase": "final_" + label, **details}))
                evaluation = None
                if plan.iteration is None and not plan.execution.submission_id_column:
                    evaluation = asdict(adapter.evaluate(model, prepared.test, spec.supported_metrics))
                    evaluation.pop("predictions")
                artifact = adapter.save_model(model, output)
                evaluations[label] = {"parameters": parameters, "test": evaluation,
                                      "model_artifact": artifact.relative_to(folder).as_posix()}
                if label == "optimized" and plan.execution.submission_id_column:
                    predictions = adapter.submission_predictions(model, prepared.test, plan.metric)
                    id_column = plan.execution.submission_id_column
                    ids = submission_ids(data, id_column, prepared.test.row_indices)
                    if len(predictions) != len(ids) or len(set(ids)) != len(ids) or any(not key.strip() for key in ids):
                        raise ModelError("INVALID_SUBMISSION", "提交行数或 ID 无效。")
                    submission = output / "submission.csv"
                    with submission.open("x", encoding="utf-8", newline="") as handle:
                        writer = csv.writer(handle)
                        writer.writerow([id_column, plan.target_column])
                        writer.writerows(zip(ids, predictions))
                    evaluations[label]["submission_path"] = submission.relative_to(folder).as_posix()
                if fit.get("feature_selection") is not None:
                    evaluations[label]["feature_selection"] = fit["feature_selection"]
            finished = sum(row["state"] in {"COMPLETE", "FAIL", "PRUNED"} for row in records)
            _, stopped_models = model_trial_progress(plan, history)
            reason = "SEARCH_TIME_LIMIT"
            if finished == plan.total_trials:
                reason = "TRIAL_BUDGET_REACHED"
            elif stopped_models and not trial_work_available(plan, history):
                reason = "EARLY_STOPPING"
                events.emit("search_early_stopped", {"models": sorted(stopped_models), "finished_trials": finished})
            result = {"run_id": run_id, "study_name": study.study_name, "best_trial_number": best.number,
                      "best_model": name, "best_validation_score": best.value, "optimization_metric": plan.metric,
                      "task_type": plan.task_type.value, "direction": plan.direction,
                      "total_trial_budget": plan.total_trials, "finished_trials": finished,
                      "completion_reason": reason, "early_stopped_models": sorted(stopped_models),
                      "sampler": study.user_attrs["sampler"], "resources_path": monitor.path.relative_to(folder).as_posix(),
                      "evaluations": evaluations, "trials": records, "ended_at": utc_now(),
                      "versions": {"optuna": version("optuna"), **worker_versions(plan)}}
            if cloud_worker:
                result["cloud_worker"] = cloud_worker
                result["cloud_trial_workers"] = cloud_trial_workers(store, run_id)
            write_json(final_dir / "results.json", result)
            with (final_dir / "trials.csv").open("x", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["trial_number", "state", "model_name", "value", "is_baseline", "started_at_utc", "finished_at_utc", "duration_seconds", "parameters_json"])
                for record in records:
                    writer.writerow([record["number"], record["state"], record["model_name"], record["value"], record["is_baseline"],
                                     record["started_at"], record["finished_at"], record["duration_seconds"], json.dumps(record["parameters"])])
        store.finish(run_id, "COMPLETED", (final_dir / "results.json").relative_to(folder).as_posix())
        events.emit("run_" + store.get(run_id)["status"].lower(),
                    {"best_trial": best.number, "sampled_peak_rss_bytes": monitor.peak_rss_bytes})
    except Exception as error:
        if settings.app_database_url and postgres_disconnected(error):
            events.emit("run_storage_interrupted", {"error_type": type(error).__name__})
            raise
        if isinstance(error, CloudConnectionError) and study is not None:
            store.sync_trials(run_id, [trial_record(trial) for trial in study.get_trials(deepcopy=False)])
        public = {"code": getattr(error, "code", type(error).__name__),
                  "message": str(error) if isinstance(error, ModelError) else "Run 执行失败，详见 Worker 日志。"}
        events.emit("run_failed", public)
        store.finish(run_id, "FAILED", error=public)
    finally:
        services.close()
        if storage is not None:
            storage.remove_session()
            storage.engine.dispose()

"""Local single-worker run metadata. No estimator or Optuna imports here.

Only the explicit development CLI can submit. HTTP exposes read-only state until
M5 adds approval/version checks. Historical runs, workers and trial records stay.
"""

import hashlib
import json
import re
from datetime import datetime
from uuid import uuid4

import psutil
from pydantic import Field, StrictInt, model_validator

from app.baseline import write_json
from app.classification import require_task_target
from app.datasets import DatasetStore
from app.db import lock_metadata_writes
from app.models.base import ExecutionConfig, FrozenConfig, ModelError, NumericSearchRange, TaskType
from app.models.registry import (DEFAULT_METRIC, PROBABILITY_SUBMISSION_METRICS, get_model_spec, metric_direction, model_search_spec,
                                 validate_config, validate_fixed_parameters)
from app.telemetry import utc_now

RUN_ID = re.compile(r"run_(?:[0-9a-f]{32}|[0-9]{6,19}_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8})\Z")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}
MAX_EXPERIMENT_ROUNDS = 10
MAX_TRIALS_PER_MODEL = 100
MAX_MODELS_PER_RUN = 4
MAX_RUN_TRIALS = MAX_TRIALS_PER_MODEL * MAX_MODELS_PER_RUN
DEFAULT_EARLY_STOPPING_PATIENCE = 10
MAX_CLOUD_WORKERS = 8


class ExperimentRound(FrozenConfig):
    series_id: str = Field(pattern=r"^series_[0-9a-f]{32}$")
    number: StrictInt = Field(ge=1, le=MAX_EXPERIMENT_ROUNDS)
    limit: StrictInt = Field(ge=2, le=MAX_EXPERIMENT_ROUNDS)
    parent_run_id: str | None = None


class TrialBudget(FrozenConfig):
    per_model: StrictInt = Field(default=MAX_TRIALS_PER_MODEL, ge=1, le=MAX_TRIALS_PER_MODEL)
    early_stopping_patience: StrictInt | None = Field(default=DEFAULT_EARLY_STOPPING_PATIENCE, ge=1, le=MAX_TRIALS_PER_MODEL)


class CloudTarget(FrozenConfig):
    instance_id: StrictInt = Field(gt=0, le=2**53 - 1)
    label: str = Field(min_length=1, max_length=100)


class RunPlan(FrozenConfig):
    dataset_id: str
    dataset_sha256: str
    target_column: str | None
    models: tuple[str, ...]
    total_trials: StrictInt = Field(default=10, ge=1, le=MAX_RUN_TRIALS)  # Default for legacy snapshots only.
    metric: str = "accuracy"
    timeout_seconds: StrictInt = Field(default=600, ge=1, le=86400)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    fixed_parameters: dict[str, dict] = Field(default_factory=dict)
    search_space_overrides: dict[str, dict[str, NumericSearchRange]] = Field(
        default_factory=dict, exclude_if=lambda value: not value)
    model_specs: dict[str, dict]
    direction: str = "maximize"
    iteration: ExperimentRound | None = Field(default=None, exclude_if=lambda value: value is None)
    trial_budget: TrialBudget | None = Field(default=None, exclude_if=lambda value: value is None)
    cloud_target: CloudTarget | None = Field(default=None, exclude_if=lambda value: value is None)
    cloud_workers: StrictInt = Field(default=1, ge=1, le=MAX_CLOUD_WORKERS, exclude_if=lambda value: value == 1)

    @model_validator(mode="after")
    def cloud_worker_target(self):
        if self.cloud_workers > 1 and self.cloud_target is None:
            raise ValueError("A cloud target is required for multiple cloud Workers")
        return self

    @property
    def task_type(self):
        return TaskType(self.model_specs[self.models[0]]["task_type"])

    def search_spec(self, name):
        return model_search_spec(get_model_spec(name), self.search_space_overrides.get(name),
                                 self.fixed_parameters.get(name))

    @property
    def expands_default_search(self):
        for name, parameters in self.search_space_overrides.items():
            default = self.model_specs[name]["parameter_space"]
            if any(bounds.low < default[key]["low"] or bounds.high > default[key]["high"]
                   for key, bounds in parameters.items()):
                return True
        return False


def build_plan(settings, dataset_id, target_column=None, models=("LogisticRegression", "RandomForestClassifier"),
               total_trials=None, metric=None, timeout_seconds=600, execution=None, fixed_parameters=None, task_type=None, direction=None,
               *, trials_per_model=MAX_TRIALS_PER_MODEL, early_stopping_patience=DEFAULT_EARLY_STOPPING_PATIENCE,
               search_space_overrides=None):
    metadata = DatasetStore(settings).detail(dataset_id)
    target = target_column if target_column is not None else metadata["target_column"]
    budget = TrialBudget(per_model=trials_per_model, early_stopping_patience=early_stopping_patience)
    ceiling = budget.per_model * len(models)
    total_trials = ceiling if total_trials is None else total_trials
    if not 1 <= len(models) <= MAX_MODELS_PER_RUN or len(models) != len(set(models)):
        raise ModelError("INVALID_RUN_BUDGET", f"请选择 1–{MAX_MODELS_PER_RUN} 个不重复的模型。")
    if not len(models) <= total_trials <= ceiling:
        raise ModelError("INVALID_RUN_BUDGET", f"所选模型的 Trial 总预算须为 {len(models)}–{ceiling}，包含每个模型的一次基线。")
    fixed_parameters = fixed_parameters or {}
    if set(fixed_parameters) - set(models):
        raise ModelError("INVALID_MODEL_PARAMETERS", "固定参数包含未选择的模型。")
    search_space_overrides = search_space_overrides or {}
    if set(search_space_overrides) - set(models):
        raise ModelError("INVALID_SEARCH_PARAMETER", "搜索区间包含未选择的模型。")
    execution = execution or ExecutionConfig()
    task = TaskType(task_type) if task_type is not None else get_model_spec(models[0]).task_type
    metric = metric or DEFAULT_METRIC[task]
    split = {key: metadata.get(key) for key in ("split_column", "submission_id_column")}
    if any(getattr(execution, key) not in (None, value) for key, value in split.items()):
        raise ModelError("DATASET_SPLIT_MISMATCH", "方案须使用数据集登记的划分列和提交 ID 列。")
    execution = execution.model_copy(update=split)
    if target is not None and target in split.values():
        raise ModelError("INVALID_TARGET", "目标列须与划分列和提交 ID 列区分。")
    if split["submission_id_column"] and (not target or task not in {TaskType.CLASSIFICATION, TaskType.REGRESSION}):
        raise ModelError("SUBMISSION_REQUIRES_TARGET", "提交导出需要分类或回归目标列。")
    specs = {}
    for name in models:
        spec = get_model_spec(name)
        effective = model_search_spec(spec, search_space_overrides.get(name), fixed_parameters.get(name))
        validate_config(effective, task, fixed_parameters.get(name), (metric,), execution)
        if split["submission_id_column"] and metric in PROBABILITY_SUBMISSION_METRICS:
            if "predict_proba" not in spec.capabilities:
                raise ModelError("SUBMISSION_REQUIRES_PROBABILITY", f"{name} 不提供提交所需的预测概率。")
        validate_fixed_parameters(spec, fixed_parameters.get(name, {}))
        limit = spec.execution_requirements.maximum_rows
        if limit is not None and metadata["row_count"] > limit:
            raise ModelError("MODEL_ROW_LIMIT", f"{name} 的全数据集上限为 {limit} 行，请选择其他模型或缩小数据集。",
                             {"model_name": name, "maximum_rows": limit, "row_count": metadata["row_count"]})
        specs[name] = spec.model_dump(mode="json")
    if direction is not None and direction != metric_direction(metric):
        raise ModelError("METRIC_DIRECTION_MISMATCH", f"{metric} 应使用 {metric_direction(metric)} 方向。")
    if target == metadata["target_column"]:
        require_task_target(metadata, task)
    if target is not None and target not in {column["name"] for column in metadata["columns"]}:
        raise ModelError("TARGET_REQUIRED", "请指定数据集中存在的目标列。")
    if metric in {"ari", "nmi"} and (not metadata["target_summary"] or metadata["target_summary"]["missing_count"]):
        raise ModelError("EXTERNAL_LABELS_REQUIRED", "ARI 和 NMI 需要已保存且完整的真实类别标签。")
    if len({spec["adapter"] for spec in specs.values()}) != 1:
        raise ModelError("MIXED_FRAMEWORK_RUN", "当前单次 Run 只支持使用同一数据适配器的模型。")
    return RunPlan(dataset_id=dataset_id, dataset_sha256=metadata["sha256"], target_column=target,
                   models=tuple(models), total_trials=total_trials, metric=metric, timeout_seconds=timeout_seconds,
                   execution=execution, fixed_parameters=fixed_parameters, search_space_overrides=search_space_overrides,
                   model_specs=specs,
                   direction=metric_direction(metric), trial_budget=budget)


def process_alive(pid, created):
    try:
        process = psutil.Process(pid)
        return abs(process.create_time() - created) < 0.01 and process.is_running()
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True  # Do not steal a lease when liveness is uncertain.


class RunStore(DatasetStore):
    def initialize(self):
        super().initialize()
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS hpo_runs (
                  run_id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE,
                  plan_json TEXT NOT NULL, plan_hash TEXT NOT NULL, status TEXT NOT NULL,
                  created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
                  worker_id TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0,
                  completed_trials INTEGER NOT NULL DEFAULT 0, failed_trials INTEGER NOT NULL DEFAULT 0,
                  pruned_trials INTEGER NOT NULL DEFAULT 0, best_score DOUBLE PRECISION, best_model TEXT,
                  results_path TEXT, error_json TEXT);
                CREATE TABLE IF NOT EXISTS hpo_trial_records (
                  run_id TEXT NOT NULL, number INTEGER NOT NULL, record_json TEXT NOT NULL,
                  PRIMARY KEY(run_id,number));
                CREATE TABLE IF NOT EXISTS local_workers (
                  worker_id TEXT PRIMARY KEY, pid INTEGER NOT NULL, process_created DOUBLE PRECISION NOT NULL,
                  state TEXT NOT NULL, started_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                  stop_requested INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS local_worker_slot (slot INTEGER PRIMARY KEY, worker_id TEXT);
                INSERT INTO local_worker_slot(slot,worker_id) VALUES(1,NULL) ON CONFLICT(slot) DO NOTHING;
                CREATE TABLE IF NOT EXISTS run_sequence (slot INTEGER PRIMARY KEY, value BIGINT NOT NULL);
                INSERT INTO run_sequence(slot,value) SELECT 1,COUNT(*) FROM hpo_runs WHERE 1=1 ON CONFLICT(slot) DO NOTHING;
                CREATE TABLE IF NOT EXISTS trial_workers (
                  worker_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, pid INTEGER NOT NULL,
                  coordinator_id TEXT NOT NULL, state TEXT NOT NULL,
                  updated_at DOUBLE PRECISION NOT NULL, trial_number INTEGER);
                CREATE INDEX IF NOT EXISTS trial_workers_run ON trial_workers(run_id,coordinator_id);
            """)

    def folder(self, run_id):
        if not RUN_ID.fullmatch(run_id):
            raise ModelError("RUN_NOT_FOUND", "Run 不存在。", status_code=404)
        return self.settings.data_dir / "runs" / run_id

    def submit(self, plan: RunPlan, idempotency_key=None):
        if plan.iteration:
            raise ModelError("APPROVAL_REQUIRED", "多轮实验必须通过方案审批提交。", status_code=409)
        key = idempotency_key or uuid4().hex
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", key):
            raise ModelError("INVALID_IDEMPOTENCY_KEY", "幂等键限 1–128 位字母、数字、点、横线或下划线。")
        payload = json.dumps(plan.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, allow_nan=False)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        with self.connect() as db:
            lock_metadata_writes(db)
            run_id = self._submit(db, plan, key, digest, payload)
        return self.get(run_id)

    def _submit(self, db, plan, key, digest, payload=None):
        if payload is None:
            payload = json.dumps(plan.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, allow_nan=False)
        existing = db.execute("SELECT run_id,plan_hash FROM hpo_runs WHERE idempotency_key=?", (key,)).fetchone()
        if existing:
            if existing["plan_hash"] != digest:
                raise ModelError("IDEMPOTENCY_CONFLICT", "该幂等键已用于不同的实验配置。", status_code=409)
            run_id = existing["run_id"]
        else:
            queued = db.execute("SELECT count(*) FROM hpo_runs WHERE status IN ('QUEUED','RUNNING','CANCELLING')").fetchone()[0]
            if queued >= 20:
                raise ModelError("LOCAL_QUEUE_FULL", "本地未完成 Run 已达到 20 个。", status_code=409)
            self.settings.check_disk()
            sequence = db.execute("UPDATE run_sequence SET value=value+1 WHERE slot=1 RETURNING value").fetchone()[0]
            created_at = utc_now()
            stamp = datetime.fromisoformat(created_at).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"run_{sequence:06d}_{stamp}_{uuid4().hex[:8]}"
            self.folder(run_id).mkdir(exist_ok=False)
            write_json(self.folder(run_id) / "plan.json", plan.model_dump(mode="json"))
            db.execute("""INSERT INTO hpo_runs(run_id,idempotency_key,plan_json,plan_hash,status,created_at)
                          VALUES(?,?,?,?,'QUEUED',?)""", (run_id, key, payload, digest, created_at))
        return run_id

    def _lost_worker(self, db, worker):
        if worker and not process_alive(worker["pid"], worker["process_created"]):
            db.execute("UPDATE local_workers SET state='FAILED',updated_at=? WHERE worker_id=?", (utc_now(), worker["worker_id"]))
            if self.settings.app_database_url:
                db.execute("""UPDATE hpo_runs SET status='QUEUED',worker_id=NULL WHERE worker_id=?
                              AND status IN ('RUNNING','CANCELLING')""", (worker["worker_id"],))
            else:
                error = json.dumps({"code": "WORKER_LOST", "message": "本地 Worker 已退出；当前版本不自动重放未确定结果的 Trial。"})
                db.execute("""UPDATE hpo_runs SET status='FAILED',finished_at=?,error_json=?
                              WHERE worker_id=? AND status IN ('RUNNING','CANCELLING')""", (utc_now(), error, worker["worker_id"]))
            db.execute("UPDATE local_worker_slot SET worker_id=NULL WHERE worker_id=?", (worker["worker_id"],))
            return True
        return False

    def get(self, run_id):
        self.folder(run_id)
        with self.connect() as db:
            row = db.execute("SELECT * FROM hpo_runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise ModelError("RUN_NOT_FOUND", "Run 不存在。", status_code=404)
            if row["worker_id"] and row["status"] in {"RUNNING", "CANCELLING"}:
                worker = db.execute("SELECT * FROM local_workers WHERE worker_id=?", (row["worker_id"],)).fetchone()
                if self._lost_worker(db, worker):
                    row = db.execute("SELECT * FROM hpo_runs WHERE run_id=?", (run_id,)).fetchone()
            result = dict(row)
            result["plan"] = json.loads(result.pop("plan_json"))
            dataset = db.execute("SELECT original_filename FROM datasets WHERE dataset_id=?",
                                 (result["plan"]["dataset_id"],)).fetchone()
        result["dataset_name"] = dataset["original_filename"] if dataset is not None else None
        result["error"] = json.loads(result.pop("error_json") or "null")
        result["finished_trials"] = sum(result[key] for key in ("completed_trials", "failed_trials", "pruned_trials"))
        result["total_trials"] = result["plan"]["total_trials"]
        result["study_name"] = "study_" + run_id
        return result

    def list_runs(self):
        with self.connect() as db:
            ids = [row[0] for row in db.execute("SELECT run_id FROM hpo_runs ORDER BY created_at DESC, run_id DESC LIMIT 100")]
        return [self.get(run_id) for run_id in ids]

    def has_queued(self):
        with self.connect() as db:
            return db.execute("SELECT 1 FROM hpo_runs WHERE status='QUEUED' LIMIT 1").fetchone() is not None

    def active_worker(self):
        with self.connect() as db:
            worker = db.execute("SELECT w.* FROM local_worker_slot s JOIN local_workers w ON w.worker_id=s.worker_id WHERE s.slot=1").fetchone()
            if not worker or self._lost_worker(db, worker):
                return None
            return dict(worker)

    def register_worker(self):
        process = psutil.Process()
        with self.connect() as db:
            lock_metadata_writes(db)
            worker = db.execute("SELECT w.* FROM local_worker_slot s JOIN local_workers w ON w.worker_id=s.worker_id WHERE s.slot=1").fetchone()
            if worker and not self._lost_worker(db, worker):
                return None
            worker_id = "worker_" + uuid4().hex
            db.execute("INSERT INTO local_workers VALUES(?,?,?,'IDLE',?,?,0)",
                       (worker_id, process.pid, process.create_time(), utc_now(), utc_now()))
            db.execute("UPDATE local_worker_slot SET worker_id=? WHERE slot=1", (worker_id,))
        return worker_id

    def release_worker(self, worker_id, state="STOPPED"):
        with self.connect() as db:
            db.execute("UPDATE local_workers SET state=?,updated_at=? WHERE worker_id=?", (state, utc_now(), worker_id))
            db.execute("UPDATE local_worker_slot SET worker_id=NULL WHERE worker_id=?", (worker_id,))

    def claim_next(self, worker_id):
        with self.connect() as db:
            lock_metadata_writes(db)
            worker = db.execute("SELECT w.* FROM local_worker_slot s JOIN local_workers w ON w.worker_id=s.worker_id WHERE s.slot=1 AND w.worker_id=?", (worker_id,)).fetchone()
            if worker is None:
                return None, True
            if worker["stop_requested"]:
                db.execute("UPDATE local_workers SET state='STOPPED',updated_at=? WHERE worker_id=?", (utc_now(), worker_id))
                db.execute("UPDATE local_worker_slot SET worker_id=NULL WHERE worker_id=?", (worker_id,))
                return None, True
            row = db.execute("SELECT run_id FROM hpo_runs WHERE status='QUEUED' ORDER BY created_at LIMIT 1").fetchone()
            state = "BUSY" if row else "IDLE"
            db.execute("UPDATE local_workers SET state=?,updated_at=? WHERE worker_id=?", (state, utc_now(), worker_id))
            if row:
                db.execute("UPDATE hpo_runs SET status='RUNNING',worker_id=?,started_at=COALESCE(started_at,?) WHERE run_id=?", (worker_id, utc_now(), row[0]))
                return row[0], False
        return None, False

    def cancel(self, run_id):
        self.get(run_id)
        with self.connect() as db:
            db.execute("""UPDATE hpo_runs SET cancel_requested=1,
                       status=CASE WHEN status='QUEUED' THEN 'CANCELLED' ELSE 'CANCELLING' END,
                       finished_at=CASE WHEN status='QUEUED' THEN ? ELSE finished_at END
                       WHERE run_id=? AND status IN ('QUEUED','RUNNING','CANCELLING')""", (utc_now(), run_id))
        return self.get(run_id)

    def resume(self, run_id):
        run = self.get(run_id)
        if run["status"] not in {"CANCELLED", "FAILED"}:
            raise ModelError("RUN_NOT_RESUMABLE", "仅允许显式恢复 CANCELLED 或 FAILED Run。", status_code=409)
        with self.connect() as db:
            link = run["plan"].get("iteration")
            if link:
                lock_metadata_writes(db)
                series = db.execute("SELECT final_run_id FROM experiment_series WHERE series_id=?",
                                    (link["series_id"],)).fetchone()
                latest = db.execute("SELECT MAX(number) AS number FROM experiment_rounds WHERE series_id=?",
                                    (link["series_id"],)).fetchone()
                if series["final_run_id"] or latest["number"] != link["number"]:
                    raise ModelError("ROUND_NOT_CURRENT", "仅能恢复尚未锁定的最新轮次。", status_code=409)
            changed = db.execute("""UPDATE hpo_runs SET status='QUEUED',cancel_requested=0,finished_at=NULL,error_json=NULL
                                  WHERE run_id=? AND status IN ('CANCELLED','FAILED')""", (run_id,)).rowcount
            if not changed:
                raise ModelError("RUN_STATE_CHANGED", "Run 状态已变化，请重新查询。", status_code=409)
        return self.get(run_id)

    def stop_worker(self):
        with self.connect() as db:
            db.execute("UPDATE local_workers SET stop_requested=1 WHERE worker_id=(SELECT worker_id FROM local_worker_slot WHERE slot=1)")

    def enable_worker(self):
        # Serialize against claim_next's stop/release so new submissions cannot get stranded.
        with self.connect() as db:
            lock_metadata_writes(db)
            worker = db.execute("SELECT w.* FROM local_worker_slot s JOIN local_workers w ON w.worker_id=s.worker_id WHERE s.slot=1").fetchone()
            if worker and not self._lost_worker(db, worker):
                db.execute("UPDATE local_workers SET stop_requested=0 WHERE worker_id=?", (worker["worker_id"],))
                return dict(worker)
        return None

    def trial_records(self, run_id):
        self.get(run_id)
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT record_json FROM hpo_trial_records WHERE run_id=? ORDER BY number", (run_id,))]

    def trial_workers(self, run_id=None):
        where, parameters = ("WHERE run_id=?", (run_id,)) if run_id else ("WHERE state IN ('IDLE','BUSY')", ())
        with self.connect() as db:
            return [dict(row) for row in db.execute(f"""SELECT worker_id,run_id,state,updated_at,trial_number
                FROM trial_workers {where} ORDER BY updated_at DESC LIMIT 50""", parameters)]

    def sync_trials(self, run_id, records):
        complete = [record for record in records if record["state"] == "COMPLETE"]
        with self.connect() as db:
            row = db.execute("SELECT plan_json FROM hpo_runs WHERE run_id=?", (run_id,)).fetchone()
            direction = json.loads(row["plan_json"]).get("direction", "maximize")
            select_best = min if direction == "minimize" else max
            best = select_best(complete, key=lambda record: record["value"]) if complete else None
            db.executemany("""INSERT INTO hpo_trial_records VALUES(?,?,?) ON CONFLICT(run_id,number)
                              DO UPDATE SET record_json=excluded.record_json""",
                           [(run_id, record["number"], json.dumps(record, ensure_ascii=False, allow_nan=False)) for record in records])
            db.execute("""UPDATE hpo_runs SET completed_trials=?,failed_trials=?,pruned_trials=?,best_score=?,best_model=? WHERE run_id=?""",
                       (len(complete), sum(record["state"] == "FAIL" for record in records),
                        sum(record["state"] == "PRUNED" for record in records),
                        best["value"] if best else None, best["model_name"] if best else None, run_id))

    def finish(self, run_id, status, results_path=None, error=None):
        if status not in TERMINAL:
            raise ValueError("Expected terminal Run status")
        with self.connect() as db:
            # Cancel wins if requested during final fitting/evaluation.
            db.execute("""UPDATE hpo_runs SET status=CASE WHEN cancel_requested=1 AND ?='COMPLETED' THEN 'CANCELLED' ELSE ? END,
                          finished_at=?,results_path=?,error_json=? WHERE run_id=?""",
                       (status, status, utc_now(), results_path, json.dumps(error) if error else None, run_id))

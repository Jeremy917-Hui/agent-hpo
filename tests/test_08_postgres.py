"""Real PostgreSQL checks, enabled only with explicitly configured test databases."""

import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime

import optuna
import psutil
import pytest
from sklearn.datasets import make_classification

from app.models.registry import validate_model_params
from app.runs import RunStore, build_plan
from app.worker import ensure_worker
from test_00_foundation import isolated_settings
from test_03_baseline import ingest

APP_URL = os.environ.get("HPO_TEST_APP_DATABASE_URL")
OPTUNA_URL = os.environ.get("HPO_TEST_OPTUNA_STORAGE_URL")
pytestmark = pytest.mark.skipif(not APP_URL or not OPTUNA_URL, reason="isolated PostgreSQL databases not configured")


def wait_for(call, timeout=80):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = call()
        if result is not None and result is not False:
            return result
        time.sleep(.10)
    raise AssertionError("PostgreSQL validation timed out")


def selected_plan(count):
    settings = isolated_settings(app_database_url=APP_URL, optuna_storage_url=OPTUNA_URL, worker_count=count)
    settings.prepare()
    store = RunStore(settings)
    store.initialize()
    assert not store.has_queued() and store.active_worker() is None
    x, y = make_classification(n_samples=4500, n_features=12, n_informative=8, random_state=37)
    path = settings.tmp_dir / "parallel.csv"
    header = ",".join([f"x{i}" for i in range(x.shape[1])] + ["target"])
    content = (header + "\n" + "\n".join(",".join(map(str, [*row, label])) for row, label in zip(x, y))).encode()
    path.write_bytes(content)
    dataset = store.accept(path, path.name, len(content), hashlib.sha256(content).hexdigest())["dataset_id"]
    store.select_target(dataset, "target")
    plan = build_plan(settings, dataset, models=("RandomForestClassifier",), total_trials=12, metric="f1_macro",
                      fixed_parameters={"RandomForestClassifier": {"n_estimators": 150, "max_depth": 10,
                                                                    "class_weight": None}}, early_stopping_patience=None)
    return settings, store, plan


@pytest.mark.parametrize("count,fault", [(1, False), (2, False), (4, True), (8, False)])
def test_parallel_worker_allocation_and_recovery(count, fault):
    settings, store, plan = selected_plan(count)
    run_id = store.submit(plan)["run_id"]
    ensure_worker(settings)
    try:
        if fault:
            def active_pid():
                with store.connect() as db:
                    row = db.execute("SELECT pid FROM trial_workers WHERE run_id=? AND state='BUSY' LIMIT 1", (run_id,)).fetchone()
                return row["pid"] if row else None

            psutil.Process(wait_for(active_pid)).kill()

        def terminal():
            row = store.get(run_id)
            return row if row["status"] in {"COMPLETED", "FAILED"} else None

        run = wait_for(terminal)
        records = store.trial_records(run_id)
        assert run["status"] == "COMPLETED", (run["error"], records)
        assert len(records) == run["finished_trials"] == plan.total_trials
        assert len({row["number"] for row in records}) == plan.total_trials
        assert all(row["state"] in {"COMPLETE", "FAIL"} for row in records)
        workers = {row["worker_id"] for row in records}
        assert (len(workers) >= count if fault else len(workers) == count), workers
        assert all(row["worker_id"] for row in records)
        if count > 1:
            successful = [row for row in records if row["state"] == "COMPLETE"]
            assert any(a["worker_id"] != b["worker_id"]
                       and datetime.fromisoformat(a["started_at"]) < datetime.fromisoformat(b["finished_at"])
                       and datetime.fromisoformat(b["started_at"]) < datetime.fromisoformat(a["finished_at"])
                       for a in successful for b in successful)
        study = optuna.load_study(study_name=run["study_name"], storage=OPTUNA_URL)
        assert len(study.trials) == plan.total_trials
        assert sum(row["state"] == "FAIL" for row in records) == int(fault)
        if fault:
            assert any(row["state"] == "LOST" for row in store.trial_workers(run_id))
        print(f"workers={count} trials={len(records)} failed={run['failed_trials']} pid_fault={fault} run={run_id}")
    finally:
        store.stop_worker()
        wait_for(lambda: store.active_worker() is None, timeout=15)


def test_parallel_early_stopping_is_per_model():
    settings = isolated_settings(app_database_url=APP_URL, optuna_storage_url=OPTUNA_URL, worker_count=2)
    dataset_id = ingest(settings)
    store = RunStore(settings)
    store.initialize()
    models = ("LogisticRegression", "RandomForestClassifier")
    fixed = {name: validate_model_params(name) for name in models}
    plan = build_plan(settings, dataset_id, models=models, trials_per_model=6, early_stopping_patience=2,
                      fixed_parameters=fixed)
    run_id = store.submit(plan)["run_id"]
    ensure_worker(settings)
    try:
        run = wait_for(lambda: row if (row := store.get(run_id))["status"] in {"COMPLETED", "FAILED"} else None)
        assert run["status"] == "COMPLETED", run["error"]
        records = store.trial_records(run_id)
        assert all(row["state"] == "COMPLETE" for row in records)
        counts = Counter(row["model_name"] for row in records)
        assert set(counts) == set(models) and all(3 <= count <= 4 for count in counts.values())
        result = json.loads((store.folder(run_id) / run["results_path"]).read_text(encoding="utf-8"))
        assert result["completion_reason"] == "EARLY_STOPPING" and set(result["early_stopped_models"]) == set(models)
    finally:
        store.stop_worker()
        wait_for(lambda: store.active_worker() is None, timeout=15)


def test_parallel_cancellation_stops_new_claims():
    settings, store, plan = selected_plan(2)
    run_id = store.submit(plan)["run_id"]
    ensure_worker(settings)
    try:
        wait_for(lambda: any(row["state"] == "BUSY" for row in store.trial_workers(run_id)))
        store.cancel(run_id)
        wait_for(lambda: store.get(run_id)["status"] == "CANCELLED")
        ledger = store.trial_records(run_id)
        assert ledger and len(ledger) < plan.total_trials
        assert not any(row["state"] == "RUNNING" for row in ledger)
    finally:
        store.stop_worker()
        wait_for(lambda: store.active_worker() is None, timeout=15)

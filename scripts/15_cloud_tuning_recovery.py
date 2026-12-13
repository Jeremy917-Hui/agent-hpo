"""Compare a healthy cloud tuning Run and a Run with one scoped SSH interruption."""

import argparse
import hashlib
import json
import time
from contextlib import closing
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import psycopg
from psycopg import sql

course = import_module("10_course_experiments")
suite = import_module("12_tool_suite")

import psutil
from app.cloud_worker import WORKER_COMMAND, cloud_trial_workers, load_cloud_profile, profile_path
from app.config import Settings
from app.runs import RunStore, build_plan
from app.worker import ensure_worker, keep_queue_running


def scoped_url(url, schema):
    parts = urlsplit(url)
    connection_url = urlunsplit(parts._replace(scheme=parts.scheme.split("+")[0]))
    with closing(psycopg.connect(connection_url, connect_timeout=5)) as connection, connection.transaction():
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    parameters = dict(parse_qsl(parts.query, keep_blank_values=True))
    parameters["options"] = f"-csearch_path={schema}"
    return urlunsplit(parts._replace(query=urlencode(parameters)))


def interrupt_trial(store, run_id):
    receipts = cloud_trial_workers(store, run_id)
    with store.connect() as connection:
        active = connection.execute("SELECT worker_id,pid,trial_number FROM trial_workers "
                                    "WHERE run_id=? AND state='BUSY'", (run_id,)).fetchall()
    for row in active:
        if row["worker_id"] not in receipts:
            continue
        try:
            pid = row["pid"]
            for child in psutil.Process(pid).children():
                if (child.name().lower() in {"ssh.exe", "ssh"} and child.ppid() == pid
                        and child.cmdline()[-1:] == [WORKER_COMMAND]):
                    child.kill()
                    return {"worker_id": row["worker_id"], "claimed_trial": row["trial_number"],
                            "cloud_pid": receipts[row["worker_id"]]["worker_pid"]}
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return None


def exercise(settings, store, plan, *, fault):
    assert store.active_worker() is None and not store.has_queued()
    run_id = store.submit(plan)["run_id"]
    start = time.monotonic()
    print(f"{run_id} · {'SSH interruption' if fault else 'healthy'} · {plan.total_trials} Trials", flush=True)
    ensure_worker(settings)
    injection = first_progress = None
    next_progress = 15

    def observe():
        nonlocal injection, injected_at, first_progress, next_progress
        keep_queue_running(settings, store)
        run = store.get(run_id)
        finished = run["finished_trials"]
        if finished >= next_progress:
            print(f"{run_id} · {finished}/{plan.total_trials} terminal Trials", flush=True)
            next_progress = finished + 15
        if fault and injection is None and plan.total_trials // 3 <= finished < plan.total_trials // 2:
            injection = interrupt_trial(store, run_id)
            if injection:
                injected_at = time.monotonic()
                injection["completed_before"] = run["completed_trials"]
                print(f"{run_id} · interrupted test SSH child after {finished} Trials", flush=True)
        if injection and first_progress is None and run["completed_trials"] > injection["completed_before"]:
            first_progress = round(time.monotonic() - injected_at, 3)
        return run if run["status"] in course.TERMINAL else None

    injected_at = None
    try:
        run = course.wait_until(observe, timeout=plan.timeout_seconds + 240)
        ended = time.monotonic()
        elapsed = round(ended - start, 3)
        evidence = course.trial_evidence(store, run_id, plan.total_trials)
        ledger = store.trial_records(run_id)
        receipts = cloud_trial_workers(store, run_id)
        assert {r["worker_id"] for r in ledger} <= receipts.keys()
        if fault:
            assert injection and first_progress is not None
            affected = [r["number"] for r in ledger if r["worker_id"] == injection["worker_id"] and r["state"] == "FAIL"]
            assert affected and evidence["failed"] == len(affected)
            assert len(receipts) > plan.cloud_workers
            with store.connect() as connection:
                coordinator = connection.execute("SELECT coordinator_id FROM trial_workers WHERE worker_id=?",
                                                 (injection["worker_id"],)).fetchone()[0]
            assert run["worker_id"] == coordinator
            injection.update(failed_trial_numbers=affected, first_progress_seconds=first_progress,
                             terminal_seconds=round(ended - injected_at, 3))
        else:
            assert evidence["complete"] == plan.total_trials and len(receipts) == plan.cloud_workers
        result = json.loads((store.folder(run_id) / run["results_path"]).read_text(encoding="utf-8"))
        model_scores = {}
        for model in plan.models:
            trials = [row for row in ledger if row["model_name"] == model]
            complete = [row for row in trials if row["state"] == "COMPLETE"]
            assert len(trials) == plan.trial_budget.per_model
            model_scores[model] = {"budget": len(trials), "complete": len(complete),
                                   "baseline_ap": next(r["value"] for r in complete if r["is_baseline"]),
                                   "best_validation_ap": max(r["value"] for r in complete)}
        return {**evidence, "phase": "ssh_disconnect" if fault else "healthy", "wall_seconds": elapsed,
                "injection": injection, "cloud_worker_pids": {key: r["worker_pid"] for key, r in receipts.items()},
                "model_scores": model_scores, "best_model": result["best_model"], "trial_ledger": ledger,
                "test_ap": result["evaluations"]["optimized"]["test"]["metrics"]["average_precision"]}
    finally:
        store.stop_worker()
        course.wait_until(lambda: store.active_worker() is None, timeout=25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-csv", type=Path, required=True)
    parser.add_argument("--profile-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_sha = hashlib.sha256(args.bank_csv.read_bytes()).hexdigest()
    if source_sha != course.BANK_SHA256:
        parser.error("Expected the original UCI bank-full.csv.")
    root = args.output.resolve()
    root.mkdir()
    profile_root = args.profile_root.resolve()
    cloud = load_cloud_profile(Settings(project_root=profile_root, data_dir=profile_root / "data", log_dir=profile_root / "logs"))
    if cloud is None or cloud.worker_limit < 4:
        parser.error("The authorized cloud profile must have at least four CPU Worker slots.")
    settings = course.test_settings(root, postgres=True)
    schema = "cloud_tuning_" + uuid4().hex
    settings = replace(settings, app_database_url=scoped_url(settings.app_database_url, schema),
                       optuna_storage_url=scoped_url(settings.optuna_storage_url, schema))
    store = RunStore(settings)
    store.initialize()
    with profile_path(settings).open("x", encoding="utf-8") as output:
        output.write(cloud.model_dump_json())
    dataset = suite.prepare_dataset(settings, args.bank_csv, target="y", task_type="classification",
                                    delimiter=";", exclude={"duration"}, source_sha=source_sha)
    models = ("XGBClassifier", "LGBMClassifier", "HistGradientBoostingClassifier")
    plan = build_plan(settings, dataset["id"], models=models, total_trials=90, metric="average_precision",
                      timeout_seconds=900, trials_per_model=30, early_stopping_patience=None)
    plan = plan.model_copy(update={"cloud_target": cloud.target, "cloud_workers": 4})
    metadata = {"cloud_instance": cloud.target.instance_id, "dataset": dataset, "plan": plan.model_dump(mode="json"),
                "postgres_schema": schema, "repeats_per_phase": 1}
    course.write_json(root / "config.json", metadata)
    results = []
    for fault in (False, True):
        result = exercise(settings, store, plan, fault=fault)
        results.append(result)
        with (root / "runs.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
    course.write_json(root / "measurements.json", {**metadata, "runs": results})
    print(root / "measurements.json", flush=True)


if __name__ == "__main__":
    main()

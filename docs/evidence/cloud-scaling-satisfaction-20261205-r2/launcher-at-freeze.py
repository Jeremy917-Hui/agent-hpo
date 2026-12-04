"""Measure fixed cloud Trial throughput with 1, 2, 4, and 8 Workers."""

import argparse
from collections import Counter
from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
from uuid import uuid4

import optuna

course = import_module("10_course_experiments")
recovery = import_module("15_cloud_tuning_recovery")
benchmark = import_module("17_run_benchmark")

from app.baseline import write_json
from app.cloud_worker import cloud_trial_workers, load_cloud_profile, profile_path
from app.config import Settings
from app.hpo import storage_url
from app.models.base import ExecutionConfig
from app.runs import RunStore, build_plan
from app.worker import keep_queue_running


def measure(store, plan, output):
    assert not store.has_queued() and store.active_worker() is None
    output.mkdir()
    write_json(output / "plan.json", plan.model_dump(mode="json"))
    started = time.monotonic()
    run_id = store.submit(plan)["run_id"]
    write_json(output / "queued.json", {"run_id": run_id})
    print(output.name, run_id, flush=True)

    def terminal():
        keep_queue_running(store.settings, store)
        run = store.get(run_id)
        return run if run["status"] in course.TERMINAL else None

    try:
        run = course.wait_until(terminal, timeout=plan.timeout_seconds + 120)
        wall = time.monotonic() - started
        rows = store.trial_records(run_id)
        write_json(output / "trials.json", rows)
        study = optuna.load_study(study_name=run["study_name"], storage=storage_url(store.settings))
        app = [(r["number"], r["state"], r["value"]) for r in rows]
        optuna_rows = [(r.number, r.state.name, r.value) for r in study.get_trials()]
        fits = [row["cloud_fit"] for row in rows if row.get("cloud_fit")]
        events = sorted((fit[field], delta) for fit in fits
                        for field, delta in (("started_at", 1), ("finished_at", -1)))
        active = peak = 0
        for _, delta in events:
            active += delta
            peak = max(peak, active)
        span = events[-1][0] - events[0][0] if events else None
        states = Counter(row["state"] for row in rows)
        receipts = cloud_trial_workers(store, run_id)
        rss = [r["prepare_peak_rss_bytes"] for r in receipts.values()
               if r.get("prepare_peak_rss_bytes") is not None]
        outcome = {
            "run_id": run_id, "status": run["status"], "error": run["error"],
            "workers": plan.cloud_workers, "budget": plan.total_trials, "wall_seconds": wall,
            "fit_window_seconds": span, "completed": states["COMPLETE"], "failed": states["FAIL"],
            "trials_per_second": states["COMPLETE"] / wall,
            "peak_fit_concurrency": peak, "worker_count_observed": len({r["worker_pid"] for r in fits}),
            "max_worker_prepare_rss_bytes": max(rss, default=None),
            "ledger_matches_optuna": app == optuna_rows, "numbering_complete": [r[0] for r in app] == list(range(plan.total_trials)),
        }
        write_json(output / "outcome.json", outcome)
        print(json.dumps(outcome, ensure_ascii=False), flush=True)
        return outcome
    finally:
        store.stop_worker()
        course.wait_until(lambda: store.active_worker() is None, timeout=25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=int, required=True)
    parser.add_argument("--profile-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    root = args.work.resolve()
    output = args.output.resolve()
    root.mkdir()
    output.mkdir()
    settings = replace(Settings.load(), project_root=root, data_dir=root / "data",
                       log_dir=root / "logs", worker_count=1)
    urls = (settings.app_database_url, settings.optuna_storage_url)
    endpoints = [urlsplit(url) for url in urls]
    if any(not endpoint.scheme.startswith("postgresql") for endpoint in endpoints) or urls[0] == urls[1]:
        parser.error("Separate PostgreSQL App and Optuna connections are required.")
    schema = "worker_scaling_" + uuid4().hex
    settings = replace(settings, app_database_url=recovery.scoped_url(urls[0], schema),
                       optuna_storage_url=recovery.scoped_url(urls[1], schema))
    settings.prepare()
    profile = load_cloud_profile(replace(settings, data_dir=args.profile_root.resolve() / "data"))
    if profile is None or profile.target.instance_id != args.instance or profile.worker_limit < 8:
        parser.error("The selected instance must have an authorized eight-Worker profile.")
    with profile_path(settings).open("x", encoding="utf-8") as handle:
        handle.write(profile.model_dump_json())

    name = "santander-customer-satisfaction"
    task = benchmark.read_json(benchmark.DATA)["tasks"][name]
    task["task_type"] = "classification"
    store = RunStore(settings)
    store.initialize()
    data = benchmark.register(store, name, task)
    model = "XGBClassifier"
    plan = build_plan(
        settings, data["id"], models=(model,), total_trials=8, trials_per_model=8,
        metric="roc_auc", timeout_seconds=900, early_stopping_patience=None,
        fixed_parameters={model: {"n_estimators": 80, "max_depth": 4, "learning_rate": .1,
                                   "colsample_bytree": 1., "reg_lambda": 1., "min_child_weight": 1.}},
        execution=ExecutionConfig(cpu_threads=1, memory_limit_mb=4096, random_seed=2021),
    ).model_copy(update={"cloud_target": profile.target, "cloud_workers": 1})
    pilot = measure(store, plan, output / "pilot")
    if (pilot["status"], pilot["completed"], pilot["ledger_matches_optuna"], pilot["peak_fit_concurrency"]) != (
        "COMPLETED", plan.total_trials, True, 1
    ):
        raise RuntimeError("The one-Worker pilot did not verify the fixed workload.")
    counts = (1, 2, 4, 8)
    config = {"task": name, "agent_input": task["agent_input"], "instance_id": args.instance,
              "cpu_slots": profile.cpu_slots, "memory_mib": profile.memory_mib, "cloud_release": profile.release,
              "repeats": args.repeats, "counts": counts, "code_sha256": benchmark.fingerprint(Path(__file__)),
              "plan": plan.model_dump(mode="json")}
    write_json(output / "config.json", config)
    for block in range(args.repeats):
        offset = block % len(counts)
        for workers in counts[offset:] + counts[:offset]:
            current = plan.model_copy(update={"cloud_workers": workers})
            measure(store, current, output / f"block-{block + 1:02d}-workers-{workers}")


if __name__ == "__main__":
    main()

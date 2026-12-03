"""Repeatable local experiments. PostgreSQL modes use designated test databases only."""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import select
import socket
import socketserver
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna
import psutil
from sklearn.datasets import make_classification

from app.agent.config import AgentSettings
from app.agent.contracts import AgentRequest
from app.agent.mcp_client import connect_mcp
from app.agent.qwen import QwenClient
from app.agent.react import run_agent
from app.agent.tools import ToolService
from app.baseline import iris_demo, write_json
from app.config import SOURCE_ROOT, Settings
from app.runs import RunStore, build_plan
from app.worker import ensure_worker, keep_queue_running


TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}
COUNTS = (1, 2, 4, 8)


def wait_until(predicate, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(.15)
    raise TimeoutError("实验状态未在时限内到达。保留了实验目录和日志。")


def environment():
    return {"os": platform.platform(), "cpu": platform.processor(), "physical_cores": psutil.cpu_count(False),
            "logical_cpus": psutil.cpu_count(), "memory_gib": round(psutil.virtual_memory().total / 1024**3, 2),
            "python": platform.python_version(), "optuna": optuna.__version__}


def test_settings(root, postgres=False):
    settings = Settings(project_root=root, data_dir=root / "data", log_dir=root / "logs")
    if postgres:
        urls = [os.environ.get(key, "") for key in ("HPO_TEST_APP_DATABASE_URL", "HPO_TEST_OPTUNA_STORAGE_URL")]
        paths = [urlsplit(url).path.rsplit("/", 1)[-1] for url in urls]
        if not all("test" in name.lower() for name in paths) or paths[0] == paths[1]:
            raise ValueError("需要显式配置两个独立、数据库名中含 test 的 PostgreSQL URL。")
        settings = replace(settings, app_database_url=urls[0], optuna_storage_url=urls[1])
    settings.prepare()
    return settings


def workload(settings, trials=24, search=False, rows=6400):
    store = RunStore(settings)
    store.initialize()
    features, target = make_classification(n_samples=rows, n_features=12, n_informative=8, random_state=37)
    path = settings.tmp_dir / f"workload_{uuid4().hex}.csv"
    header = ",".join([f"x{i}" for i in range(features.shape[1])] + ["target"])
    body = "\n".join(",".join([*(f"{x:.9g}" for x in values), str(label)]) for values, label in zip(features, target))
    content = f"{header}\n{body}\n".encode()
    path.write_bytes(content)
    dataset = store.accept(path, "worker-benchmark.csv", len(content), hashlib.sha256(content).hexdigest())["dataset_id"]
    store.select_target(dataset, "target")
    parameters = {"n_estimators": 120}
    if not search:
        parameters.update(max_depth=10, min_samples_split=2, min_samples_leaf=1, max_features="sqrt", class_weight=None)
    plan = build_plan(settings, dataset, models=("RandomForestClassifier",), total_trials=trials, metric="f1_macro",
                      timeout_seconds=300, fixed_parameters={"RandomForestClassifier": parameters})
    return store, plan


def trial_evidence(store, run_id, budget):
    run = store.get(run_id)
    ledger = store.trial_records(run_id)
    assert run["status"] == "COMPLETED", run["error"]
    assert len(ledger) == budget and {row["number"] for row in ledger} == set(range(budget)), ledger
    assert run["finished_trials"] == budget and all(row["state"] in {"COMPLETE", "FAIL", "PRUNED"} for row in ledger)
    study = optuna.load_study(study_name=run["study_name"], storage=store.settings.optuna_storage_url)
    assert [(trial.number, trial.state.name) for trial in study.trials] == [(row["number"], row["state"]) for row in ledger]
    return {"run_id": run_id, "study_name": run["study_name"], "status": run["status"], "budget": budget,
            "complete": run["completed_trials"], "failed": run["failed_trials"], "duplicates": 0, "over_budget": 0,
            "trials": [{key: row[key] for key in ("number", "state", "worker_id", "started_at", "finished_at", "fit_seconds")} for row in ledger]}


def worker_benchmark(settings, repeats):
    output = []
    # Rotate the order so load drift affects different configurations in each block.
    for repetition in range(repeats + 1):
        search = repetition == repeats
        for count in (1, 4, 8) if search else COUNTS[repetition % 4:] + COUNTS[:repetition % 4]:
            run_settings = replace(settings, worker_count=count)
            store, plan = workload(run_settings, trials=16 if search else 24, search=search)
            assert store.active_worker() is None and not store.has_queued()
            run_id = store.submit(plan)["run_id"]
            cpu_before = psutil.cpu_times()
            start, min_memory = time.perf_counter(), psutil.virtual_memory().available
            ensure_worker(run_settings)

            def sample():
                nonlocal min_memory
                min_memory = min(min_memory, psutil.virtual_memory().available)
                return store.get(run_id)["status"] in TERMINAL

            try:
                wait_until(sample, timeout=320)
                seconds = time.perf_counter() - start
                evidence = trial_evidence(store, run_id, plan.total_trials)
                assert evidence["complete"] == plan.total_trials
                assert len({row["worker_id"] for row in evidence["trials"]}) == count
                result = {"workers": count, "block": repetition + 1, "mode": "tpe" if search else "fixed",
                          "seconds": round(seconds, 3), "throughput": round(plan.total_trials / seconds, 4),
                          "baseline_to_terminal": "coordinator startup, optimization and final model fit",
                          "dataset_sha256": plan.dataset_sha256, "min_available_gib": round(min_memory / 1024**3, 2),
                          "system_cpu_user_delta_s": round(psutil.cpu_times().user - cpu_before.user, 2), **evidence}
                output.append(result)
                print(json.dumps({key: value for key, value in result.items() if key != "trials"}), flush=True)
                # Keep completed blocks after a failed or interrupted measurement.
                with (settings.project_root / "worker-runs.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result) + "\n")
            finally:
                store.stop_worker()
                wait_until(lambda: store.active_worker() is None, timeout=25)
    return output


class DropProxy(socketserver.ThreadingTCPServer):
    daemon_threads = True


@contextmanager
def database_proxy(host, port):
    offline = Event()

    class Relay(socketserver.BaseRequestHandler):
        def handle(self):
            if offline.is_set():
                return
            try:
                with socket.create_connection((host, port), timeout=3) as upstream:
                    while not offline.is_set():
                        active, _, _ = select.select((self.request, upstream), (), (), .05)
                        for source in active:
                            data = source.recv(65536)
                            if not data:
                                return
                            (upstream if source is self.request else self.request).sendall(data)
            except OSError:
                return

    with DropProxy(("127.0.0.1", 0), Relay) as proxy:
        thread = Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            yield proxy.server_address[1], offline
        finally:
            proxy.shutdown()
            thread.join()


def proxy_url(url, port):
    original = urlsplit(url)
    credentials = original.netloc.rpartition("@")[0]
    authority = f"{credentials}@127.0.0.1:{port}" if credentials else f"127.0.0.1:{port}"
    return urlunsplit(original._replace(netloc=authority))


def worker_fault(settings, kind):
    settings = replace(settings, worker_count=4)
    store, plan = workload(settings, trials=16, rows=7800)
    assert store.active_worker() is None and not store.has_queued()
    db = urlsplit(settings.app_database_url)
    optuna_db = urlsplit(settings.optuna_storage_url)
    assert (db.hostname, db.port) == (optuna_db.hostname, optuna_db.port)
    with database_proxy(db.hostname, db.port or 5432) as (port, offline):
        routed = replace(settings, app_database_url=proxy_url(settings.app_database_url, port),
                         optuna_storage_url=proxy_url(settings.optuna_storage_url, port)) if kind == "postgres" else settings
        supervisor_store = RunStore(routed)
        run_id = store.submit(plan)["run_id"]
        ensure_worker(routed)

        def active():
            with store.connect() as connection:
                return connection.execute("SELECT pid,worker_id,coordinator_id,trial_number FROM trial_workers "
                                          "WHERE run_id=? AND state='BUSY' LIMIT 1", (run_id,)).fetchone()

        def status():
            # Observe on the control connection without calling the recovery-triggering GET path.
            with store.connect() as connection:
                return connection.execute("SELECT status,worker_id,completed_trials FROM hpo_runs WHERE run_id=?", (run_id,)).fetchone()

        timeline = []

        def stamp(event, **fields):
            timeline.append({"event": event, "seconds_after_injection": round(time.monotonic() - started, 3), **fields})

        try:
            worker = active_row = wait_until(active, timeout=50)
            started = time.monotonic()
            stamp("injected", kind=kind, worker_id=worker["worker_id"], trial=worker["trial_number"])
            if kind == "postgres":
                offline.set()
                # Both databases drop established connections and refuse new ones for four seconds.
                time.sleep(4)
                offline.clear()
                stamp("connection_restored")
            else:
                psutil.Process(worker["pid"]).kill()
            original_count = status()["completed_trials"]
            first_progress = False
            next_supervision = time.monotonic()

            def observe():
                nonlocal first_progress, next_supervision
                if time.monotonic() >= next_supervision:
                    keep_queue_running(routed, supervisor_store)
                    next_supervision = time.monotonic() + 2
                row = status()
                if not first_progress and row["completed_trials"] > original_count:
                    first_progress = True
                    stamp("next_completed_trial", completed=row["completed_trials"])
                return row if row["status"] in TERMINAL else None

            final = wait_until(observe)
            stamp("terminal", status=final["status"], coordinator=final["worker_id"])
            evidence = trial_evidence(store, run_id, plan.total_trials)
            assert evidence["failed"] >= 1
            if kind == "postgres":
                assert final["worker_id"] != active_row["coordinator_id"], timeline
            lost = [row for row in store.trial_workers(run_id) if row["state"] == "LOST"]
            assert lost
            return {"kind": kind, "original_coordinator": active_row["coordinator_id"], "lost_workers": len(lost),
                    "timeline": timeline, **evidence}
        finally:
            offline.clear()
            store.stop_worker()
            wait_until(lambda: store.active_worker() is None, timeout=25)


async def mcp_benchmark(settings, iterations):
    store = RunStore(settings)
    store.initialize()
    dataset = iris_demo(settings)
    service = ToolService(settings, dataset)
    scenarios = [("list_models", {"task_type": "classification"}), ("get_model_spec", {"model_name": "LogisticRegression"})]
    cold, rows = [], []
    for _ in range(5):
        start = time.perf_counter_ns()
        async with connect_mcp(settings, dataset) as runtime:
            cold.append((time.perf_counter_ns() - start) / 1e6)
    async with connect_mcp(settings, dataset) as runtime:
        checks = {"discovery": sorted(runtime.definitions),
                  "invalid_schema": (await runtime.invoke("get_model_spec", {"model_name": 3}, request_id="bench", tool_call_id="invalid")).error.code,
                  "unknown_tool": (await runtime.invoke("unregistered", {}, request_id="bench", tool_call_id="unknown")).error.code}
        assert checks["invalid_schema"] == "INVALID_TOOL_ARGUMENTS" and checks["unknown_tool"] == "TOOL_NOT_FOUND"
        for name, payload in scenarios:
            reference = service.invoke(name, payload)
            for attempt in range(-10, iterations):
                for path in (("direct", "mcp") if attempt % 2 else ("mcp", "direct")):
                    start = time.perf_counter_ns()
                    reply = (service.invoke(name, payload) if path == "direct" else
                             await runtime.invoke(name, payload, request_id="bench", tool_call_id=f"{name}-{attempt}"))
                    duration = (time.perf_counter_ns() - start) / 1e6
                    if attempt >= 0:
                        rows.append({"tool": name, "path": path, "index": attempt, "ms": round(duration, 5),
                                     "matches": reply.ok and reply == reference, "error": reply.error.code if reply.error else None})
    return {"cold_ms": cold, "validation": checks, "samples": rows}


async def llm_timing(settings):
    store = RunStore(settings)
    store.initialize()
    model_settings = AgentSettings.load()
    request = AgentRequest(dataset_id=iris_demo(settings),
                           message="Iris target 分类，对比逻辑回归和随机森林，共 8 个 Trial，使用 Macro F1。")
    start = time.perf_counter()
    async with QwenClient(model_settings) as client:
        result = await run_agent(request, client, settings, model_settings)
    assert result.status == "PLAN_READY", result.status
    return {"model": model_settings.model, "status": result.status, "planning_ms": round((time.perf_counter()-start)*1000, 3),
            "model_ms": [row["duration_ms"] for row in result.trace if row["event"] == "model_response"],
            "tools_ms": [row["duration_ms"] for row in result.trace if row["event"] == "tool_result"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("mcp", "workers", "fault", "llm"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--calls", type=int, default=200)
    args = parser.parse_args()
    if args.repeats < 1 or args.calls < 1:
        parser.error("repeats 和 calls 都须至少为 1。")
    root = SOURCE_ROOT / "tmp" / f"course_{args.mode}_{uuid4().hex}"
    settings = test_settings(root, postgres=args.mode in {"workers", "fault"})
    print(f"Evidence directory: {root}", flush=True)
    if args.mode == "mcp":
        results = asyncio.run(mcp_benchmark(settings, args.calls))
    elif args.mode == "llm":
        results = asyncio.run(llm_timing(settings))
    elif args.mode == "fault":
        results = []
        for kind in ("worker_exit", "postgres"):
            result = worker_fault(settings, kind)
            results.append(result)
            print(json.dumps({key: value for key, value in result.items() if key != "trials"}), flush=True)
    else:
        results = worker_benchmark(settings, args.repeats)
    write_json(root / "measurements.json", {"environment": environment(), "mode": args.mode, "results": results})
    if args.mode == "mcp":
        print(f"MCP warm samples={len(results['samples'])} cold P50={statistics.median(results['cold_ms']):.1f} ms")
    print(root / "measurements.json")


if __name__ == "__main__":
    main()

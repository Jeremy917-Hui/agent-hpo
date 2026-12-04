"""Repeatable local experiments. PostgreSQL modes use designated test databases only."""

import argparse
import asyncio
import csv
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
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlsplit, urlunsplit
from unittest.mock import AsyncMock, patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna
import psutil
from sklearn.datasets import make_classification

from app.agent.config import AgentSettings
from app.agent.contracts import AgentRequest, ToolReply, json_text
from app.agent.demo import DEMO_MESSAGE
from app.agent.mcp_client import connect_mcp
from app.agent.qwen import AssistantTurn, QwenClient
from app.agent.react import run_agent
from app.agent.tools import ToolService
from app.baseline import iris_demo, write_json
from app.cloud_worker import cloud_trial_workers, load_cloud_profile, profile_path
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
                      timeout_seconds=300, fixed_parameters={"RandomForestClassifier": parameters},
                      early_stopping_patience=None)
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


BANK_SHA256 = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"
BANK_FIXED_MODEL = "XGBClassifier"
BANK_FIXED = {"n_estimators": 320, "learning_rate": 0.08, "max_depth": 9, "colsample_bytree": 1.0,
              "min_child_weight": 1.0, "reg_lambda": 1.0}


def bank_benchmark(settings, csv_path, repeats, cloud_instance, tune, worker_counts):
    raw = csv_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BANK_SHA256:
        raise ValueError("请提供 UCI bank.zip 里的原始 bank-full.csv（需要匹配登记的 SHA256）。")
    store = RunStore(settings)
    store.initialize()
    derived = settings.tmp_dir / "bank-benchmark.csv"
    # 'duration' is known only after the call and would leak information in a pre-call prediction.
    with csv_path.open(encoding="utf-8-sig", newline="") as source, derived.open("x", encoding="utf-8", newline="") as out:
        reader = csv.reader(source, delimiter=";")
        header = next(reader)
        drop = header.index("duration")
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header[:drop] + header[drop + 1:])
        writer.writerows(row[:drop] + row[drop + 1:] for row in reader)
    content = derived.read_bytes()
    dataset = store.accept(derived, derived.name, len(content), hashlib.sha256(content).hexdigest())
    store.select_target(dataset["dataset_id"], "y")
    cloud = None
    if cloud_instance is not None:
        cloud = load_cloud_profile(Settings.load())
        if cloud is None or cloud.target.instance_id != cloud_instance or cloud.worker_limit < max(worker_counts):
            raise ValueError("指定的云端实例必须已连接且支持所选 Worker 数。")
        # The isolated experiment keeps the same scoped key and host verification.
        with profile_path(settings).open("x", encoding="utf-8") as destination:
            destination.write(cloud.model_dump_json())
    models = ("HistGradientBoostingClassifier", "XGBClassifier", "LGBMClassifier") if tune else (BANK_FIXED_MODEL,)
    fixed = {} if tune else {BANK_FIXED_MODEL: BANK_FIXED}
    plan = build_plan(settings, dataset["dataset_id"], models=models, total_trials=24 if tune else 16,
                      metric="average_precision", timeout_seconds=900, fixed_parameters=fixed,
                      trials_per_model=8 if tune else 16, early_stopping_patience=None)
    output = []
    for block in range(repeats):
        offset = block % len(worker_counts)
        counts = worker_counts[offset:] + worker_counts[:offset]
        for count in counts:
            active_plan = plan if cloud is None else plan.model_copy(update={"cloud_target": cloud.target, "cloud_workers": count})
            run_settings = replace(settings, worker_count=count if cloud is None else 1)
            assert store.active_worker() is None and not store.has_queued()
            run_id = store.submit(active_plan)["run_id"]
            print(f"Bank run {run_id}, block {block + 1}, workers={count}", flush=True)
            start = time.perf_counter()
            ensure_worker(run_settings)
            try:
                wait_until(lambda: store.get(run_id)["status"] in TERMINAL, timeout=1200)
                seconds = time.perf_counter() - start
                evidence = trial_evidence(store, run_id, plan.total_trials)
                assert evidence["complete"] == plan.total_trials
                run = store.get(run_id)
                ledger = store.trial_records(run_id)
                start_at = min(datetime.fromisoformat(trial["started_at"]) for trial in ledger)
                end_at = max(datetime.fromisoformat(trial["finished_at"]) for trial in ledger)
                span = (end_at - start_at).total_seconds()
                model_scores = {}
                for name in models:
                    scores = [row["value"] for row in ledger if row["model_name"] == name]
                    model_scores[name] = {"trials": len(scores), "best_validation_ap": max(scores)}
                remote = cloud_trial_workers(store, run_id) if cloud else {}
                trials_per_worker = Counter(row["worker_id"] for row in ledger)
                assert len(trials_per_worker) == count
                if cloud:
                    assert set(trials_per_worker) <= remote.keys()
                final = json.loads((store.folder(run_id) / run["results_path"]).read_text(encoding="utf-8"))
                evidence.update(block=block + 1, workers=count, wall_seconds=round(seconds, 3),
                                trial_span_seconds=round(span, 3), throughput=round(plan.total_trials / seconds, 4),
                                trial_count_by_worker=dict(trials_per_worker),
                                remote_worker_pids=[remote[worker]["worker_pid"] for worker in trials_per_worker] if cloud else [],
                                model_scores=model_scores, best_validation_ap=run["best_score"], best_model=run["best_model"],
                                test_ap=final["evaluations"]["optimized"]["test"]["metrics"]["average_precision"])
                with (settings.project_root / "bank-runs.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(evidence) + "\n")
                output.append(evidence)
                print(json.dumps({key: value for key, value in evidence.items() if key != "trials"}), flush=True)
            finally:
                store.stop_worker()
                wait_until(lambda: store.active_worker() is None, timeout=25)
    return {"source_sha256": BANK_SHA256, "dataset_sha256": plan.dataset_sha256, "rows": dataset["row_count"],
            "columns": dataset["column_count"], "excluded_features": ["duration"], "metric": plan.metric,
            "seed": plan.execution.random_seed, "fixed_parameters": fixed, "trials": plan.total_trials,
            "cloud": {"instance_id": cloud.target.instance_id, "cpu_slots": cloud.cpu_slots,
                      "memory_mib": cloud.memory_mib} if cloud else None,
            "versions": {package: version(package) for package in ("scikit-learn", "xgboost-cpu", "lightgbm")}, "runs": output}


def approval_benchmark(settings):
    from fastapi.testclient import TestClient
    from app.agent.contracts import PendingPlan, plan_hash
    from app.main import create_app
    from app.models.base import ExecutionConfig
    from app.runs import CloudTarget

    settings = replace(settings, operator_token="course-approval-operator", viewer_token="course-approval-viewer")
    app = create_app(settings)
    operator = {"Authorization": "Bearer course-approval-operator"}
    viewer = {"Authorization": "Bearer course-approval-viewer"}
    evidence = []
    # Observe approval, queue changes, and auditing with no provisioning or training side effects.
    with patch("app.experiment_api.ensure_worker"), patch("app.main.keep_queue_running"), TestClient(app) as client:
        dataset_id = iris_demo(settings)
        base = build_plan(settings, dataset_id, total_trials=8, execution=ExecutionConfig(memory_limit_mb=512))
        comparisons = (
            ("low_budget", base, True),
            ("trial_boundary", base.model_copy(update={"total_trials": 12}), True),
            ("exceeds_trial_boundary", base.model_copy(update={"total_trials": 13}), False),
            ("memory_exceeds_512_mib", base.model_copy(update={"execution": ExecutionConfig(memory_limit_mb=513)}), False),
            ("long_run", base.model_copy(update={"timeout_seconds": 601}), False),
            ("cloud_target", base.model_copy(update={"cloud_target": CloudTarget(instance_id=1, label="Fixture")}), False),
            ("expanded_search", build_plan(settings, dataset_id, total_trials=8,
                 execution=ExecutionConfig(memory_limit_mb=512),
                 search_space_overrides={"LogisticRegression": {"C": {"low": 0.00001, "high": 1000}}}), False),
        )

        def submit(case, policy, plan, expected, *, automatic=True, role=operator, wrong_hash=False,
                   stale_version=False, expired=False, expected_error=None):
            from app.orchestrator import PLAN_LIFETIME

            lifetime = timedelta(seconds=-1) if expired else PLAN_LIFETIME
            with patch("app.orchestrator.PLAN_LIFETIME", lifetime):
                versioned = app.state.runs.save_plan(PendingPlan(run_plan=plan, plan_hash=plan_hash(plan)),
                                                    "local-operator", policy=policy)
            url = f"/api/experiments/plans/{versioned['plan_id']}/approve"
            headers = {**role, "Idempotency-Key": uuid4().hex}
            body = {"version": versioned["version"] + int(stale_version),
                    "plan_hash": "0" * 64 if wrong_hash else versioned["plan_hash"],
                    "automatic": automatic}
            before = len(client.get("/api/runs").json()["runs"])
            response = client.post(url, headers=headers, json=body)
            status = response.status_code
            assert status == expected, (case, response.text)
            error = response.json().get("error", {}).get("code")
            if expected_error is not None:
                assert error == expected_error, (case, error)
            record = {"case": case, "requested_policy": policy, "effective_policy": versioned["effective_policy"],
                      "automatic": automatic, "status": status, "error": error}
            if status == 202:
                run_id = response.json()["run_id"]
                replay = client.post(url, headers=headers, json=body)
                assert replay.status_code == 202 and replay.json()["run_id"] == run_id
                audit = client.get(f"/api/runs/{run_id}").json()["approval"]
                record.update(run_id=run_id, replay_reuses_run=True, audit=audit["approved_via"])
            record["new_runs"] = len(client.get("/api/runs").json()["runs"]) - before
            assert record["new_runs"] == (status == 202)
            evidence.append(record)

        for case, plan, auto in comparisons:
            submit(case, "manual", plan, 409)
            submit(case, "automatic", plan, 202 if auto else 409)
        submit("operator_confirms_high_budget", "automatic", comparisons[2][1], 202, automatic=False)
        submit("viewer_cannot_approve", "automatic", base, 403, role=viewer)
        submit("wrong_plan_hash", "automatic", base, 409, wrong_hash=True)
        submit("missing_operator_token", "automatic", base, 401, role={})
        submit("stale_plan_version", "automatic", base, 409, stale_version=True, expected_error="PLAN_VERSION_CONFLICT")
        submit("expired_plan", "automatic", base, 409, expired=True, expected_error="PLAN_EXPIRED")
    return {"dispatched_training": False, "cases": evidence}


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
            original_count = status()["completed_trials"]
            started = time.monotonic()
            stamp("injected", kind=kind, worker_id=worker["worker_id"], trial=worker["trial_number"],
                  completed_before=original_count)
            if kind == "postgres":
                offline.set()
                # Both databases drop established connections and refuse new ones for four seconds.
                time.sleep(4)
                offline.clear()
                stamp("connection_restored")
            else:
                psutil.Process(worker["pid"]).kill()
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


async def mcp_benchmark(settings, iterations, compare_schema=False):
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
        async def invoke(path, name, arguments, call_id):
            if path == "direct":
                return service.invoke(name, arguments)
            if path == "mcp_sdk":
                response = await runtime.session.call_tool(name, arguments)
                return ToolReply.model_validate(response.structured_content)
            return await runtime.invoke(name, arguments, request_id="bench", tool_call_id=call_id)

        checks = {"discovery": sorted(runtime.definitions),
                  "invalid_schema": (await runtime.invoke("get_model_spec", {"model_name": 3}, request_id="bench", tool_call_id="invalid")).error.code,
                  "unknown_tool": (await runtime.invoke("unregistered", {}, request_id="bench", tool_call_id="unknown")).error.code}
        assert checks["invalid_schema"] == "INVALID_TOOL_ARGUMENTS" and checks["unknown_tool"] == "TOOL_NOT_FOUND"
        if compare_schema:
            preflight = []
            counted = AsyncMock(wraps=runtime.session.call_tool)
            with patch.object(runtime.session, "call_tool", counted):
                for path in ("direct", "mcp_sdk", "mcp"):
                    for name, arguments in (("get_model_spec", {"model_name": 3}), ("unregistered", {})):
                        before = counted.await_count
                        reply = await invoke(path, name, arguments, f"probe-{name}")
                        assert not reply.ok
                        preflight.append({"path": path, "tool": name, "code": reply.error.code,
                                          "mcp_calls": counted.await_count - before})
            checks["client_schema_probe"] = preflight
        paths = ("direct", "mcp_sdk", "mcp") if compare_schema else ("direct", "mcp")
        for name, payload in scenarios:
            reference = service.invoke(name, payload)
            for attempt in range(-10, iterations):
                order = attempt % len(paths)
                for path in paths[order:] + paths[:order]:
                    start = time.perf_counter_ns()
                    reply = await invoke(path, name, payload, f"{name}-{attempt}")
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


class FirstErrorModel:
    """Replay one known bad call, then give the live model the assigned feedback."""

    def __init__(self, client, tool, arguments, structured):
        self.client, self.tool, self.arguments, self.structured = client, tool, arguments, structured

    async def complete(self, messages, tools):
        if len(messages) == 2:
            return AssistantTurn.model_validate({"tool_calls": [{
                "id": "first-error-fixture", "type": "function",
                "function": {"name": self.tool, "arguments": json_text(self.arguments)},
            }]})
        if not self.structured:
            generic = json_text({"ok": False, "data": None, "error": {"message": "工具调用未成功。"}})
            messages = [{**message, "content": generic} if message.get("tool_call_id") == "first-error-fixture"
                        else message for message in messages]
        return await self.client.complete(messages, tools)


async def feedback_benchmark(settings, repeats):
    """Compare recovery from the same first failure with and without error details."""
    store = RunStore(settings)
    store.initialize()
    model_settings = AgentSettings.load()
    request = AgentRequest(dataset_id=iris_demo(settings), message=DEMO_MESSAGE)
    cases = (
        ("parameter_type", "get_model_spec", {"model_name": 7}, "INVALID_TOOL_ARGUMENTS"),
        ("unknown_tool", "lookup_models", {}, "TOOL_NOT_FOUND"),
        ("unknown_model", "get_model_spec", {"model_name": "UnlistedClassifier"}, "MODEL_NOT_FOUND"),
        ("metric_mismatch", "validate_model_config", {"model_name": "LogisticRegression", "task_type": "classification",
          "metrics": ["rmse"]}, "UNSUPPORTED_METRIC"),
    )
    runs, usage = [], []

    async def read_usage(response):
        await response.aread()
        if not response.is_success:
            return
        try:
            payload = response.json()
        except ValueError:
            return  # The model client handles malformed responses.
        reported = payload.get("usage") if isinstance(payload, dict) else None
        usage.append({key: reported[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                      if isinstance(reported, dict) and type(reported.get(key)) is int})

    async with QwenClient(model_settings) as client:
        client.http.event_hooks["response"].append(read_usage)
        for repeat in range(1, repeats + 1):
            for index, (case, tool, arguments, expected) in enumerate(cases):
                order = (False, True) if (repeat + index) % 2 else (True, False)
                for structured in order:
                    usage.clear()
                    started = time.perf_counter()
                    result = await run_agent(request, FirstErrorModel(client, tool, arguments, structured), settings, model_settings)
                    elapsed = time.perf_counter() - started
                    actions = [item for item in result.trace if item["event"] == "tool_result"]
                    first_error = (actions[0]["result"].get("error") or {}).get("code") if actions else None
                    assert first_error == expected, (case, first_error, expected)
                    plan = result.plan.run_plan if result.plan else None
                    faithful = bool(plan and set(plan.models) == {"LogisticRegression", "RandomForestClassifier"}
                                    and plan.target_column == "target" and plan.metric == "f1_macro" and plan.total_trials == 8)
                    row = {"repeat": repeat, "case": case, "condition": "structured" if structured else "generic",
                           "request_id": result.request_id, "status": result.status, "faithful_plan": faithful,
                           "plan_hash": result.plan.plan_hash if result.plan else None,
                           "initial_error": first_error, "terminal_error": result.error.code if result.error else None,
                           "live_rounds": result.rounds - 1, "followup_tool_calls": result.tool_calls - 1,
                           "planning_ms": round(elapsed * 1000, 3), "token_usage": list(usage),
                           "tool_trace": [{"tool": item["tool_name"], "id": item["tool_call_id"],
                                           "duration_ms": item["duration_ms"], "ok": item["result"]["ok"],
                                           "error": (item["result"].get("error") or {}).get("code")} for item in actions]}
                    with (settings.project_root / "feedback-runs.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    runs.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k not in {"token_usage", "tool_trace"}}), flush=True)
    return {"model": model_settings.model, "task": "iris_fixed_plan", "repeats": repeats, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("mcp", "workers", "fault", "llm", "bank", "approvals", "feedback"))
    parser.add_argument("--repeats", type=int, help="Defaults to 1 for fault, 3 for other repeatable experiments")
    parser.add_argument("--calls", type=int, default=200)
    parser.add_argument("--compare-client-schema", action="store_true")
    parser.add_argument("--bank-csv", type=Path)
    parser.add_argument("--cloud-instance", type=int, help="Already configured and approved instance ID")
    parser.add_argument("--tune", action="store_true", help="Compare three models on a fixed 8-Trial budget each")
    parser.add_argument("--bank-workers", nargs="+", choices=COUNTS, type=int, help="Defaults to 1 2 4 8, or 4 with --tune")
    args = parser.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.mode == "fault" else 3
    if args.repeats < 1 or args.calls < 1:
        parser.error("repeats 和 calls 都须至少为 1。")
    root = SOURCE_ROOT / "tmp" / f"course_{args.mode}_{uuid4().hex}"
    if (args.mode == "bank") != (args.bank_csv is not None) or (args.mode != "bank" and (args.tune or args.cloud_instance or args.bank_workers)):
        parser.error("bank 模式需要 --bank-csv，可选 --cloud-instance、--tune。")
    if args.compare_client_schema and args.mode != "mcp":
        parser.error("--compare-client-schema 仅适用于 mcp。")
    settings = test_settings(root, postgres=args.mode in {"workers", "fault", "bank"})
    print(f"Evidence directory: {root}", flush=True)
    if args.mode == "mcp":
        results = asyncio.run(mcp_benchmark(settings, args.calls, args.compare_client_schema))
    elif args.mode == "llm":
        results = asyncio.run(llm_timing(settings))
    elif args.mode == "feedback":
        results = asyncio.run(feedback_benchmark(settings, args.repeats))
    elif args.mode == "bank":
        counts = tuple(dict.fromkeys(args.bank_workers)) if args.bank_workers else ((4,) if args.tune else COUNTS)
        results = bank_benchmark(settings, args.bank_csv, args.repeats, args.cloud_instance, args.tune, counts)
    elif args.mode == "approvals":
        results = approval_benchmark(settings)
    elif args.mode == "fault":
        results = []
        for repeat in range(1, args.repeats + 1):
            kinds = ("worker_exit", "postgres") if repeat % 2 else ("postgres", "worker_exit")
            for kind in kinds:
                result = {"repeat": repeat, **worker_fault(settings, kind)}
                with (root / "fault-runs.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result) + "\n")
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

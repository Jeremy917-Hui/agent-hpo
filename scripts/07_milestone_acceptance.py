"""Iris acceptance through a real HTTP Backend, MCP subprocess and Worker."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Event, Thread
from uuid import uuid4

import httpx
import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.demo import DEMO_MESSAGE
from app.config import SOURCE_ROOT, Settings
from app.hpo import storage_url
from app.runs import RunStore


def available_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(read, condition, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            value = read()
        except httpx.ConnectError:
            time.sleep(0.2)
            continue
        if condition(value):
            return value
        time.sleep(0.25)
    raise RuntimeError("Acceptance timed out")


def main(fault_stage="after-commit", replay_count=1):
    root = SOURCE_ROOT / "tmp" / ("acceptance_" + uuid4().hex)
    settings = Settings(root, root / "data", root / "logs")
    settings.prepare()
    token = uuid4().hex
    viewer = uuid4().hex
    environment = {
        **os.environ, "PROJECT_ROOT": str(root), "DATA_DIR": str(settings.data_dir),
        "LOG_DIR": str(settings.log_dir), "HPO_OPERATOR_TOKEN": token,
        "HPO_VIEWER_TOKEN": viewer,
        "HPO_APP_DATABASE_URL": "", "HPO_OPTUNA_STORAGE_URL": "", "HPO_LOCAL_WORKERS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    port = available_port()
    server_log = root / "uvicorn.log"
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    with server_log.open("xb") as output:
        process = subprocess.Popen(
            [sys.executable, "-B", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=SOURCE_ROOT, env=environment, stdout=output, stderr=subprocess.STDOUT, **flags,
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30) as client:
            health = wait_for(lambda: client.get("/health"), lambda response: response.is_success, 25).json()
            assert health["milestone"] == 6
            permissions = {"missing_token": client.post("/api/experiments/demo-dataset").status_code,
                           "viewer_token": client.post("/api/experiments/demo-dataset",
                                                       headers={"Authorization": "Bearer " + viewer}).status_code}
            assert permissions == {"missing_token": 401, "viewer_token": 403}
            headers = {"Authorization": "Bearer " + token}
            dataset_id = client.post("/api/experiments/demo-dataset", headers=headers).raise_for_status().json()["dataset_id"]
            planning = client.post("/api/experiments/plans", headers=headers, json={
                "dataset_id": dataset_id, "message": DEMO_MESSAGE, "mode": "scripted",
            }).raise_for_status().json()
            assert planning["status"] == "PLAN_READY", planning
            assert client.get("/api/runs").json()["runs"] == []
            permissions["runs_before_approval"] = 0
            draft = planning["approval"]
            url = "/api/experiments/plans/" + draft["plan_id"] + "/approve"
            key = {**headers, "Idempotency-Key": uuid4().hex}
            payload = {"version": draft["version"], "plan_hash": draft["plan_hash"]}
            injected = Event()
            release = Event()
            observed = {}

            class DelayReply(BaseHTTPRequestHandler):
                """Withhold the response on either side of the backend write."""
                def do_POST(self):
                    if fault_stage == "after-commit":
                        first = client.post(url, headers=key, json=payload).raise_for_status().json()
                        observed.update(first)
                    injected.set()
                    release.wait(10)
                    # The test client aborts its read in both fault conditions.
                    self.close_connection = True

                def log_message(self, format, *args):
                    pass

            with ThreadingHTTPServer(("127.0.0.1", 0), DelayReply) as proxy:
                serving = Thread(target=proxy.serve_forever, daemon=True)
                serving.start()
                try:
                    proxy_url = f"http://127.0.0.1:{proxy.server_port}"
                    try:
                        httpx.post(proxy_url + url, headers=key, json=payload,
                                   trust_env=False, timeout=httpx.Timeout(10, read=3))
                    except httpx.ReadTimeout:
                        pass
                    else:
                        raise AssertionError("Expected HTTP read timeout")
                    assert injected.wait(10)
                    runs_before_replay = client.get("/api/runs").raise_for_status().json()["runs"]
                    assert len(runs_before_replay) == int(fault_stage == "after-commit")
                    ready = Barrier(replay_count, timeout=10)

                    def replay():
                        ready.wait()
                        response = client.post(url, headers=key, json=payload).raise_for_status()
                        return {"status": response.status_code, "run_id": response.json()["run_id"]}

                    with ThreadPoolExecutor(max_workers=replay_count) as executor:
                        replays = [executor.submit(replay) for _ in range(replay_count)]
                        replies = [future.result() for future in replays]
                    run_ids = {reply["run_id"] for reply in replies}
                    assert len(run_ids) == 1
                    run_id = run_ids.pop()
                    if fault_stage == "after-commit":
                        assert observed["run_id"] == run_id
                    assert len(client.get("/api/runs").json()["runs"]) == 1
                finally:
                    release.set()
                    proxy.shutdown()
                    serving.join(5)

            changed = client.post("/api/experiments/plans", headers=headers, json={
                "dataset_id": dataset_id, "message": DEMO_MESSAGE, "mode": "scripted", "iteration_limit": 2,
            }).raise_for_status().json()["approval"]
            conflict = client.post(f"/api/experiments/plans/{changed['plan_id']}/approve", headers=key,
                                   json={"version": changed["version"], "plan_hash": changed["plan_hash"]})
            assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
            assert len(client.get("/api/runs").json()["runs"]) == 1

            run = wait_for(
                lambda: client.get(f"/api/runs/{run_id}").raise_for_status().json(),
                lambda record: record["status"] in {"COMPLETED", "FAILED", "CANCELLED"}, 45,
            )
            assert run["status"] == "COMPLETED", run
            trials = client.get(f"/api/runs/{run_id}/trials").raise_for_status().json()["trials"]
            assert len(trials) == run["finished_trials"] == 8
            study = optuna.load_study(study_name=run["study_name"], storage=storage_url(settings))
            app_trials = sorted((trial["number"], trial["state"], trial["value"]) for trial in trials)
            optuna_trials = [(trial.number, trial.state.name, trial.value) for trial in study.trials]
            assert app_trials == optuna_trials, (app_trials, optuna_trials)
            assert [number for number, state, _ in app_trials if state == "COMPLETE"] == list(range(8))
            report = client.get(f"/api/runs/{run_id}/report").raise_for_status().json()["summary"]
            evidence = {
                "dataset": "Iris", "dataset_id": dataset_id, "planning_mode": "scripted",
                "mcp_transport": "stdio", "tool_calls": planning["tool_calls"], "trace": planning["trace"],
                "response_fault": (
                    "HTTP proxy withheld first response after backend commit"
                    if fault_stage == "after-commit" else "HTTP proxy accepted the first request without forwarding it"
                ),
                "fault_stage": fault_stage, "client_observation": "ReadTimeout",
                "runs_before_replay": len(runs_before_replay), "replies": replies,
                "plan_version": draft["version"], "plan_hash": draft["plan_hash"],
                "plan": run["plan"], "ledger_matches_optuna": True,
                "permissions": permissions, "initial_committed_run": observed.get("run_id"),
                "retry_run": run_id, "changed_plan_status": conflict.status_code,
                "changed_plan_code": conflict.json()["error"]["code"],
                "worker_events_file": "runs/" + run_id + "/events.jsonl",
                "run_id": run_id, "runs_created": 1, "state": run["status"],
                "trials": trials, "report": report,
            }
            path = root / "acceptance.json"
            with path.open("x", encoding="utf-8") as output:
                json.dump(evidence, output, ensure_ascii=False, indent=2)
            print(json.dumps({"run_id": run_id, "finished_trials": 8, "created_runs": 1,
                              "evidence": str(path)}, ensure_ascii=False))
    finally:
        if settings.database_path.exists():
            RunStore(settings).stop_worker()
        process.terminate()
        process.wait(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fault-stage", choices=("before-forward", "after-commit"), default="after-commit")
    parser.add_argument("--replays", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    main(args.fault_stage, args.replays)

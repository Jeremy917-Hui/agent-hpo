"""Planning over MCP, atomic approval, real Worker and result reporting."""

import time

import httpx
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from fastapi.testclient import TestClient

from app.agent.demo import DEMO_MESSAGE
from app.agent.qwen import QwenClient
from app.main import create_app
from test_00_foundation import isolated_settings


def plan(client, headers, dataset_id, **options):
    response = client.post("/api/experiments/plans", headers=headers, json={
        "mode": "scripted", "dataset_id": dataset_id, "message": DEMO_MESSAGE, **options,
    })
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "PLAN_READY", data
    assert data["tool_calls"] == 5
    return data


def test_iris_approved_http_run_finishes_once_and_returns_report(monkeypatch):
    settings = isolated_settings(operator_token="test-operator", viewer_token="test-viewer")
    headers = {"Authorization": "Bearer test-operator"}
    app = create_app(settings)
    with TestClient(app) as client:
        try:
            denied = client.post("/api/experiments/demo-dataset", headers={"Authorization": "Bearer test-viewer"})
            assert denied.status_code == 403
            assert client.post("/api/experiments/demo-dataset").status_code == 401
            dataset_id = client.post("/api/experiments/demo-dataset", headers=headers).json()["dataset_id"]
            response = plan(client, headers, dataset_id, feature_selection_k=2)
            assert response["plan"]["run_plan"]["execution"]["feature_selection_k"] == 2
            approval = response["approval"]
            assert client.get("/api/runs").json()["runs"] == []
            with app.state.runs.connect() as db:
                observed = db.execute("SELECT tool_call_id FROM tool_call_records WHERE request_id=?",
                                      (response["request_id"],)).fetchall()
            assert {row[0] for row in observed} == {
                event["tool_call_id"] for event in response["trace"] if event["event"] == "tool_result"
            }

            url = "/api/experiments/plans/" + approval["plan_id"] + "/approve"
            payload = {"version": approval["version"], "plan_hash": approval["plan_hash"]}
            submission = {**headers, "Idempotency-Key": str(uuid4())}
            conflict = client.post(url, headers=submission, json={**payload, "version": payload["version"] + 1})
            assert conflict.status_code == 409
            assert conflict.json()["error"]["code"] == "PLAN_VERSION_CONFLICT"

            with ThreadPoolExecutor(max_workers=2) as executor:
                requests = [executor.submit(client.post, url, headers=submission, json=payload) for _ in range(2)]
                replies = [item.result() for item in requests]
            assert all(item.status_code == 202 for item in replies), [item.text for item in replies]
            run_id = replies[0].json()["run_id"]
            assert replies[1].json()["run_id"] == run_id
            assert len(client.get("/api/runs").json()["runs"]) == 1
            assert client.post(f"/api/runs/{run_id}/cancel").status_code == 401

            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                state = client.get(f"/api/runs/{run_id}").json()
                if state["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
                    break
                time.sleep(0.25)
            assert state["status"] == "COMPLETED", state
            assert "idempotency_key" not in state
            report = client.get(f"/api/runs/{run_id}/report").json()
            assert report["summary"]["finished_trials"] == 8
            assert report["summary"]["optimized_test_score"] is not None
            selection = report["summary"]["feature_selection"]
            assert selection["input_count"] == 4 and len(selection["features"]) == 2
            assert report["analysis"] is None
            calls = []

            def mock_model(request):
                calls.append(request)
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
                    "role": "assistant", "content": "结果基于验证集选择，独立测试用于检查泛化。",
                }}]})

            monkeypatch.setenv("LLM_API_KEY", "mock-test-key")
            monkeypatch.setattr("app.run_api.QwenClient",
                                lambda settings: QwenClient(settings, httpx.MockTransport(mock_model)))
            report_url = f"/api/runs/{run_id}/report"
            for _ in range(2):
                analyzed = client.post(report_url, headers=headers)
                assert analyzed.status_code == 200, analyzed.text
                assert "独立测试" in analyzed.json()["analysis"]["text"]
            assert len(calls) == 1
            assert client.get(report_url).json()["analysis"] == analyzed.json()["analysis"]
            stats = client.get(f"/api/runs/{run_id}/trials").json()["trials"]
            assert len(stats) == 8

            monkeypatch.delenv("QWEN_API_KEY", raising=False)
            second = plan(client, headers, dataset_id)["approval"]
            reused = client.post("/api/experiments/plans/" + second["plan_id"] + "/approve", headers=submission,
                                 json={"version": second["version"], "plan_hash": second["plan_hash"]})
            assert reused.status_code == 409
            assert reused.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
            with app.state.runs.connect() as db:
                db.execute("UPDATE experiment_plans SET expires_at=? WHERE plan_id=?",
                           ("2000-01-01T00:00:00+00:00", second["plan_id"]))
            expired = client.post("/api/experiments/plans/" + second["plan_id"] + "/approve",
                                  headers={**headers, "Idempotency-Key": str(uuid4())},
                                  json={"version": second["version"], "plan_hash": second["plan_hash"]})
            assert expired.json()["error"]["code"] == "PLAN_EXPIRED"
            assert len(client.get("/api/runs").json()["runs"]) == 1
        finally:
            app.state.runs.stop_worker()

"""Acceptance coverage for local approval, early validation and the resource boundary."""

import socket
import time
from threading import Thread
from uuid import uuid4

import uvicorn
from fastapi.testclient import TestClient
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from app.agent.contracts import PendingPlan, plan_hash
from app.agent.demo import DEMO_MESSAGE
from app.agent.skills import SKILLS, apply_skills
from app.main import create_app
from app.runs import RunPlan
from test_00_foundation import isolated_settings


HEADERS = {"Authorization": "Bearer test-operator"}


def test_single_class_is_explained_before_llm(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("The model must not be called for a single-class target")

    monkeypatch.setattr("app.experiment_api.QwenClient", unexpected)
    with TestClient(create_app(isolated_settings(operator_token="test-operator"))) as client:
        data = client.post("/api/datasets?filename=single.csv", headers={"Content-Type": "text/csv"},
                           content="value,ntl_valid\n1,True\n2,True\n").json()
        dataset_id = data["dataset_id"]
        selected = client.patch(f"/api/datasets/{dataset_id}/target", json={"target_column": "ntl_valid"}).json()
        assert selected["classification_issue"]["code"] == "INVALID_CLASSIFICATION_TARGET"
        denied = client.post("/api/experiments/plans", headers=HEADERS,
                             json={"dataset_id": dataset_id, "message": "Run classification"})
        assert denied.status_code == 422
        assert denied.json()["error"]["details"]["unique_count"] == 1
        assert client.get("/api/runs").json()["runs"] == []


def test_numeric_labels_and_many_valued_numeric_target():
    with TestClient(create_app(isolated_settings(operator_token="test-operator"))) as client:
        csv = "measure,label\n" + "".join(f"{index},{index % 2}\n" for index in range(60))
        uploaded = client.post("/api/datasets?filename=measure.csv", headers={"Content-Type": "text/csv"}, content=csv)
        target = f"/api/datasets/{uploaded.json()['dataset_id']}/target"
        issue = client.patch(target, json={"target_column": "measure"}).json()["classification_issue"]
        assert "数值列「measure」有 60 个不同值" in issue["message"]
        assert issue["details"]["candidates"] == [{"column": "label", "unique_count": 2}]
        assert client.patch(target, json={"target_column": "label"}).json()["classification_issue"] is None


def test_automatic_approval_is_bounded_and_audited(monkeypatch):
    monkeypatch.setattr("app.experiment_api.ensure_worker", lambda settings: None)
    app = create_app(isolated_settings(operator_token="test-operator"))
    with TestClient(app) as client:
        dataset_id = client.post("/api/experiments/demo-dataset", headers=HEADERS).json()["dataset_id"]
        planned = client.post("/api/experiments/plans", headers=HEADERS, json={
            "dataset_id": dataset_id, "message": DEMO_MESSAGE, "mode": "scripted",
            "approval_policy": "automatic", "skills_enabled": True,
        }).json()
        approval = planned["approval"]
        assert approval["effective_policy"] == "automatic"
        assert approval["skills"] == []  # Fixed replies never claim to measure Skill effects.
        key = {**HEADERS, "Idempotency-Key": uuid4().hex}
        body = {"version": 1, "plan_hash": approval["plan_hash"], "automatic": True}
        url = f"/api/experiments/plans/{approval['plan_id']}/approve"
        first = client.post(url, headers=key, json=body)
        assert first.status_code == 202, first.text
        run_id = first.json()["run_id"]
        assert client.post(url, headers=key, json=body).json()["run_id"] == run_id
        audit = client.get(f"/api/runs/{run_id}").json()["approval"]
        assert audit["approved_via"] == "automatic" and len(audit["trace"]) == 5
        assert client.get("/api/experiments/runtime").json()["worker_limit"] == 1

        expensive = RunPlan.model_validate({**planned["plan"]["run_plan"], "total_trials": 100})
        pending = PendingPlan(run_plan=expensive, plan_hash=plan_hash(expensive))
        saved = app.state.runs.save_plan(pending, "local-operator", policy="automatic", skills=list(SKILLS))
        assert saved["effective_policy"] == "manual"
        rejected = client.post(f"/api/experiments/plans/{saved['plan_id']}/approve",
                               headers={**HEADERS, "Idempotency-Key": uuid4().hex},
                               json={**body, "plan_hash": saved["plan_hash"]})
        assert rejected.status_code == 409 and rejected.json()["error"]["code"] == "MANUAL_APPROVAL_REQUIRED"
        assert len(client.get("/api/runs").json()["runs"]) == 1
        assert apply_skills("base", False) == "base"
        assert all(name in apply_skills("base", True) for name in SKILLS)


def test_matpool_requires_operator_and_keeps_writes_out(monkeypatch):
    mock = MCPServer("Synthetic MatPool catalog")
    invoked = []

    class Catalog(BaseModel):
        region: str

    @mock.tool(annotations=ToolAnnotations(read_only_hint=True))
    def list_gpu_offers(region: str) -> Catalog:
        invoked.append("list_gpu_offers")
        return Catalog(region=region)

    @mock.tool(annotations=ToolAnnotations(read_only_hint=False))
    def rent_gpu() -> str:
        raise AssertionError("A rental tool must never be called")

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(mock.streamable_http_app(json_response=True, stateless_http=True), log_level="warning"))
    thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 8
        while not server.started and time.monotonic() < deadline:
            time.sleep(.05)
        assert server.started
        monkeypatch.setattr("app.matpool.MCP_URL", f"http://127.0.0.1:{port}/mcp")
        settings = isolated_settings(operator_token="test-operator", matpool_enabled=True, matpool_resource_tools=("rent_gpu",))
        with TestClient(create_app(settings)) as client:
            assert client.get("/api/matpool/tools").status_code == 401
            listed = client.get("/api/matpool/tools", headers=HEADERS).raise_for_status().json()["tools"]
            assert [tool["name"] for tool in listed] == ["list_gpu_offers"]
            assert client.post("/api/matpool/query", headers=HEADERS, json={"tool": "rent_gpu"}).status_code == 403
            assert client.post("/api/matpool/query", headers=HEADERS, json={"tool": "list_gpu_offers"}).status_code == 422
            result = client.post("/api/matpool/query", headers=HEADERS,
                                 json={"tool": "list_gpu_offers", "arguments": {"region": "test"}})
            assert result.json()["data"] == {"region": "test"} and invoked == ["list_gpu_offers"]
    finally:
        server.should_exit = True
        thread.join(10)
        listener.close()


def test_matpool_ssh_uses_operator_selected_instance_and_hides_session_credentials(monkeypatch):
    mock = MCPServer("Synthetic MatPool SSH bridge")
    calls = []
    fingerprint = "SHA256:" + "A" * 43

    class Instances(BaseModel):
        code: int = 0
        userNodes: list[dict]

    class Terminal(BaseModel):
        sessionId: str = ""
        fingerprint: str | None = None
        password: str = "terminal-response-secret"

    @mock.tool(annotations=ToolAnnotations(read_only_hint=True))
    def instance_list(statuses: str, perPage: int) -> Instances:
        assert statuses == "2" and perPage == 100
        return Instances(userNodes=[{
            "status": 2, "desc": {"name": "CPU benchmark"}, "password": "instance-password-secret",
            "node": {"id": 57, "ports": [{"protocol": 1, "url": "ssh://root:uri-secret@ssh.example.test:4522"}]},
        }, {"status": 4, "node": {"id": 81}}])

    @mock.tool(annotations=ToolAnnotations(read_only_hint=False))
    def terminal_open(id: int, trustedFingerprint: str | None = None) -> Terminal:
        calls.append(("open", id, trustedFingerprint))
        if trustedFingerprint is None:
            return Terminal(fingerprint=fingerprint)
        assert trustedFingerprint == fingerprint
        return Terminal(sessionId="opaque-terminal-session")

    @mock.tool(annotations=ToolAnnotations(read_only_hint=False))
    def terminal_close(sessionId: str) -> bool:
        calls.append(("close", sessionId))
        return True

    @mock.tool(annotations=ToolAnnotations(read_only_hint=False))
    def terminal_write(sessionId: str, data: str) -> bool:
        raise AssertionError("SSH status check must never send remote commands")

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(mock.streamable_http_app(json_response=True, stateless_http=True), log_level="warning"))
    thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 8
        while not server.started and time.monotonic() < deadline:
            time.sleep(.05)
        assert server.started
        monkeypatch.setattr("app.matpool.MCP_URL", f"http://127.0.0.1:{port}/mcp")
        settings = isolated_settings(operator_token="test-operator", matpool_enabled=True)
        with TestClient(create_app(settings)) as client:
            base = "/api/matpool/ssh"
            assert client.get(base + "/instances").status_code == 401
            assert client.post(base + "/check", json={"instance_id": 57}).status_code == 401
            listed = client.get(base + "/instances", headers=HEADERS).raise_for_status().json()
            assert listed == {"instances": [{"instance_id": 57, "name": "CPU benchmark",
                                              "ssh": {"host": "ssh.example.test", "port": 4522, "username": "root"}}],
                              "can_check": True}
            denied = client.post(base + "/check", headers=HEADERS, json={"instance_id": 81})
            assert denied.status_code == 404 and calls == []
            readonly = client.post("/api/matpool/query", headers=HEADERS, json={"tool": "terminal_open", "arguments": {"id": 57}})
            assert readonly.status_code == 403 and calls == []
            challenge = client.post(base + "/check", headers=HEADERS, json={"instance_id": 57}).raise_for_status().json()
            assert challenge["status"] == "trust_required" and challenge["fingerprint"] == fingerprint
            assert calls == [("open", 57, None)]
            verified = client.post(base + "/check", headers=HEADERS,
                                   json={"instance_id": 57, "trusted_fingerprint": fingerprint}).raise_for_status()
            assert verified.json() == {"status": "verified", "instance": listed["instances"][0]}
            assert calls == [("open", 57, None), ("open", 57, fingerprint), ("close", "opaque-terminal-session")]
            assert "secret" not in verified.text and "opaque-terminal-session" not in verified.text
    finally:
        server.should_exit = True
        thread.join(10)
        listener.close()

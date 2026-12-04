"""Run the real Worker protocol in an isolated process and verify local records."""

import sys
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.agent.contracts import PendingPlan, plan_hash
from app.agent.demo import DEMO_MESSAGE
from app.cloud_worker import CloudConnectionError, CloudProfile, profile_path, validate_cloud_capacity
from app.hpo import execute_run
from app.iterations import new_series
from app.main import create_app
from app.models.registry import validate_model_params
from app.runs import CloudTarget, RunPlan, build_plan
from test_00_foundation import isolated_settings


def test_cloud_dispatch_keeps_approval_budget_early_stop_and_results_local(monkeypatch):
    settings = isolated_settings(operator_token="test-operator")
    app = create_app(settings)
    headers = {"Authorization": "Bearer test-operator"}
    monkeypatch.setattr("app.experiment_api.ensure_worker", lambda _: None)
    monkeypatch.setattr("app.cloud_worker.ssh_args",
                        lambda profile: [sys.executable, "-B", "-m", "app.cloud_worker", profile.release])
    with TestClient(app) as client:
        store = app.state.runs
        dataset = client.post("/api/experiments/demo-dataset", headers=headers).json()["dataset_id"]
        request = {"dataset_id": dataset, "message": DEMO_MESSAGE, "mode": "scripted",
                   "approval_policy": "automatic", "execution_location": "cloud"}
        assert client.post("/api/experiments/plans", headers=headers, json=request).status_code == 503
        profile_file = profile_path(settings)
        target = CloudTarget(instance_id=525, label="Test compute node")
        profile_file.write_text(CloudProfile(target=target, host="localhost", port=22, username="test",
            identity=profile_file, known_hosts=profile_file, release="0" * 64).model_dump_json(), encoding="utf-8")
        response = client.post("/api/experiments/plans", headers=headers, json=request)
        assert response.status_code == 200, response.text
        proposed = response.json()
        assert proposed["plan"]["run_plan"]["cloud_target"] == target.model_dump()
        assert proposed["approval"]["effective_policy"] == "manual"
        assert client.get("/api/experiments/capabilities").json()["planning_model_call_limit"] > 0
        parallel = client.post("/api/experiments/plans", headers=headers, json={**request, "cloud_workers": 4})
        assert parallel.status_code == 422
        assert parallel.json()["error"]["code"] == "CLOUD_PARALLEL_REQUIRES_POSTGRES"
        raw = proposed["plan"]["run_plan"]
        eight = RunPlan.model_validate({**raw, "cloud_workers": 8,
                                       "execution": {**raw["execution"], "memory_limit_mb": 2048}})
        validate_cloud_capacity(eight, cpu_slots=8, memory_mib=40960)
        with pytest.raises(CloudConnectionError) as cpu_error:
            validate_cloud_capacity(eight, cpu_slots=4, memory_mib=40960)
        assert cpu_error.value.code == "CLOUD_CPU_CAPACITY"
        with pytest.raises(CloudConnectionError) as memory_error:
            validate_cloud_capacity(eight, cpu_slots=8, memory_mib=12288)
        assert memory_error.value.code == "CLOUD_MEMORY_CAPACITY"

        name = "LinearRegression"
        # These exact registered settings give a constant score and make patience deterministic.
        csv = "x,target\n" + "\n".join(f"{i},{i * 2 + 1}" for i in range(100)) + "\n"
        dataset = client.post("/api/datasets", params={"filename": "line.csv"},
                              headers={**headers, "Content-Type": "text/csv"}, content=csv).json()["dataset_id"]
        assert client.patch(f"/api/datasets/{dataset}/target", headers=headers,
                          json={"target_column": "target"}).status_code == 200
        plan = build_plan(settings, dataset, models=(name,), fixed_parameters={name: validate_model_params(name)},
                          metric="rmse").model_copy(update={"cloud_target": target, "iteration": new_series(2)})
        pending = PendingPlan(run_plan=plan, plan_hash=plan_hash(plan), task_type=plan.task_type)
        receipt = store.save_plan(pending, "local-operator", policy="automatic")
        url = f"/api/experiments/plans/{receipt['plan_id']}/approve"
        current_headers = {**headers, "Idempotency-Key": uuid4().hex}
        payload = {"version": receipt["version"], "plan_hash": receipt["plan_hash"]}
        assert client.post(url, headers=current_headers, json={**payload, "automatic": True}).status_code == 409
        approved = client.post(url, headers=current_headers, json=payload)
        assert approved.status_code == 202, approved.text
        run_id = approved.json()["run_id"]
        assert client.post(url, headers=current_headers, json=payload).json()["run_id"] == run_id
        worker = store.register_worker()
        try:
            assert store.claim_next(worker) == (run_id, False)
            execute_run(settings, run_id, worker)
            url = f"/api/runs/{run_id}"
            status = client.get(url).json()
            assert status["status"] == "COMPLETED", status["error"]
            assert status["cloud_worker"]["instance_id"] == target.instance_id
            result = client.get(url + "/results").json()
            assert result["completion_reason"] == "EARLY_STOPPING"
            assert result["early_stopped_models"] == [name]
            assert result["total_trial_budget"] == 100
            assert result["finished_trials"] == 11
            assert all(t["cloud_fit"]["finished_at"] > t["cloud_fit"]["started_at"] for t in result["trials"])
            assert result["evaluations"]["optimized"]["test"] is None
            assert (store.folder(run_id) / result["evaluations"]["optimized"]["model_artifact"]).stat().st_size > 0
            final = client.post(url + "/final-evaluation", headers=headers)
            assert final.status_code == 200, final.text
            assert final.json()["cloud_worker"]["instance_id"] == target.instance_id
        finally:
            store.release_worker(worker)

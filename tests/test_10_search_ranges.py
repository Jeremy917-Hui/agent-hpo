"""An expanded MCP plan reaches the sampler and final holdout only after approval."""

import asyncio
import json
import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.agent.contracts import PendingPlan, plan_hash
from app.agent.mcp_client import connect_mcp
from app.agent.tools import ToolService
from app.hpo import execute_run
from app.iterations import new_series
from app.main import create_app
from app.models.base import ModelError
from test_00_foundation import isolated_settings


MODEL = "HistGradientBoostingClassifier"


def draft_for(store, dataset_id, low, high):
    return {"dataset_id": dataset_id, "dataset_sha256": store.record(dataset_id)["sha256"],
            "target_column": "target", "task_type": "classification", "models": [MODEL], "metric": "accuracy",
            "total_trials": 4, "search_space_overrides": {MODEL: {"learning_rate": {"low": low, "high": high}}}}


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_expanded_range_is_approved_and_executed(backend):
    options = {}
    if backend == "postgresql":
        options = {"app_database_url": os.getenv("HPO_TEST_APP_DATABASE_URL"),
                   "optuna_storage_url": os.getenv("HPO_TEST_OPTUNA_STORAGE_URL"), "worker_count": 2}
        if not options["app_database_url"] or not options["optuna_storage_url"]:
            pytest.skip("isolated PostgreSQL databases not configured")
    settings = isolated_settings(operator_token="test-operator", **options)
    app = create_app(settings)
    headers = {"Authorization": "Bearer test-operator"}
    with TestClient(app) as client:
        store = app.state.runs
        dataset_id = client.post("/api/experiments/demo-dataset", headers=headers).json()["dataset_id"]

        async def validate():
            async with connect_mcp(settings, dataset_id) as runtime:
                return await runtime.invoke("validate_experiment_plan", {"plan": draft_for(store, dataset_id, 0.32, 0.4)},
                                            request_id="test-range", tool_call_id="validate")

        reply = asyncio.run(validate())
        assert reply.ok, reply.error
        pending = PendingPlan.model_validate(reply.data)
        assert pending.run_plan.model_specs[MODEL]["parameter_space"]["learning_rate"]["high"] == 0.3
        plan = pending.run_plan.model_copy(update={"iteration": new_series(3)})
        pending = pending.model_copy(update={"run_plan": plan, "plan_hash": plan_hash(plan)})
        approval = store.save_plan(pending, "local-operator", policy="automatic")
        assert approval["effective_policy"] == "manual"
        submission = (approval["plan_id"], approval["version"], approval["plan_hash"], "local-operator", uuid4().hex)
        with pytest.raises(ModelError) as rejected:
            store.approve(*submission, automatic=True)
        assert rejected.value.code == "MANUAL_APPROVAL_REQUIRED"
        run_id = store.approve(*submission)
        assert store.approve(*submission) == run_id
        worker = store.register_worker()
        try:
            assert store.claim_next(worker) == (run_id, False)
            execute_run(settings, run_id, worker)
            run = store.get(run_id)
            assert run["status"] == "COMPLETED", run["error"]
            trials = store.trial_records(run_id)
            assert len(trials) == 4 and all(trial["state"] == "COMPLETE" for trial in trials)
            assert trials[0]["is_baseline"] and trials[0]["parameters"]["learning_rate"] == 0.32
            assert all(0.32 <= trial["parameters"]["learning_rate"] <= 0.4 for trial in trials)
            assert json.loads((store.folder(run_id) / "plan.json").read_text(encoding="utf-8")) == plan.model_dump(mode="json")
            _, feedback = store.followup(run_id, "local-operator")
            assert feedback["rounds"][0]["models"][0]["search_space_overrides"] == {"learning_rate": {"low": 0.32, "high": 0.4}}
            response = client.post(f"/api/runs/{run_id}/final-evaluation", headers=headers)
            assert response.status_code == 200, response.text
            assert response.json()["run_id"] == run_id
        finally:
            store.release_worker(worker)


def test_narrowing_and_invalid_search_ranges():
    settings = isolated_settings(operator_token="test-operator")
    app = create_app(settings)
    headers = {"Authorization": "Bearer test-operator"}
    with TestClient(app) as client:
        store = app.state.runs
        dataset_id = client.post("/api/experiments/demo-dataset", headers=headers).json()["dataset_id"]
        service = ToolService(settings)
        draft = draft_for(store, dataset_id, 0.05, 0.1)
        reply = service.invoke("validate_experiment_plan", {"plan": draft})
        assert reply.ok, reply.error
        pending = PendingPlan.model_validate(reply.data)
        assert not pending.run_plan.expands_default_search
        assert store.save_plan(pending, "local-operator", policy="automatic")["effective_policy"] == "automatic"
        cases = [
            ({"learning_rate": {"low": 0, "high": 1}}, {}, "SEARCH_RANGE_OUT_OF_LIMITS"),
            ({"learning_rate": {"low": 0.1, "high": 0.05}}, {}, "INVALID_TOOL_ARGUMENTS"),
            ({"max_iter": {"low": 40.5, "high": 100}}, {}, "SEARCH_RANGE_INTEGER_REQUIRED"),
            ({"unknown": {"low": 1, "high": 2}}, {}, "INVALID_SEARCH_PARAMETER"),
            (draft["search_space_overrides"][MODEL], {MODEL: {"learning_rate": 0.09}}, "INVALID_SEARCH_PARAMETER"),
        ]
        for overrides, fixed, expected in cases:
            reply = service.invoke("validate_experiment_plan", {"plan": {
                **draft, "search_space_overrides": {MODEL: overrides}, "fixed_parameters": fixed}})
            assert not reply.ok and reply.error.code == expected

"""Three approved rounds retain validation evidence and defer the held-out test."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.agent.demo import DEMO_MESSAGE, ScriptedIrisModel
from app.agent.contracts import PendingPlan, plan_hash
from app.baseline import iris_demo
from app.hpo import execute_run
from app.iterations import new_series
from app.main import create_app
from app.models.base import ModelError, TaskType
from app.models.registry import get_adapter
from app.orchestrator import Orchestrator
from app.runs import MAX_EXPERIMENT_ROUNDS, build_plan
from test_00_foundation import isolated_settings


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_iterate_then_finalize(backend, monkeypatch):
    options = {}
    if backend == "postgresql":
        options = {"app_database_url": os.getenv("HPO_TEST_APP_DATABASE_URL"),
                   "optuna_storage_url": os.getenv("HPO_TEST_OPTUNA_STORAGE_URL")}
        if not all(options.values()):
            pytest.skip("isolated PostgreSQL databases not configured")
    settings = isolated_settings(operator_token="test-operator", **options)
    app = create_app(settings)
    headers = {"Authorization": "Bearer test-operator"}
    prompts, evaluations = [], []

    class ContinuationModel(ScriptedIrisModel):
        async def complete(self, messages, tools):
            if len(messages) == 2:
                prompts.append(json.loads(messages[1]["content"]))
            return await super().complete(messages, tools)

    @asynccontextmanager
    async def model_for_test(_):
        yield ContinuationModel()

    adapter_type = type(get_adapter("sklearn"))
    real_evaluate = adapter_type.evaluate

    def record_evaluation(adapter, model, partition, metrics):
        evaluations.append(list(partition.row_indices))
        return real_evaluate(adapter, model, partition, metrics)

    monkeypatch.setattr("app.experiment_api.QwenClient", model_for_test)
    monkeypatch.setattr("app.experiment_api.ensure_worker", lambda settings: None)
    monkeypatch.setattr(adapter_type, "evaluate", record_evaluation)
    with TestClient(app) as client:
        store = app.state.runs
        dataset = client.post("/api/experiments/demo-dataset", headers=headers).json()["dataset_id"]
        worker = store.register_worker()
        assert worker

        def plan_request(**kwargs):
            return client.post("/api/experiments/plans", headers=headers, json={
                "dataset_id": dataset, "message": DEMO_MESSAGE, **kwargs})

        def approve(plan, key=None):
            assert plan.status_code == 200, plan.text
            approval = plan.json()["approval"]
            return client.post(f"/api/experiments/plans/{approval['plan_id']}/approve",
                               headers={**headers, "Idempotency-Key": key or uuid4().hex},
                               json={"version": approval["version"], "plan_hash": approval["plan_hash"]})

        assert plan_request(mode="scripted", iteration_limit=11).status_code == 422
        accepted = plan_request(mode="scripted", iteration_limit=3)
        runs = []
        try:
            for number in range(1, 4):
                duplicate = plan_request(parent_run_id=runs[-1]) if runs else None
                key = uuid4().hex
                response = approve(accepted, key)
                assert response.status_code == 202, response.text
                run_id = response.json()["run_id"]
                assert approve(accepted, key).json()["run_id"] == run_id
                if duplicate is not None:
                    conflict = approve(duplicate)
                    assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "ROUND_NOT_CURRENT"
                runs.append(run_id)
                url = f"/api/runs/{run_id}"
                assert client.post(url + "/final-evaluation", headers=headers).status_code == 409
                assert store.claim_next(worker) == (run_id, False)
                # An isolated test drives the real objective synchronously so it can record evaluation rows.
                execute_run(settings, run_id, worker, after_trial=lambda *_: None)
                status = client.get(url).json()
                assert status["status"] == "COMPLETED", status
                assert status["iteration"]["number"] == number
                result = client.get(url + "/results").json()
                assert result["evaluations"]["default"]["test"] is None
                assert result["evaluations"]["optimized"]["test"] is None
                split = json.loads((store.folder(run_id) / "split_indices.json").read_text())
                assert split["test"] not in evaluations
                if number < 3:
                    accepted = plan_request(parent_run_id=run_id, approval_policy="automatic")
                    assert accepted.json()["approval"]["effective_policy"] == "manual"
            assert plan_request(parent_run_id=runs[0]).json()["error"]["code"] == "ROUND_NOT_CURRENT"
            assert plan_request(parent_run_id=runs[-1]).json()["error"]["code"] == "ROUND_LIMIT_REACHED"
            feedback = prompts[-1]["prior_validation"]
            assert [item["round"] for item in feedback["rounds"]] == [1, 2]
            assert all(item["models"][0]["baseline_validation"] is not None for item in feedback["rounds"])
            assert "test_score" not in json.dumps(feedback)
            assert client.post(url + "/final-evaluation").status_code == 401

            with ThreadPoolExecutor(max_workers=2) as pool:
                attempts = list(pool.map(lambda _: client.post(url + "/final-evaluation", headers=headers), range(2)))
            assert all(attempt.status_code == 200 for attempt in attempts), [item.text for item in attempts]
            final = attempts[0].json()
            assert final == attempts[1].json()
            assert evaluations.count(split["test"]) == 1
            assert final["run_id"] == max(runs, key=lambda item: store.get(item)["best_score"])
            report = client.get(f"/api/runs/{final['run_id']}/report").json()["summary"]
            assert report["final_evaluation"] == final
            assert plan_request(parent_run_id=runs[-1]).json()["error"]["code"] == "SERIES_FINALIZED"
        finally:
            store.release_worker(worker)


def test_series_can_reach_ten_rounds_without_unbounded_history():
    settings = isolated_settings()
    settings.prepare()
    store = Orchestrator(settings)
    store.initialize()
    dataset = iris_demo(settings)
    base_plan = build_plan(settings, dataset, total_trials=2)
    link = new_series(MAX_EXPERIMENT_ROUNDS)
    actor = "local-operator"
    for number in range(1, MAX_EXPERIMENT_ROUNDS + 1):
        assert link.number == number
        plan = base_plan.model_copy(update={"iteration": link})
        pending = PendingPlan(run_plan=plan, plan_hash=plan_hash(plan), task_type=TaskType.CLASSIFICATION)
        approval = store.save_plan(pending, actor)
        run_id = store.approve(approval["plan_id"], approval["version"], approval["plan_hash"], actor, uuid4().hex)
        store.cancel(run_id)
        if number < MAX_EXPERIMENT_ROUNDS:
            link, context = store.followup(run_id, actor)
            assert [item["round"] for item in context["rounds"]] == list(range(1, number + 1))
            assert len(json.dumps(context).encode("utf-8")) < 16_000
    with pytest.raises(ModelError, match="轮数上限") as error:
        store.followup(run_id, actor)
    assert error.value.code == "ROUND_LIMIT_REACHED"

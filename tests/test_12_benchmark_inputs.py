import csv
import sys

import numpy as np
from fastapi.testclient import TestClient

from app.cloud_worker import CloudProfile, profile_path
from app.hpo import execute_run
from app.main import create_app
from app.models.sklearn_adapter import normalized_gini
from app.runs import CloudTarget, build_plan
from test_00_foundation import isolated_settings


def test_explicit_hidden_holdout_exports_ids_in_input_order_through_chunked_worker(monkeypatch):
    settings = isolated_settings()
    application = create_app(settings)
    monkeypatch.setattr("app.cloud_worker.ROWS_PER_FRAME", 3)
    monkeypatch.setattr("app.cloud_worker.ssh_args",
                        lambda profile: [sys.executable, "-B", "-m", "app.cloud_worker", profile.release])
    data = ("Id,x,SalePrice,split\n"
            "holdout-b,2,,test\nb,2,5,train\nc,3,7,train\nholdout-a,4,,test\n"
            "d,4,9,train\ne,5,11,validation\nf,6,13,validation\n")
    with TestClient(application) as client:
        store = application.state.runs
        saved = client.post("/api/datasets", params={"filename": "benchmark.csv", "split_column": "split",
                            "submission_id_column": "Id"}, content=data, headers={"Content-Type": "text/csv"})
        assert saved.status_code == 201, saved.text
        dataset_id = saved.json()["dataset_id"]
        assert saved.json()["partition_counts"] == {"train": 3, "validation": 2, "test": 2}
        saved = client.patch(f"/api/datasets/{dataset_id}/target", json={"target_column": "SalePrice"})
        assert saved.status_code == 200
        assert saved.json()["regression_issue"] is None
        target = CloudTarget(instance_id=51, label="Isolated test worker")
        profile = profile_path(settings)
        profile.write_text(CloudProfile(target=target, host="localhost", port=22, username="test",
                           identity=profile, known_hosts=profile, release="0" * 64).model_dump_json(), encoding="utf-8")
        plan = build_plan(settings, dataset_id, models=("LinearRegression",), metric="rmsle",
                          total_trials=1).model_copy(update={"cloud_target": target})
        assert plan.execution.split_column == "split"
        assert plan.execution.submission_id_column == "Id"
        run_id = store.submit(plan)["run_id"]
        worker = store.register_worker()
        try:
            assert store.claim_next(worker) == (run_id, False)
            execute_run(settings, run_id, worker)
            run = store.get(run_id)
            assert run["status"] == "COMPLETED", run["error"]
            result = client.get(f"/api/runs/{run_id}/results").json()
            assert result["cloud_worker"]["input_frames"] == 3
            assert result["evaluations"]["optimized"]["test"] is None
            path = store.folder(run_id) / result["evaluations"]["optimized"]["submission_path"]
            with path.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                assert reader.fieldnames == ["Id", "SalePrice"]
                rows = list(reader)
            assert [row["Id"] for row in rows] == ["holdout-b", "holdout-a"]
            np.testing.assert_allclose([float(row["SalePrice"]) for row in rows], [5, 9])
        finally:
            store.release_worker(worker)


def test_normalized_gini_uses_official_row_order_for_ties():
    predictions = np.array([0.2, 0.2, 0.2, 0.2])
    assert normalized_gini(np.array([True, True, False, False]), predictions) == 1
    assert normalized_gini(np.array([False, False, True, True]), predictions) == -1

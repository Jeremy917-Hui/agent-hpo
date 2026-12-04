"""Exercise every registered estimator through Optuna and the actual local Worker."""

import hashlib
import json
import time

import numpy as np
import optuna
import pytest
from sklearn.datasets import make_blobs, make_classification, make_regression

from app.hpo import sample_parameters
from app.models.base import DataPartition, DatasetInput, ExecutionConfig, ModelError, TaskType
from app.models.registry import DEFAULT_METRIC, get_adapter, list_models, metric_direction, validate_config
from app.runs import MAX_MODELS_PER_RUN, RunStore, build_plan
from app.worker import ensure_worker
from test_00_foundation import isolated_settings


def fixture_data(task):
    if task == TaskType.CLASSIFICATION:
        return make_classification(n_samples=180, n_features=6, n_informative=4, n_classes=3,
                                   n_clusters_per_class=1, random_state=21)
    if task == TaskType.REGRESSION:
        return make_regression(n_samples=180, n_features=6, noise=2, random_state=21)
    if task == TaskType.CLUSTERING:
        return make_blobs(n_samples=180, centers=[[8, -8, 0, 8], [-8, 0, 8, -8], [0, 8, -8, 0]],
                          cluster_std=.2, random_state=21)
    rng = np.random.default_rng(21)
    return rng.uniform(.1, 2, (180, 3)) @ rng.uniform(.1, 1, (3, 6)), None


def ingest(store, task):
    features, labels = fixture_data(task)
    target = "target" if labels is not None else None
    path = store.settings.tmp_dir / f"{task.value}.csv"
    header = [f"feature_{i}" for i in range(features.shape[1])]
    rows = features.tolist()
    if target:
        header.append(target)
        rows = [row + [label] for row, label in zip(rows, labels)]
    content = (",".join(header) + "\n" + "\n".join(",".join(map(str, row)) for row in rows)).encode()
    path.write_bytes(content)
    dataset = store.accept(path, path.name, len(content), hashlib.sha256(content).hexdigest())
    if target:
        store.select_target(dataset["dataset_id"], target)
    return dataset["dataset_id"]


def test_every_registered_estimator_runs_in_a_real_worker():
    settings = isolated_settings()
    settings.prepare()
    store = RunStore(settings)
    store.initialize()
    runs = {}
    for task in TaskType:
        names = tuple(spec.model_name for spec in list_models(task))
        assert names
        dataset_id = ingest(store, task)
        for start in range(0, len(names), MAX_MODELS_PER_RUN):
            batch = names[start:start + MAX_MODELS_PER_RUN]
            plan = build_plan(settings, dataset_id, models=batch, total_trials=len(batch), task_type=task)
            runs[store.submit(plan)["run_id"]] = (task, plan)
    ensure_worker(settings)
    try:
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            states = [store.get(run_id)["status"] for run_id in runs]
            if all(state in {"COMPLETED", "FAILED"} for state in states):
                break
            time.sleep(.3)
        for run_id, (task, plan) in runs.items():
            run = store.get(run_id)
            assert run["status"] == "COMPLETED", (task, run["error"], store.trial_records(run_id))
            trials = store.trial_records(run_id)
            assert {row["model_name"] for row in trials if row["state"] == "COMPLETE"} == set(plan.models), trials
            assert all(row["worker_id"] and row["fit_seconds"] >= 0 for row in trials)
            result = json.loads((store.folder(run_id) / run["results_path"]).read_text(encoding="utf-8"))
            assert result["task_type"] == task.value
            assert result["direction"] == metric_direction(DEFAULT_METRIC[task])
            choose = min if result["direction"] == "minimize" else max
            assert result["best_validation_score"] == run["best_score"] == choose(row["value"] for row in trials)
            assert result["evaluations"]["optimized"]["test"]["metrics"][plan.metric] is not None
    finally:
        store.stop_worker()


@pytest.mark.parametrize("task", list(TaskType))
def test_all_search_spaces_can_be_sampled_and_bad_parameters_are_rejected(task):
    study = optuna.create_study()
    for spec in list_models(task):
        assert spec.estimator_class.startswith(f"{spec.framework}.") and spec.supported_metrics
        trial = study.ask()
        parameters = sample_parameters(trial, spec.model_name, {})
        assert parameters == validate_config(spec.model_name, task, parameters)
        with pytest.raises(ModelError, match="未注册"):
            validate_config(spec.model_name, task, {"arbitrary": "invalid"})
        study.tell(trial, 0)


def test_model_specific_capabilities_and_metric_edge_cases():
    adapter = get_adapter("sklearn")
    execution = ExecutionConfig()
    x, y = fixture_data(TaskType.CLUSTERING)
    data = DatasetInput(tuple("abcd"), tuple(tuple(map(str, row)) for row in x), None, TaskType.CLUSTERING)
    prepared = adapter.prepare_data(data, execution)
    for spec in list_models(TaskType.CLUSTERING):
        if "predict" not in spec.capabilities:
            model = adapter.create_model(spec, {}, prepared.schema, execution)
            assert len(adapter.fit_predict(model, prepared.train.features)) == len(prepared.train.row_indices)
            with pytest.raises(ModelError, match="新样本"):
                adapter.predict(model, prepared.test.features)
    dbscan = next(spec for spec in list_models(TaskType.CLUSTERING) if spec.model_name == "DBSCAN")
    noise = adapter.create_model(dbscan, {"eps": .05, "min_samples": 15}, prepared.schema, execution)
    adapter.train(noise, prepared.train, execution, lambda *_: None)
    degenerate = DataPartition(np.zeros_like(prepared.validation.features, dtype=float), None, prepared.validation.row_indices)
    assert adapter.evaluate(noise, degenerate, ("silhouette", "ari")).metrics == {"silhouette": None, "ari": None}

    n = next(spec for spec in list_models(TaskType.DIMENSIONALITY_REDUCTION) if spec.model_name == "NMF")
    nmf = adapter.create_model(n, {}, prepared.schema, execution)
    with pytest.raises(ModelError) as rejected:
        adapter.train(nmf, prepared.train, execution, lambda *_: None)
    assert rejected.value.code == "NONNEGATIVE_INPUT_REQUIRED"

    lin = next(spec for spec in list_models(TaskType.REGRESSION) if spec.model_name == "LinearRegression")
    regression = adapter.create_model(lin, {}, prepared.schema, execution)
    train = DataPartition(prepared.train.features, np.arange(len(prepared.train.row_indices)), prepared.train.row_indices)
    adapter.train(regression, train, execution, lambda *_: None)
    result = adapter.evaluate(regression, DataPartition(train.features, np.zeros_like(train.targets), train.row_indices), ("mape", "rmse"))
    assert result.metrics["mape"] is None and result.metrics["rmse"] >= 0
    assert "gamma" not in validate_config("SVC", TaskType.CLASSIFICATION, {"kernel": "linear"})
    with pytest.raises(ModelError) as invalid:
        validate_config("SVC", TaskType.CLASSIFICATION, {"kernel": "linear", "gamma": "scale"})
    assert invalid.value.code == "INACTIVE_PARAMETER"

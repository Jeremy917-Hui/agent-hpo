"""Optional, retryable export of completed Optuna runs to MLflow Tracking."""

import json
import math
from urllib.parse import urlsplit

from app.models.base import ModelError

EXPERIMENT = "HPO Agent"


def tracking_link(settings, run):
    base = settings.mlflow_ui_url.rstrip("/")
    url = urlsplit(base)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.query or url.fragment:
        return None
    return f"{base}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}"


def export_run(settings, result, folder, result_path):
    try:
        from mlflow.tracking import MlflowClient
    except ImportError as error:
        raise ModelError("MLFLOW_DEPENDENCY_MISSING", "请按 README 安装可选的 MLflow Tracking 依赖。", status_code=503) from error

    uri = settings.mlflow_tracking_uri
    artifact_location = None
    if uri == "local":
        root = settings.data_dir / "tracking"
        root.mkdir(exist_ok=True)
        uri = "sqlite:///" + (root / "mlflow.db").as_posix()
        artifact_location = (root / "artifacts").as_uri()
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT, artifact_location)
    app_id, study = result["run_id"], result["study_name"]
    iteration = result.get("iteration")
    prior = client.search_runs([experiment_id], filter_string=f"tags.app_run_id = '{app_id}'", max_results=1000)
    by_record = {item.data.tags.get("record_key"): item for item in prior}

    def get_run(record, name, tags):
        return by_record.get(record) or client.create_run(experiment_id, run_name=name, tags={
            "app_run_id": app_id, "study_name": study, "record_key": record, **tags})

    def log_record(run, parameters, metrics):
        run_id = run.info.run_id
        for key, value in parameters.items():
            if key not in run.data.params:
                client.log_param(run_id, key, json.dumps(value, ensure_ascii=False, sort_keys=True))
        for key, value in metrics.items():
            if value is not None and math.isfinite(value) and run.data.metrics.get(key) != value:
                client.log_metric(run_id, key, value)

    parent = get_run("app", app_id, {"record_type": "app"})
    parent_id = parent.info.run_id
    if iteration and not parent.data.tags.get("series_id"):
        client.set_tag(parent_id, "series_id", iteration["series_id"])
        client.set_tag(parent_id, "round", str(iteration["number"]))
    if parent.data.tags.get("export_status") != "complete":
        metric = result["optimization_metric"]
        best = result["evaluations"]["optimized"]
        log_record(parent, {"model": result["best_model"], "metric": metric,
                            "trial_budget": result["total_trial_budget"], **best["parameters"]},
                   {"best_validation_score": result["best_validation_score"],
                    **{f"test_{key}": value for key, value in (best["test"] or {}).get("metrics", {}).items()}})
        for row in result["trials"]:
            if row["state"] not in {"COMPLETE", "PRUNED", "FAIL"}:
                continue
            number = str(row["number"])
            child = get_run("trial-" + number, "Trial " + number, {
                "record_type": "trial", "trial_number": number, "trial_state": row["state"],
                "mlflow.parentRunId": parent_id, "worker_id": row["worker_id"] or ""})
            log_record(child, {"model": row["model_name"], **row["parameters"]},
                       {**row["metrics"], "objective": row["value"], "fit_seconds": row["fit_seconds"]})
            client.set_terminated(child.info.run_id, "FAILED" if row["state"] == "FAIL" else "FINISHED")
        for label, evaluation in result["evaluations"].items():
            artifact = (folder / evaluation["model_artifact"]).resolve()
            if not artifact.is_relative_to(folder) or not artifact.is_file():
                raise ModelError("MLFLOW_ARTIFACT_MISSING", "无法读取此实验的模型文件。", status_code=409)
            client.log_artifact(parent_id, str(artifact), "models/" + label)
        client.log_artifact(parent_id, str(result_path), "summary")
        client.set_terminated(parent_id)
        client.set_tag(parent_id, "export_status", "complete")
    final = result.get("final_evaluation")
    if final and parent.data.tags.get("final_evaluation") != "complete":
        log_record(parent, {}, {f"test_{key}": value for key, value in final["evaluation"]["metrics"].items()})
        client.log_dict(parent_id, final, "summary/final-evaluation.json")
        client.set_tag(parent_id, "final_evaluation", "complete")
    return {"status": "exported", "mlflow_run_id": parent_id, "url": tracking_link(settings, parent)}

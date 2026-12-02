"""Run status, cooperative cancellation and evidence-based reports."""

import json
from collections import defaultdict

from fastapi import APIRouter, Request

from app.agent.config import AgentConfigurationError, AgentSettings
from app.agent.qwen import AgentCallError, QwenClient
from app.experiment_api import Operator
from app.models.base import ModelError

router = APIRouter(prefix="/api/runs", tags=["runs"])


@router.get("")
def runs(request: Request):
    items = request.app.state.runs.list_runs()
    return {"runs": [public_run(run) for run in items], "limit": 100}


def public_run(run):
    return {key: value for key, value in run.items() if key not in {"idempotency_key", "plan_hash"}}


@router.get("/{run_id}")
def run_status(run_id: str, request: Request):
    return public_run(request.app.state.runs.get(run_id))


@router.post("/{run_id}/cancel")
def cancel(run_id: str, request: Request, actor: Operator):
    return public_run(request.app.state.runs.cancel(run_id))


@router.get("/{run_id}/trials")
def trials(run_id: str, request: Request):
    return {"run_id": run_id, "trials": request.app.state.runs.trial_records(run_id)}


def completed_result(store, run_id):
    run = store.get(run_id)
    if run["status"] != "COMPLETED" or not run["results_path"]:
        raise ModelError("RESULTS_NOT_READY", "Run 尚未成功完成。", status_code=409)
    root = store.folder(run_id).resolve()
    path = (root / run["results_path"]).resolve()
    if not path.is_relative_to(root):
        raise ModelError("INVALID_ARTIFACT_PATH", "结果路径不合法。", status_code=409)
    return json.loads(path.read_text(encoding="utf-8")), path


@router.get("/{run_id}/results")
def results(run_id: str, request: Request):
    return completed_result(request.app.state.runs, run_id)[0]


def summarize(result):
    metric = result["optimization_metric"]
    evaluations = result["evaluations"]
    values = defaultdict(list)
    for trial in result["trials"]:
        if trial["state"] == "COMPLETE":
            values[trial["model_name"]].append(trial["value"])
    comparisons = [
        {"model": name, "completed_trials": len(scores), "best_validation_score": max(scores)}
        for name, scores in sorted(values.items())
    ]
    baseline = evaluations["default"]["test"]["metrics"].get(metric)
    optimized = evaluations["optimized"]["test"]["metrics"].get(metric)
    return {
        "model": result["best_model"], "metric": metric,
        "validation_score": result["best_validation_score"],
        "default_test_score": baseline, "optimized_test_score": optimized,
        "test_score_change": optimized - baseline if optimized is not None and baseline is not None else None,
        "finished_trials": result["finished_trials"], "trial_budget": result["total_trial_budget"],
        "best_parameters": evaluations["optimized"]["parameters"], "model_comparison": comparisons,
        "conclusion": "模型和参数由验证集选择。独立测试集只比较入选模型的默认配置和最优配置。",
    }


def existing_analysis(result_path):
    path = result_path.with_name("agent-analysis.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@router.get("/{run_id}/report")
def report(run_id: str, request: Request):
    result, path = completed_result(request.app.state.runs, run_id)
    return {"summary": summarize(result), "analysis": existing_analysis(path)}


@router.post("/{run_id}/report")
async def analyze(run_id: str, request: Request, actor: Operator):
    async with request.app.state.analysis_lock:
        result, path = completed_result(request.app.state.runs, run_id)
        summary = summarize(result)
        analysis = existing_analysis(path)
        if analysis is None:
            try:
                agent = AgentSettings.load()
                async with QwenClient(agent) as model:
                    turn = await model.complete([
                        {"role": "system", "content": "用中文解释验证集和独立测试集结果。仅使用给出的数值，说明比较限制。不要推断没有测量过的效果。"},
                        {"role": "user", "content": json.dumps(summary, ensure_ascii=False, allow_nan=False)},
                    ], [])
            except AgentConfigurationError as error:
                raise ModelError("QWEN_NOT_CONFIGURED", str(error), status_code=503) from error
            except AgentCallError as error:
                raise ModelError(error.error.code, str(error), status_code=502) from error
            if not turn.content or turn.tool_calls:
                raise ModelError("INVALID_ANALYSIS", "Qwen 未返回有效报告。", status_code=502)
            analysis = {"model": agent.model, "text": turn.content}
            with path.with_name("agent-analysis.json").open("x", encoding="utf-8") as output:
                json.dump(analysis, output, ensure_ascii=False)
        return {"summary": summary, "analysis": analysis}

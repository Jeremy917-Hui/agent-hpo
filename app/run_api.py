"""Run status, cooperative cancellation and evidence-based reports."""

import json
import logging
from collections import defaultdict

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from app.agent.config import AgentConfigurationError, AgentSettings
from app.agent.qwen import AgentCallError, QwenClient
from app.experiment_api import Operator
from app.iterations import evaluate_final_model
from app.models.base import ModelError
from app.tracking import export_run

router = APIRouter(prefix="/api/runs", tags=["runs"])


@router.get("")
def runs(request: Request):
    items = request.app.state.runs.list_runs()
    return {"runs": [public_run(run) for run in items], "limit": 100}


def public_run(run):
    return {key: value for key, value in run.items() if key not in {"idempotency_key", "plan_hash"}}


@router.get("/{run_id}")
def run_status(run_id: str, request: Request):
    store = request.app.state.runs
    run = store.get(run_id)
    return {**public_run(run), **store.run_context(run)}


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
    result = json.loads(path.read_text(encoding="utf-8"))
    if run["plan"].get("iteration"):
        iteration = store.iteration_status(run)
        result["iteration"] = run["plan"]["iteration"]
        if iteration["final_run_id"] == run_id:
            result["final_evaluation"] = iteration["final_evaluation"]
    return result, path


@router.get("/{run_id}/results")
def results(run_id: str, request: Request):
    return completed_result(request.app.state.runs, run_id)[0]


@router.post("/{run_id}/final-evaluation")
async def final_evaluation(run_id: str, request: Request, actor: Operator):
    store = request.app.state.runs

    def evaluate(winner):
        return evaluate_final_model(store, winner, completed_result(store, winner)[0])

    async with request.app.state.final_evaluation_lock:
        return await run_in_threadpool(store.finalize, run_id, actor, evaluate)


@router.post("/{run_id}/tracking")
async def track(run_id: str, request: Request, actor: Operator):
    settings = request.app.state.settings
    if not settings.mlflow_tracking_uri:
        raise ModelError("MLFLOW_DISABLED", "请先在项目配置中启用 MLflow Tracking。", status_code=503)
    store = request.app.state.runs
    async with request.app.state.tracking_lock:
        result, path = await run_in_threadpool(completed_result, store, run_id)
        try:
            receipt = await run_in_threadpool(export_run, settings, result, store.folder(run_id).resolve(), path)
            await run_in_threadpool(store.save_tracking_receipt, run_id, receipt)
            return receipt
        except ModelError:
            raise
        except Exception as error:
            logging.getLogger(__name__).warning("mlflow_export_failed run_id=%s type=%s", run_id, type(error).__name__)
            raise ModelError("MLFLOW_EXPORT_FAILED", "追踪服务暂不可用，可稍后重试同步。", status_code=502) from error


def summarize(result):
    metric = result["optimization_metric"]
    evaluations = result["evaluations"]
    values = defaultdict(list)
    for trial in result["trials"]:
        if trial["state"] == "COMPLETE":
            values[trial["model_name"]].append(trial["value"])
    direction = result.get("direction", "maximize")
    select_best = min if direction == "minimize" else max
    comparisons = [
        {"model": name, "completed_trials": len(scores), "best_validation_score": select_best(scores)}
        for name, scores in sorted(values.items())
    ]
    final = result.get("final_evaluation")
    baseline = (evaluations["default"]["test"] or {}).get("metrics", {}).get(metric)
    optimized = final["score"] if final else (evaluations["optimized"]["test"] or {}).get("metrics", {}).get(metric)
    conclusion = "模型和参数由验证集选择。独立测试集只比较入选模型的默认配置和最优配置。"
    if result.get("iteration"):
        conclusion = ("各轮都使用验证集选定配置。独立测试只评估最终配置。" if final
                      else "本轮结果来自验证集。整个系列只对最终锁定的配置进行独立测试。")
    return {
        "model": result["best_model"], "metric": metric, "direction": direction,
        "task_type": result.get("task_type", "classification"),
        "validation_score": result["best_validation_score"],
        "default_test_score": baseline, "optimized_test_score": optimized,
        "test_score_change": optimized - baseline if optimized is not None and baseline is not None else None,
        "finished_trials": result["finished_trials"], "trial_budget": result["total_trial_budget"],
        "completion_reason": result.get("completion_reason"), "early_stopped_models": result.get("early_stopped_models", []),
        "best_parameters": evaluations["optimized"]["parameters"], "model_comparison": comparisons,
        "feature_selection": evaluations["optimized"].get("feature_selection"),
        "conclusion": conclusion, "iteration": result.get("iteration"), "final_evaluation": final,
    }


def analysis_path(result_path, result):
    return result_path.with_name("agent-final-analysis.json" if result.get("final_evaluation") else "agent-analysis.json")


def existing_analysis(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@router.get("/{run_id}/report")
def report(run_id: str, request: Request):
    result, path = completed_result(request.app.state.runs, run_id)
    return {"summary": summarize(result), "analysis": existing_analysis(analysis_path(path, result))}


@router.post("/{run_id}/report")
async def analyze(run_id: str, request: Request, actor: Operator):
    async with request.app.state.analysis_lock:
        result, path = completed_result(request.app.state.runs, run_id)
        summary = summarize(result)
        path = analysis_path(path, result)
        analysis = existing_analysis(path)
        if analysis is None:
            try:
                agent = AgentSettings.load()
                async with QwenClient(agent) as model:
                    turn = await model.complete([
                        {"role": "system", "content": "用中文解释已有的实验结果，区分验证集和独立测试集。仅使用给出的数值，说明比较限制。缺少测试数据时仅讨论验证结果。"},
                        {"role": "user", "content": json.dumps(summary, ensure_ascii=False, allow_nan=False)},
                    ], [])
            except AgentConfigurationError as error:
                raise ModelError("QWEN_NOT_CONFIGURED", str(error), status_code=503) from error
            except AgentCallError as error:
                raise ModelError(error.error.code, str(error), status_code=502) from error
            if not turn.content or turn.tool_calls:
                raise ModelError("INVALID_ANALYSIS", "模型未返回有效报告。", status_code=502)
            analysis = {"model": agent.model, "text": turn.content}
            with path.open("x", encoding="utf-8") as output:
                json.dump(analysis, output, ensure_ascii=False)
        return {"summary": summary, "analysis": analysis}

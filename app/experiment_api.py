"""Local planning, approval and run endpoints."""

import logging
import secrets
from os import O_CREAT, O_EXCL, O_WRONLY, fdopen, open as open_file
from secrets import compare_digest
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field, StrictBool, StrictInt
from starlette.concurrency import run_in_threadpool

from app.agent.config import AgentConfigurationError, AgentSettings
from app.agent.contracts import AgentRequest, plan_hash
from app.agent.demo import DEMO_MESSAGE, ScriptedIrisModel
from app.agent.qwen import QwenClient
from app.agent.react import run_agent
from app.agent.skills import SKILLS
from app.classification import require_task_target
from app.cloud_worker import cloud_trial_workers, load_cloud_profile, validate_cloud_capacity
from app.iterations import experiment_constraints, new_series
from app.orchestrator import AUTO_MAX_TRIALS
from app.models.base import FrozenConfig, ModelError, TaskType
from app.runs import MAX_CLOUD_WORKERS, MAX_EXPERIMENT_ROUNDS
from app.worker import ensure_worker

router = APIRouter(prefix="/api/experiments", tags=["experiments"])
operator_bearer = HTTPBearer(auto_error=False, scheme_name="LocalOperatorToken",
                             description="本地操作令牌保存在 data/db/operator.token。")


def access_token(settings):
    configured = settings.operator_token
    if configured:
        return configured
    path = settings.database_path.parent / "operator.token"
    try:
        with fdopen(open_file(path, O_WRONLY | O_CREAT | O_EXCL, 0o600), "w", encoding="ascii") as output:
            output.write(secrets.token_urlsafe(32) + "\n")
    except FileExistsError:
        pass
    token = path.read_text(encoding="ascii").strip()
    if not token:
        raise OSError("Operator token file is empty")
    return token


def require_operator(request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(operator_bearer)]):
    if credentials is None:
        raise ModelError("UNAUTHENTICATED", "请输入本地操作令牌。", status_code=401)
    candidate = credentials.credentials.encode("utf-8")
    if compare_digest(candidate, request.app.state.operator_token.encode("utf-8")):
        return "local-operator"
    viewer = request.app.state.settings.viewer_token
    if viewer and compare_digest(candidate, viewer.encode("utf-8")):
        raise ModelError("PERMISSION_DENIED", "此令牌只有浏览权限。", status_code=403)
    raise ModelError("UNAUTHENTICATED", "本地操作令牌不正确。", status_code=401)


Operator = Annotated[str, Depends(require_operator)]


class PlanningInput(AgentRequest):
    mode: Literal["qwen", "scripted"] = "qwen"
    approval_policy: Literal["manual", "automatic"] = "manual"
    skills_enabled: StrictBool = False
    iteration_limit: StrictInt | None = Field(default=None, ge=2, le=MAX_EXPERIMENT_ROUNDS)
    parent_run_id: str | None = Field(default=None, max_length=128)
    execution_location: Literal["local", "cloud"] = "local"
    cloud_workers: StrictInt = Field(default=1, ge=1, le=MAX_CLOUD_WORKERS)
    feature_selection_k: StrictInt | None = Field(default=None, ge=1)


class Approval(FrozenConfig):
    version: StrictInt = Field(ge=1)
    plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    automatic: StrictBool = False


@router.get("/capabilities")
def capabilities(request: Request):
    model = AgentSettings.load()
    settings = request.app.state.settings
    try:
        cloud = load_cloud_profile(settings)
    except ModelError:
        cloud = None
    return {"qwen_configured": bool(model.api_key.strip()), "llm_model": model.model, "scripted_demo": True,
            "skills": list(SKILLS), "automatic_max_trials": AUTO_MAX_TRIALS,
            "planning_model_call_limit": model.max_rounds,
            "tracking_enabled": bool(settings.mlflow_tracking_uri), "matpool_enabled": settings.matpool_enabled,
            "cloud_target": cloud.target.model_dump() if cloud else None,
            "cloud_worker_limit": cloud.worker_limit if cloud and settings.app_database_url else 1,
            "cloud_memory_mib": cloud.memory_mib if cloud else None}


@router.get("/runtime")
def runtime(request: Request):
    store = request.app.state.runs
    settings = request.app.state.settings
    worker = store.active_worker()
    fields = ("worker_id", "state", "started_at", "updated_at")
    trials = store.trial_workers() if settings.app_database_url else []
    cloud_workers = {key for run_id in {row["run_id"] for row in trials} for key in cloud_trial_workers(store, run_id)}
    return {"storage": "PostgreSQL" if settings.app_database_url else "SQLite", "worker_limit": settings.worker_count,
            "trial_workers": [{**row, "location": "cloud" if row["worker_id"] in cloud_workers else "local"} for row in trials],
            "active_worker": {key: worker[key] for key in fields} if worker else None}


@router.post("/plans")
async def create_plan(request: Request, data: PlanningInput, actor: Operator):
    store = request.app.state.runs
    settings = request.app.state.settings
    cloud = None
    if data.cloud_workers > 1 and (data.execution_location != "cloud" or not settings.app_database_url):
        raise ModelError("CLOUD_PARALLEL_REQUIRES_POSTGRES", "云端多 Worker 需要选择矩池云实例和 PostgreSQL。")
    if data.execution_location == "cloud":
        cloud = load_cloud_profile(settings)
        if cloud is None:
            raise ModelError("CLOUD_WORKER_NOT_CONFIGURED", "当前没有配置矩池云 Worker。", status_code=503)
        if data.cloud_workers > cloud.worker_limit:
            raise ModelError("CLOUD_CPU_CAPACITY", f"当前云机最多接受 {cloud.worker_limit} 个单线程 Worker。")
    dataset = await run_in_threadpool(request.app.state.datasets.detail, data.dataset_id)
    task = TaskType.CLASSIFICATION if data.mode == "scripted" else data.task_type
    link, feedback = None, None
    if data.parent_run_id:
        if data.mode != "qwen" or data.iteration_limit is not None:
            raise ModelError("INVALID_FOLLOWUP", "请使用商用模型 API 继续既有实验轮次。")
        link, feedback = await run_in_threadpool(store.followup, data.parent_run_id, actor)
        constraints = feedback["constraints"]
        explicit_task = data.task_type if "task_type" in data.model_fields_set else None
        if data.dataset_id != constraints["dataset_id"] or (explicit_task and explicit_task.value != constraints["task_type"]):
            raise ModelError("ROUND_COMPARISON_MISMATCH", "下一轮需要沿用原数据集和任务类型。")
        if dataset["target_column"] != constraints["target_column"]:
            raise ModelError("ROUND_COMPARISON_MISMATCH", "下一轮需要沿用原目标列。请恢复该目标列或开始新实验。")
        task = TaskType(constraints["task_type"])
    elif data.iteration_limit is not None:
        link = new_series(data.iteration_limit)
    if data.feature_selection_k is not None and task not in {None, TaskType.CLASSIFICATION, TaskType.REGRESSION}:
        raise ModelError("FEATURE_SELECTION_REQUIRES_TARGET", "按目标列选择特征适用于分类和回归。")
    require_task_target(dataset, task)
    agent_request = AgentRequest(dataset_id=data.dataset_id, message=data.message, task_type=task)
    skills_enabled = data.skills_enabled and data.mode == "qwen"
    try:
        agent_settings = AgentSettings.load()
        if data.mode == "scripted":
            if data.message != DEMO_MESSAGE:
                raise ModelError("DEMO_MESSAGE_REQUIRED", "离线演示使用固定的 Iris 示例需求。")
            result = await run_agent(agent_request, ScriptedIrisModel(), settings, agent_settings)
        else:
            async with QwenClient(agent_settings) as model:
                options = {"feedback": feedback} if feedback is not None else {}
                result = await run_agent(agent_request, model, settings, agent_settings, skills_enabled=skills_enabled, **options)
    except AgentConfigurationError as error:
        raise ModelError("QWEN_NOT_CONFIGURED", str(error), status_code=503) from error
    except ModelError:
        raise
    except Exception as error:
        logging.getLogger(__name__).warning("planning_error type=%s", type(error).__name__)
        raise ModelError("AGENT_UNAVAILABLE", "Agent 或 MCP 服务暂不可用，请查看本地日志。", status_code=502) from error
    response = result.model_dump(mode="json")
    response["mode"] = data.mode
    response["skills"] = list(SKILLS) if skills_enabled else []
    if result.plan:
        pending = result.plan
        if feedback and experiment_constraints(pending.run_plan) != feedback["constraints"]:
            raise ModelError("ROUND_COMPARISON_MISMATCH", "下一轮需沿用可比较的验证条件。")
        execution = pending.run_plan.execution
        if "feature_selection_k" in data.model_fields_set:
            execution = execution.model_copy(update={"feature_selection_k": data.feature_selection_k})
        if execution.feature_selection_k is not None and pending.run_plan.task_type not in {TaskType.CLASSIFICATION, TaskType.REGRESSION}:
            raise ModelError("FEATURE_SELECTION_REQUIRES_TARGET", "按目标列选择特征适用于分类和回归。")
        if link or cloud or execution != pending.run_plan.execution:
            plan = pending.run_plan.model_copy(update={"iteration": link, "cloud_target": cloud.target if cloud else None,
                                                      "cloud_workers": data.cloud_workers, "execution": execution})
            if cloud:
                validate_cloud_capacity(plan, cloud.cpu_slots, cloud.memory_mib)
            pending = pending.model_copy(update={"run_plan": plan, "plan_hash": plan_hash(plan)})
            response["plan"] = pending.model_dump(mode="json")
        policy = "manual" if feedback else data.approval_policy
        response["approval"] = await run_in_threadpool(store.save_plan, pending, actor, policy,
                                                    response["skills"], response["trace"])
    return response


@router.post("/plans/{plan_id}/approve", status_code=202)
def approve(request: Request, plan_id: str, approval: Approval, actor: Operator,
            idempotency_key: Annotated[str | None, Header()] = None):
    store = request.app.state.runs
    run_id = store.approve(plan_id, approval.version, approval.plan_hash, actor, idempotency_key, approval.automatic)
    run = store.get(run_id)
    if run["status"] == "QUEUED":
        try:
            ensure_worker(request.app.state.settings)
        except OSError:
            # Approval committed. A same-key retry can start the Worker.
            logging.getLogger(__name__).warning("worker_start_failed run_id=%s", run_id)
            return {"run_id": run_id, "status": run["status"], "worker_start_pending": True}
    return {"run_id": run_id, "status": run["status"]}


@router.post("/demo-dataset", status_code=201)
def demo_dataset(request: Request, actor: Operator):
    from app.baseline import iris_demo

    return {"dataset_id": iris_demo(request.app.state.settings)}

"""Local planning, approval and run endpoints."""

import logging
import secrets
from os import O_CREAT, O_EXCL, O_WRONLY, fdopen, open as open_file
from secrets import compare_digest
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, Request
from pydantic import Field, StrictInt
from starlette.concurrency import run_in_threadpool

from app.agent.config import AgentConfigurationError, AgentSettings
from app.agent.contracts import AgentRequest
from app.agent.demo import DEMO_MESSAGE, ScriptedIrisModel
from app.agent.qwen import QwenClient
from app.agent.react import run_agent
from app.models.base import FrozenConfig, ModelError
from app.worker import ensure_worker

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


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


def require_operator(request: Request, authorization: Annotated[str | None, Header()] = None):
    scheme, _, value = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not value:
        raise ModelError("UNAUTHENTICATED", "请输入本地操作令牌。", status_code=401)
    candidate = value.encode("utf-8")
    if compare_digest(candidate, request.app.state.operator_token.encode("utf-8")):
        return "local-operator"
    viewer = request.app.state.settings.viewer_token
    if viewer and compare_digest(candidate, viewer.encode("utf-8")):
        raise ModelError("PERMISSION_DENIED", "此令牌只有浏览权限。", status_code=403)
    raise ModelError("UNAUTHENTICATED", "本地操作令牌不正确。", status_code=401)


Operator = Annotated[str, Depends(require_operator)]


class PlanningInput(AgentRequest):
    mode: Literal["qwen", "scripted"] = "qwen"


class Approval(FrozenConfig):
    version: StrictInt = Field(ge=1)
    plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


@router.get("/capabilities")
def capabilities():
    return {"qwen_configured": bool(AgentSettings.load().api_key.strip()), "scripted_demo": True}


@router.post("/plans")
async def create_plan(request: Request, data: PlanningInput, actor: Operator):
    store = request.app.state.runs
    settings = request.app.state.settings
    await run_in_threadpool(request.app.state.datasets.record, data.dataset_id)
    agent_request = AgentRequest(dataset_id=data.dataset_id, message=data.message)
    try:
        agent_settings = AgentSettings.load()
        if data.mode == "scripted":
            if data.message != DEMO_MESSAGE:
                raise ModelError("DEMO_MESSAGE_REQUIRED", "离线演示使用固定的 Iris 示例需求。")
            result = await run_agent(agent_request, ScriptedIrisModel(), settings, agent_settings)
        else:
            async with QwenClient(agent_settings) as model:
                result = await run_agent(agent_request, model, settings, agent_settings)
    except AgentConfigurationError as error:
        raise ModelError("QWEN_NOT_CONFIGURED", str(error), status_code=503) from error
    except ModelError:
        raise
    except Exception as error:
        logging.getLogger(__name__).warning("planning_error type=%s", type(error).__name__)
        raise ModelError("AGENT_UNAVAILABLE", "Agent 或 MCP 服务暂不可用，请查看本地日志。", status_code=502) from error
    response = result.model_dump(mode="json")
    response["mode"] = data.mode
    if result.plan:
        response["approval"] = await run_in_threadpool(store.save_plan, result.plan, actor)
    return response


@router.post("/plans/{plan_id}/approve", status_code=202)
def approve(request: Request, plan_id: str, approval: Approval, actor: Operator,
            idempotency_key: Annotated[str | None, Header()] = None):
    store = request.app.state.runs
    run_id = store.approve(plan_id, approval.version, approval.plan_hash, actor, idempotency_key)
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

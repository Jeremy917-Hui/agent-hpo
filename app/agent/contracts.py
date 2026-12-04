"""Shared, strict contracts for Agent, MCP and the future approval service."""

import hashlib
import json
from typing import Any, Literal

from pydantic import Field, StrictBool, StrictInt, model_validator

from app.models.base import ExecutionConfig, FrozenConfig, NumericSearchRange, TaskType
from app.runs import DEFAULT_EARLY_STOPPING_PATIENCE, MAX_MODELS_PER_RUN, MAX_RUN_TRIALS, MAX_TRIALS_PER_MODEL, RunPlan


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def plan_hash(plan: RunPlan):
    # Exactly the serialization used by RunStore.submit.
    return hashlib.sha256(json_text(plan.model_dump(mode="json")).encode()).hexdigest()


class ToolError(FrozenConfig):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    retryable: bool = False
    execution_status: Literal["NOT_EXECUTED", "FAILED", "UNKNOWN"] = "NOT_EXECUTED"


class ToolReply(FrozenConfig):
    ok: StrictBool
    data: dict[str, Any] | None = None
    error: ToolError | None = None

    @model_validator(mode="after")
    def consistent_envelope(self):
        if self.ok and (self.data is None or self.error is not None):
            raise ValueError("Successful replies must contain data and no error")
        if not self.ok and (self.error is None or self.data is not None):
            raise ValueError("Failed replies must contain error and no data")
        return self

    @classmethod
    def success(cls, data):
        return cls(ok=True, data=data)

    @classmethod
    def failure(cls, code, message, **kwargs):
        return cls(ok=False, error=ToolError(code=code, message=message, **kwargs))


class InspectDatasetInput(FrozenConfig):
    dataset_id: str = Field(pattern=r"^dataset_[0-9a-f]{32}$")


class ListModelsInput(FrozenConfig):
    task_type: Literal["classification", "regression", "clustering", "dimensionality_reduction"] | None = None


class ModelSpecInput(FrozenConfig):
    model_name: str = Field(min_length=1, max_length=100)


class ModelConfigInput(ModelSpecInput):
    task_type: TaskType
    parameters: dict[str, Any] = Field(default_factory=dict)
    metrics: tuple[str, ...] | None = None
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)


class PlanDraft(FrozenConfig):
    dataset_id: str = Field(pattern=r"^dataset_[0-9a-f]{32}$")
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_column: str | None = Field(default=None, min_length=1, max_length=256)
    task_type: TaskType
    models: list[str] = Field(min_length=1, max_length=MAX_MODELS_PER_RUN)
    total_trials: StrictInt | None = Field(default=None, ge=1, le=MAX_RUN_TRIALS)
    trials_per_model: StrictInt = Field(default=MAX_TRIALS_PER_MODEL, ge=1, le=MAX_TRIALS_PER_MODEL)
    early_stopping_patience: StrictInt | None = Field(default=DEFAULT_EARLY_STOPPING_PATIENCE, ge=1, le=MAX_TRIALS_PER_MODEL)
    metric: str | None = None
    direction: Literal["maximize", "minimize"] | None = None
    timeout_seconds: StrictInt = Field(default=600, ge=1, le=86400)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    fixed_parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    search_space_overrides: dict[str, dict[str, NumericSearchRange]] = Field(default_factory=dict)


class ValidatePlanInput(FrozenConfig):
    plan: PlanDraft


class PendingPlan(FrozenConfig):
    status: Literal["PENDING_APPROVAL"] = "PENDING_APPROVAL"
    task_type: TaskType = TaskType.CLASSIFICATION
    plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_plan: RunPlan


class AgentRequest(FrozenConfig):
    dataset_id: str = Field(pattern=r"^dataset_[0-9a-f]{32}$")
    message: str = Field(min_length=1, max_length=8000)
    task_type: TaskType | None = TaskType.CLASSIFICATION


class FinalMessage(FrozenConfig):
    status: Literal["PLAN_READY", "NEEDS_INPUT", "ERROR"]
    message: str = Field(min_length=1, max_length=4000)


class AgentResult(FrozenConfig):
    request_id: str
    status: Literal["PLAN_READY", "NEEDS_INPUT", "ERROR", "LIMIT_REACHED"]
    message: str
    plan: PendingPlan | None = None
    error: ToolError | None = None
    rounds: int = 0
    tool_calls: int = 0
    trace: list[dict[str, Any]] = Field(default_factory=list)

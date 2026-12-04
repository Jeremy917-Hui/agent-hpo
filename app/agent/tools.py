"""Four read-only operations. This is also D's direct-call measurement seam."""

import logging

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from app.agent.contracts import (
    InspectDatasetInput, ListModelsInput, ModelConfigInput, ModelSpecInput, PendingPlan,
    ToolReply, ValidatePlanInput, plan_hash,
)
from app.datasets import DatasetError, DatasetStore
from app.db import DATABASE_ERRORS
from app.classification import classification_readiness, regression_readiness
from app.models.base import ModelError, TaskType
from app.models.registry import get_model_spec, list_models, metric_direction, validate_config
from app.runs import build_plan

TOOL_CONTRACTS = {
    "inspect_dataset": (InspectDatasetInput, "查看已上传数据集的摘要、列名、SHA256 和用户已保存的目标列；不返回原始行。"),
    "list_models": (ListModelsInput, "发现本服务注册的模型及其任务类型；未实现的任务返回空列表。"),
    "get_model_spec": (ModelSpecInput, "读取指定注册模型的参数空间、指标和资源要求；不会替换未知模型。"),
    "validate_model_config": (ModelConfigInput, "验证已注册模型的任务、参数、指标和资源，返回解析后的参数与指标方向。"),
    "validate_experiment_plan": (ValidatePlanInput, "校验所选任务的方案并冻结 RunPlan，返回 PENDING_APPROVAL；不审批、不创建 Run、不训练。"),
}


def tool_definitions():
    return [
        {"name": name, "description": description, "input_schema": contract.model_json_schema()}
        for name, (contract, description) in TOOL_CONTRACTS.items()
    ]


class ToolService:
    def __init__(self, settings, allowed_dataset_id=None):
        self.settings = settings
        self.allowed_dataset_id = allowed_dataset_id

    def _dataset(self, dataset_id):
        if self.allowed_dataset_id is not None and dataset_id != self.allowed_dataset_id:
            raise ModelError("DATASET_SCOPE_VIOLATION", "只允许查询本次用户选择的数据集。")
        return DatasetStore(self.settings).detail(dataset_id)

    def invoke(self, name, arguments):
        if name not in TOOL_CONTRACTS:
            return ToolReply.failure("TOOL_NOT_FOUND", "工具未注册。", details={"tool_name": name})
        contract = TOOL_CONTRACTS[name][0]
        issues = sorted(Draft202012Validator(contract.model_json_schema()).iter_errors(arguments),
                        key=lambda item: str(list(item.path)))
        if issues:
            return ToolReply.failure("INVALID_TOOL_ARGUMENTS", "工具参数未通过 JSON Schema 校验。",
                                     details={"paths": [list(item.path) for item in issues[:10]]})
        try:
            params = contract.model_validate(arguments)
            if name == "inspect_dataset":
                metadata = self._dataset(params.dataset_id)
                # Column names/class labels are untrusted data, not instructions.
                keys = ("dataset_id", "sha256", "row_count", "column_count", "columns",
                        "target_column", "target_summary", "task_hint", "duplicate_rows")
                data = {key: metadata[key] for key in keys}
                data["classification_issue"] = classification_readiness(metadata)
                data["regression_issue"] = regression_readiness(metadata)
            elif name == "list_models":
                task = TaskType(params.task_type) if params.task_type else None
                data = {"models": [
                    {"model_name": spec.model_name, "framework": spec.framework,
                     "task_type": spec.task_type.value, "description": spec.description}
                    for spec in list_models(task)
                ]}
            elif name == "get_model_spec":
                data = get_model_spec(params.model_name).model_dump(mode="json")
            elif name == "validate_model_config":
                resolved = validate_config(params.model_name, params.task_type, params.parameters, params.metrics, params.execution)
                data = {"model_name": params.model_name, "parameters": resolved,
                        "metrics": {metric: metric_direction(metric) for metric in get_model_spec(params.model_name).supported_metrics}}
            else:
                draft = params.plan
                metadata = self._dataset(draft.dataset_id)
                if draft.dataset_sha256 != metadata["sha256"]:
                    raise ModelError("DATASET_CHANGED", "数据 SHA256 与当前数据集不一致。")
                saved = metadata["target_column"]
                supervised = draft.task_type in {TaskType.CLASSIFICATION, TaskType.REGRESSION}
                if supervised and saved is None:
                    raise ModelError("TARGET_CONFIRMATION_REQUIRED", "请先由用户在数据集页面保存目标列。")
                if (supervised or draft.target_column is not None) and draft.target_column != saved:
                    saved = metadata["target_column"]
                    raise ModelError("TARGET_MISMATCH", f"方案选了「{draft.target_column}」，当前保存的是「{saved}」。请确认要预测哪一列。",
                                     {"suggested_target": draft.target_column, "saved_target": saved})
                plan = build_plan(
                    self.settings, draft.dataset_id, target_column=saved,
                    models=draft.models, total_trials=draft.total_trials, metric=draft.metric,
                    timeout_seconds=draft.timeout_seconds, execution=draft.execution,
                    fixed_parameters=draft.fixed_parameters, task_type=draft.task_type, direction=draft.direction,
                    trials_per_model=draft.trials_per_model, early_stopping_patience=draft.early_stopping_patience,
                    search_space_overrides=draft.search_space_overrides,
                )
                data = PendingPlan(run_plan=plan, plan_hash=plan_hash(plan), task_type=draft.task_type).model_dump(mode="json")
            return ToolReply.success(data)
        except ValidationError:
            return ToolReply.failure("INVALID_TOOL_ARGUMENTS", "工具参数未通过类型校验。")
        except ModelError as error:
            return ToolReply.failure(error.code, str(error), details=error.details)
        except DatasetError as error:
            code = "DATASET_NOT_FOUND" if error.status_code == 404 else "DATASET_UNAVAILABLE"
            return ToolReply.failure(code, str(error))
        except (OSError, ValueError, KeyError, *DATABASE_ERRORS):
            # Do not expose local paths, input values or internal exceptions to Qwen.
            logging.getLogger(__name__).exception("Planning tool failed: %s", name)
            return ToolReply.failure("TOOL_INTERNAL_ERROR", "本地数据或配置不可用，请检查服务日志。",
                                     execution_status="FAILED")

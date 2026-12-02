"""Deterministic demo responses; ONLY MCP is real in this offline mode."""

import json

from app.agent.contracts import json_text
from app.agent.qwen import AssistantTurn

DEMO_MESSAGE = "对该数据集的 target 做分类，对比逻辑回归和随机森林，总共 8 个 Trial，以 f1_macro 为指标。"


class ScriptedIrisModel:
    """Fixed test fixture, not a local LLM and not a natural-language parser."""

    async def complete(self, messages, tools):
        observations = {}
        for message in messages:
            if message["role"] == "tool":
                observations.setdefault(message["name"], []).append(json.loads(message["content"]))
        index = sum(message["role"] == "assistant" for message in messages)
        request = json.loads(messages[1]["content"])

        def actions(items):
            return AssistantTurn.model_validate({
                "tool_calls": [
                    {"id": f"demo_{index}_{i}", "type": "function",
                     "function": {"name": name, "arguments": json_text(arguments)}}
                    for i, (name, arguments) in enumerate(items)
                ],
            })

        if "inspect_dataset" not in observations:
            return actions([
                ("inspect_dataset", {"dataset_id": request["dataset_id"]}),
                ("list_models", {"task_type": "classification"}),
            ])
        metadata = observations["inspect_dataset"][-1]
        if not metadata["ok"]:
            return AssistantTurn(content=json_text({"status": "ERROR", "message": "演示数据集不可用。"}))
        if not metadata["data"]["target_column"]:
            return AssistantTurn(content=json_text({"status": "NEEDS_INPUT", "message": "请先保存 target 目标列。"}))
        names = ["LogisticRegression", "RandomForestClassifier"]
        if "get_model_spec" not in observations:
            return actions([("get_model_spec", {"model_name": name}) for name in names])
        if "validate_experiment_plan" not in observations:
            return actions([("validate_experiment_plan", {"plan": {
                "dataset_id": request["dataset_id"], "dataset_sha256": metadata["data"]["sha256"],
                "target_column": metadata["data"]["target_column"], "task_type": "classification",
                "models": names, "total_trials": 8, "metric": "f1_macro",
            }})])
        validated = observations["validate_experiment_plan"][-1]
        return AssistantTurn(content=json_text({
            "status": "PLAN_READY" if validated["ok"] else "ERROR",
            "message": "两模型共用 8 个 Trial，按验证集 f1_macro 搜索；方案等待用户审批。" if validated["ok"] else "演示方案校验失败。",
        }))

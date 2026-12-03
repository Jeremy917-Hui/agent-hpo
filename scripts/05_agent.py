"""B's planning CLI. Run --help. Training is never started by this command."""

import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.config import AgentConfigurationError, AgentSettings
from app.agent.contracts import AgentRequest, json_text
from app.agent.demo import DEMO_MESSAGE, ScriptedIrisModel
from app.agent.qwen import QwenClient
from app.agent.react import run_agent
from app.config import SOURCE_ROOT, Settings
from app.models.base import TaskType


async def plan(arguments, settings, agent_settings):
    # Check credentials before generating data or opening a connection.
    if arguments.mode == "qwen":
        agent_settings.require_qwen()
    if arguments.mode == "scripted" and arguments.message:
        raise ValueError("scripted 模式仅演示固定需求；自定义自然语言请使用 qwen 模式。")
    settings.prepare()
    if arguments.demo:
        spec = importlib.util.spec_from_file_location("baseline_cli", SOURCE_ROOT / "scripts" / "03_baseline.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        dataset_id = module.iris_demo(settings)
    else:
        dataset_id = arguments.dataset_id
    task_type = TaskType.CLASSIFICATION if not arguments.message else (
        None if arguments.task_type == "auto" else TaskType(arguments.task_type))
    request = AgentRequest(dataset_id=dataset_id, message=arguments.message or DEMO_MESSAGE, task_type=task_type)
    folder = settings.log_dir / ("agent_" + uuid4().hex)
    folder.mkdir()
    (folder / "request.json").write_text(json_text({
        "mode": arguments.mode, "request": request.model_dump(mode="json"),
        "qwen_model": agent_settings.model if arguments.mode == "qwen" else None,
    }) + "\n", encoding="utf-8")
    with (folder / "trace.jsonl").open("x", encoding="utf-8") as trace:
        def record(event):
            trace.write(json_text(event) + "\n")
            trace.flush()

        if arguments.mode == "qwen":
            async with QwenClient(agent_settings) as model:
                result = await run_agent(request, model, settings, agent_settings, record)
        else:
            result = await run_agent(request, ScriptedIrisModel(), settings, agent_settings, record)
    (folder / "result.json").write_text(json_text(result.model_dump(mode="json")) + "\n", encoding="utf-8")
    print(json.dumps({
        "mode": arguments.mode, "dataset_id": dataset_id, "status": result.status,
        "message": result.message, "plan": result.plan.model_dump(mode="json") if result.plan else None,
        "error": result.error.model_dump(mode="json") if result.error else None,
        "rounds": result.rounds, "tool_calls": result.tool_calls, "evidence_directory": str(folder),
    }, ensure_ascii=False, indent=2))
    return 0 if result.status in {"PLAN_READY", "NEEDS_INPUT"} else 1


def main():
    parser = argparse.ArgumentParser(description="Qwen + ReAct + MCP planning only; produces PENDING_APPROVAL.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-id")
    source.add_argument("--demo", choices=["iris"])
    parser.add_argument("--mode", choices=["qwen", "scripted"], default="qwen",
                        help="qwen uses the real API; scripted is a fixed response fixture using real MCP.")
    parser.add_argument("--message", help="Natural-language task; qwen mode only.")
    parser.add_argument("--task-type", choices=["auto", *(task.value for task in TaskType)], default="auto")
    args = parser.parse_args()
    try:
        return asyncio.run(plan(args, Settings.load(), AgentSettings.load()))
    except (AgentConfigurationError, ValueError) as error:
        print(json_text({"status": "ERROR", "message": str(error)}), file=sys.stderr)
        return 2
    except Exception:
        # MCP startup errors can be ExceptionGroups; never dump provider bodies/secrets.
        print(json_text({"status": "ERROR", "message": "Agent 或 MCP 连接失败，请检查本地配置及 MCP stderr。"}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

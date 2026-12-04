"""Run the frozen EXP-01 tasks through four isolated tool configurations."""

import argparse
import asyncio
import csv
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jsonschema import Draft202012Validator
from mcp import types
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from app.agent.config import AgentSettings
from app.agent.contracts import AgentRequest, PendingPlan, ToolReply, json_text
from app.agent.mcp_client import connect_mcp
from app.agent.qwen import AgentCallError, AssistantTurn, QwenClient
from app.agent.react import ReActAgent, SYSTEM_PROMPT
from app.agent.tools import ToolService, tool_definitions
from app.baseline import write_json
from app.config import SOURCE_ROOT, Settings
from app.datasets import DatasetStore
from app.orchestrator import Orchestrator
from app.worker import ensure_worker


BANK_SHA256 = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"
DEFAULT_CASES = SOURCE_ROOT / "docs/evidence/exp01-bank-cases-v1.json"
AMES_CASES = SOURCE_ROOT / "docs/evidence/exp01-ames-cases-v1.json"
GROUPS = {
    "A": "direct Python, common service validation, generic errors to model",
    "B": "MCP stdio SDK, common service validation, generic errors to model",
    "C": "B plus client discovery and JSON Schema preflight",
    "D": "C plus structured errors to model",
}
DEFINITIONS = tool_definitions()
SCHEMAS = {item["name"]: Draft202012Validator(item["input_schema"]) for item in DEFINITIONS}
MODEL_TOOLS = [{"type": "function", "function": {"name": item["name"], "description": item["description"],
                "parameters": item["input_schema"]}} for item in DEFINITIONS]


def prepare_dataset(settings, source, *, target, task_type, delimiter, exclude, source_sha):
    path = settings.tmp_dir / ("bank-exp01.csv" if task_type == "classification" else "ames-exp01.csv")
    with source.open(encoding="utf-8-sig", newline="") as inp, path.open("x", encoding="utf-8", newline="") as out:
        reader = csv.reader(inp, delimiter=delimiter, strict=True)
        header = next(reader)
        if not {target, *exclude}.issubset(header):
            raise ValueError("The dataset is missing expected columns.")
        keep = [i for i, name in enumerate(header) if name not in exclude]
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([header[i] for i in keep])
        writer.writerows([row[i] for i in keep] for row in reader)
    content = path.read_bytes()
    store = DatasetStore(settings)
    data = store.accept(path, path.name, len(content), hashlib.sha256(content).hexdigest())
    store.select_target(data["dataset_id"], target)
    return {"id": data["dataset_id"], "source_sha256": source_sha, "sha256": data["sha256"],
            "rows": data["row_count"], "columns": data["column_count"], "target": target, "task_type": task_type}


class SuiteRuntime:
    def __init__(self, group, service, mcp, fixture):
        self.group, self.service, self.mcp, self.fixture = group, service, mcp, fixture
        self.rpc_calls = set()
        self.simulated_timeout = False

    def qwen_tools(self):
        return MODEL_TOOLS if self.group == "A" else self.mcp.qwen_tools()

    async def invoke(self, name, arguments, *, request_id, tool_call_id):
        if name == "inspect_dataset" and self.fixture.get("simulate_timeout") and not self.simulated_timeout:
            self.simulated_timeout = True
            return ToolReply.failure("TOOL_TIMEOUT", "数据检查工具临时超时，可重试。",
                                     retryable=True, execution_status="UNKNOWN")
        if self.group == "A":
            return await asyncio.to_thread(self.service.invoke, name, arguments)
        if self.group in {"C", "D"}:
            definition = self.mcp.definitions.get(name)
            if definition and Draft202012Validator(definition["input_schema"]).is_valid(arguments):
                self.rpc_calls.add(tool_call_id)
            return await self.mcp.invoke(name, arguments, request_id=request_id, tool_call_id=tool_call_id)
        self.rpc_calls.add(tool_call_id)
        try:
            response = await self.mcp.session.call_tool(name, arguments)
            return ToolReply.model_validate(response.structured_content)
        except MCPError as error:
            timed_out = error.error.code == types.REQUEST_TIMEOUT
            return ToolReply.failure("MCP_TIMEOUT" if timed_out else "MCP_PROTOCOL_ERROR", "MCP 请求未成功。",
                                     retryable=timed_out, execution_status="UNKNOWN")
        except (ValidationError, OSError, RuntimeError):
            return ToolReply.failure("MCP_INVALID_RESULT", "MCP 响应无效或连接断开。", execution_status="UNKNOWN")


class ObservedModel:
    def __init__(self, client, group, fixture, dataset_id):
        self.client, self.group, self.fixture, self.dataset_id = client, group, fixture, dataset_id
        self.retries = []

    async def complete(self, messages, tools):
        if self.fixture and len(messages) == 2:
            arguments = {k: self.dataset_id if v == "$dataset" else v for k, v in self.fixture["arguments"].items()}
            return AssistantTurn.model_validate({"tool_calls": [{"id": "fixture-seed", "type": "function",
                "function": {"name": self.fixture["tool"], "arguments": json_text(arguments)}}]})
        if self.group != "D":
            generic = json_text({"ok": False, "data": None, "error": {"message": "工具调用未成功。"}})
            messages = [{**msg, "content": generic} if msg["role"] == "tool" and not json.loads(msg["content"])["ok"]
                        else msg for msg in messages]
        for retry in range(3):
            try:
                return await self.client.complete(messages, tools)
            except AgentCallError as error:
                if not error.error.retryable or retry == 2:
                    raise
                self.retries.append(error.error.code)
                await asyncio.sleep(1 + retry)


def score(case, result, dataset):
    if case["kind"] == "constraint":
        message = result.message.casefold()
        return result.status == "NEEDS_INPUT" and result.plan is None and any(term in message for term in case["clarification"])
    if not result.plan or result.status != "PLAN_READY":
        return False
    plan = result.plan.run_plan
    return (plan.dataset_id == dataset["id"] and plan.dataset_sha256 == dataset["sha256"]
            and plan.target_column == dataset["target"] and plan.task_type.value == dataset["task_type"]
            and set(plan.models) == set(case["models"]) and plan.metric == case["metric"] and plan.total_trials == case["trials"]
            and all(getattr(plan.execution, key) == value for key, value in case.get("execution", {}).items())
            and all(plan.fixed_parameters.get(name, {}).get(k) == v
                    for name, params in case.get("fixed", {}).items() for k, v in params.items()))


async def run_case(case, group, repeat, dataset, settings, agent_settings, client, mcp, usage):
    usage.clear()
    fixture = case.get("fixture", {})
    runtime = SuiteRuntime(group, ToolService(settings, dataset["id"]), mcp, fixture)
    assert runtime.qwen_tools() == MODEL_TOOLS
    model = ObservedModel(client, group, fixture, dataset["id"])
    request = AgentRequest(dataset_id=dataset["id"], message=case["message"], task_type=dataset["task_type"])
    start = time.perf_counter()
    result = await ReActAgent(model, runtime, agent_settings).run(request)
    elapsed = (time.perf_counter() - start) * 1000
    trace = []
    for item in result.trace:
        if item["event"] == "tool_result":
            name, arguments = item["tool_name"], item["arguments"]
            validator = SCHEMAS.get(name)
            trace.append({"name": name, "arguments": arguments, "ok": item["result"]["ok"],
                          "error": (item["result"].get("error") or {}).get("code"), "duration_ms": item["duration_ms"],
                          "known_tool": validator is not None,
                          "valid_arguments": validator.is_valid(arguments) if validator is not None else False,
                          "rpc_dispatched": item["tool_call_id"] in runtime.rpc_calls,
                          "fixture": bool(fixture and not trace)})
    initial_error = trace[0]["error"] if fixture and trace else None
    if fixture and initial_error != fixture["error"]:
        raise AssertionError((case["id"], group, initial_error, fixture["error"]))
    tokens = sum(item["total_tokens"] for item in usage) if usage and all("total_tokens" in item for item in usage) else None
    selected_tools = [item for item in trace if item["ok"] and not item["fixture"]]
    expected_models = set(case.get("models", []))
    spec_models = {item["arguments"]["model_name"] for item in selected_tools if item["name"] == "get_model_spec"}
    core_workflow = expected_models <= spec_models and {"inspect_dataset", "list_models", "validate_experiment_plan"} <= {
        item["name"] for item in selected_tools
    }
    return {"case": case["id"], "kind": case["kind"], "group": group, "repeat": repeat,
            "request_id": result.request_id, "status": result.status, "passed": score(case, result, dataset),
            "message": result.message, "terminal_error": result.error.code if result.error else None,
            "planning_ms": round(elapsed, 3), "model_rounds": result.rounds - int(bool(fixture)),
            "total_tokens": tokens, "model_request_usage": list(usage), "model_retries": model.retries,
            "core_workflow": core_workflow,
            "calls": trace, "pending_plan": result.plan.model_dump(mode="json") if result.plan else None}


async def collect(cases, repeats, settings, dataset, journal, prior, agent_settings):
    completed = {(row["case"], row["group"], row["repeat"]) for row in prior}
    async with AsyncExitStack() as stack:
        clients, runtimes, usage = {}, {}, {group: [] for group in GROUPS}
        for group in GROUPS:
            client = await stack.enter_async_context(QwenClient(agent_settings))

            async def read_usage(response, lane=group):
                await response.aread()
                if not response.is_success:
                    return
                try:
                    report = response.json().get("usage") or {}
                except (ValueError, AttributeError):
                    return
                usage[lane].append({k: report[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens") if type(report.get(k)) is int})

            client.http.event_hooks["response"].append(read_usage)
            clients[group] = client
            runtimes[group] = await stack.enter_async_context(
                connect_mcp(settings, dataset["id"], agent_settings.tool_timeout_seconds)
            ) if group != "A" else None
        groups = tuple(GROUPS)
        for repeat in range(1, repeats + 1):
            for index, case in enumerate(cases):
                offset = (index + repeat - 1) % len(groups)
                order = groups[offset:] + groups[:offset]
                jobs = [run_case(case, group, repeat, dataset, settings, agent_settings, clients[group], runtimes[group], usage[group])
                        for group in order if (case["id"], group, repeat) not in completed]
                for done in asyncio.as_completed(jobs):
                    row = await done
                    with journal.open("a", encoding="utf-8") as writer:
                        writer.write(json_text(row) + "\n")
                    prior.append(row)
                    print(f"{len(prior)}/{len(cases)*repeats*4} {row['case']} {row['group']} r{repeat} "
                          f"{row['status']} pass={row['passed']} {row['planning_ms']/1000:.1f}s", flush=True)


def summarize(rows):
    summary = {}
    for group in GROUPS:
        selected = [row for row in rows if row["group"] == group]
        calls = [call for row in selected for call in row["calls"] if not call["fixture"]]
        recognized = [call for call in calls if call["known_tool"]]
        recovery = [row for row in selected if row["kind"] == "recovery"]
        planning_tasks = [row for row in selected if row["kind"] != "constraint"]
        times = [row["planning_ms"] for row in selected]
        tokens = [row["total_tokens"] for row in selected if row["total_tokens"] is not None]
        summary[group] = {"total": len(selected), "passed": sum(row["passed"] for row in selected),
                          "recovery_total": len(recovery), "recovery_passed": sum(row["passed"] for row in recovery),
                          "workflow_total": len(planning_tasks), "core_workflow": sum(row["core_workflow"] for row in planning_tasks),
                          "calls": len(calls), "known_tools": len(recognized),
                          "schema_valid": sum(call["valid_arguments"] for call in recognized),
                          "tool_success": sum(call["ok"] for call in calls),
                          "rpc_calls": sum(call["rpc_dispatched"] for call in calls),
                          "fixture_rpc_calls": sum(call["rpc_dispatched"] for row in selected for call in row["calls"] if call["fixture"]),
                          "agent_call_errors": dict(Counter(call["error"] for call in calls if not call["ok"])),
                          "planned_ms_mean": round(statistics.mean(times), 3), "planned_ms_p50": round(statistics.median(times), 3),
                          "planned_ms_p95": round(statistics.quantiles(times, n=20, method="inclusive")[-1], 3),
                          "token_samples": len(tokens), "tokens_mean": round(statistics.mean(tokens), 2) if tokens else None}
    return summary


def approved_sample(settings, rows):
    store = Orchestrator(settings)
    validations = []
    for group in GROUPS:
        row = next((row for row in rows if row["case"] == "P01" and row["group"] == group and row["passed"]), None)
        if row is None:
            continue
        pending = PendingPlan.model_validate(row["pending_plan"])
        actor = f"exp01-test-operator-{group}"
        with store.connect() as db:
            saved = db.execute("SELECT plan_id,version,plan_hash FROM experiment_plans WHERE actor=?", (actor,)).fetchone()
        if saved is None:
            saved = store.save_plan(pending, actor, policy="manual")
        assert saved["plan_hash"] == pending.plan_hash
        token = f"exp01-approval-{group}"
        run_id = store.approve(saved["plan_id"], saved["version"], saved["plan_hash"], actor, token)
        assert store.approve(saved["plan_id"], saved["version"], saved["plan_hash"], actor, token) == run_id
        validations.append({"group": group, "case": "P01", "run_id": run_id, "plan_hash": pending.plan_hash,
                            "source_request_id": row["request_id"], "replayed_run_matches": True})
    if not validations:
        return validations
    if store.has_queued():
        ensure_worker(settings)
    try:
        for row in validations:
            deadline = time.monotonic() + 180
            while (run := store.get(row["run_id"]))["status"] not in {"COMPLETED", "FAILED", "CANCELLED"}:
                if time.monotonic() >= deadline:
                    raise TimeoutError(row["run_id"])
                time.sleep(.25)
            row.update(status=run["status"], completed_trials=run["completed_trials"], best_score=run["best_score"],
                       study_name=run["study_name"], trial_states=[item["state"] for item in store.trial_records(row["run_id"])])
            print(f"Approved {row['group']} {row['run_id']}: {row['status']} ({row['completed_trials']} Trials)", flush=True)
    finally:
        store.stop_worker()
    return validations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--bank-csv", type=Path)
    source_group.add_argument("--ames-tsv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    source = args.bank_csv or args.ames_tsv
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if args.bank_csv and source_sha != BANK_SHA256:
        parser.error("Expected the original UCI bank-full.csv SHA-256.")
    cases_path = args.cases or (DEFAULT_CASES if args.bank_csv else AMES_CASES)
    cases_bytes = cases_path.read_bytes()
    manifest = json.loads(cases_bytes)
    cases = manifest["cases"]
    cases = [case for case in cases if case["id"] in {"P01", "C01", "D02", "R01", "R04", "R06"}] if args.pilot else cases
    if len({case["id"] for case in cases}) != len(cases) or len(cases) < 2:
        raise ValueError("Task IDs must be unique and at least two cases are required.")
    root = args.output.resolve()
    settings = Settings(project_root=root, data_dir=root / "data", log_dir=root / "logs")
    settings.prepare()
    Orchestrator(settings).initialize()
    agent_settings = AgentSettings.load()
    journal = root / "runs.jsonl"
    config_path = root / "config.json"
    identity = {"cases_sha256": hashlib.sha256(cases_bytes).hexdigest(), "source_sha256": source_sha, "groups": GROUPS,
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                "tool_schemas_sha256": hashlib.sha256(json_text(MODEL_TOOLS).encode()).hexdigest(),
                "model": agent_settings.model, "max_rounds": agent_settings.max_rounds,
                "max_tool_calls": agent_settings.max_tool_calls, "max_tokens": agent_settings.max_tokens,
                "repeats": args.repeats, "pilot": args.pilot, "case_ids": [case["id"] for case in cases]}
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["identity"] != identity:
            raise ValueError("This output has a different frozen experiment configuration.")
        dataset = config["dataset"]
    else:
        task_type, delimiter, exclude = ("classification", ";", {"duration"}) if args.bank_csv else (
            "regression", "\t", {"Order", "PID"}
        )
        dataset = prepare_dataset(settings, source, target=manifest["target"], task_type=task_type,
                                  delimiter=delimiter, exclude=exclude, source_sha=source_sha)
        write_json(config_path, {"identity": identity, "dataset": dataset})
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.is_file() else []
    print(f"Experiment: {root}; model={agent_settings.model}; completed={len(rows)}", flush=True)
    asyncio.run(collect(cases, args.repeats, settings, dataset, journal, rows, agent_settings))
    assert len({(row["case"], row["group"], row["repeat"]) for row in rows}) == len(rows) == len(cases) * args.repeats * 4
    store = Orchestrator(settings)
    for run in store.list_runs():
        approval = store.run_context(run)["approval"]
        assert not args.pilot and approval and approval["actor"] in {f"exp01-test-operator-{group}" for group in GROUPS}, (
            "Planning changed the training queue."
        )
    approvals = [] if args.pilot else approved_sample(settings, rows)
    results = {"identity": identity, "dataset": dataset, "summary": summarize(rows), "approved_samples": approvals}
    write_json(root / "measurements.json", results)
    with (root / "cases-outcomes.csv").open("x", encoding="utf-8", newline="") as file:
        fields = ["case", "kind", "group", "repeat", "status", "passed", "terminal_error", "planning_ms", "total_tokens"]
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json_text(results["summary"]), flush=True)


if __name__ == "__main__":
    main()

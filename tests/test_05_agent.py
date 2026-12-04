"""Real stdio MCP integration + scripted model and HTTP transport unit tests."""

import asyncio
import csv
import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import psutil
import pytest
from mcp import types
from mcp.shared.exceptions import MCPError

from app.agent.config import AgentConfigurationError, AgentSettings
from app.agent.contracts import AgentRequest, json_text, plan_hash
from app.agent.demo import DEMO_MESSAGE, ScriptedIrisModel
from app.agent.mcp_client import MCPToolRuntime, connect_mcp, server_parameters
from app.agent.qwen import AgentCallError, AssistantTurn, QwenClient, parse_arguments
from app.agent.react import run_agent
from app.agent.tools import ToolService, tool_definitions
from app.datasets import DatasetStore
from app.models.base import TaskType
from app.models.registry import list_models
from app.runs import RunPlan
from test_00_foundation import isolated_settings


def dataset_fixture(target=True):
    settings = isolated_settings()
    settings.prepare()
    store = DatasetStore(settings)
    store.initialize()
    staged = settings.tmp_dir / "classification.csv"
    with staged.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["x", "y", "target"])
        writer.writerows([i, i % 3, "a" if i < 15 else "b"] for i in range(30))
    raw = staged.read_bytes()
    metadata = store.accept(staged, staged.name, len(raw), hashlib.sha256(raw).hexdigest())
    if target:
        store.select_target(metadata["dataset_id"], "target")
    request = AgentRequest(dataset_id=metadata["dataset_id"], message=DEMO_MESSAGE)
    return settings, request


def draft_for(settings, request):
    return {
        "dataset_id": request.dataset_id,
        "dataset_sha256": DatasetStore(settings).record(request.dataset_id)["sha256"],
        "target_column": "target", "task_type": "classification",
        "models": ["LogisticRegression", "RandomForestClassifier"],
        "total_trials": 8, "metric": "f1_macro",
    }


def actions(*items, prefix="call"):
    return AssistantTurn.model_validate({"tool_calls": [
        {"id": f"{prefix}_{i}", "type": "function", "function": {
            "name": name, "arguments": json_text(args) if not isinstance(args, str) else args,
        }} for i, (name, args) in enumerate(items)
    ]})


def final(status="PLAN_READY", message="完成"):
    return AssistantTurn(content=json_text({"status": status, "message": message}))


class SequenceModel:
    def __init__(self, turns):
        self.turns = iter(turns)
        self.histories = []

    async def complete(self, messages, tools):
        self.histories.append(deepcopy(messages))
        return next(self.turns)


def no_runs(settings):
    with DatasetStore(settings).connect() as db:
        table = db.execute("SELECT name FROM sqlite_master WHERE name='hpo_runs'").fetchone()
        assert table is None or db.execute("SELECT count(*) FROM hpo_runs").fetchone()[0] == 0
    assert list((settings.data_dir / "runs").iterdir()) == []


def test_real_mcp_discovery_contracts_scope_and_server_validation():
    settings, request = dataset_fixture()

    async def exercise():
        async with connect_mcp(settings, request.dataset_id) as runtime:
            assert set(runtime.definitions) == {
                "inspect_dataset", "list_models", "get_model_spec", "validate_model_config", "validate_experiment_plan",
            }
            listed = await runtime.session.list_tools()
            assert all(tool.annotations.read_only_hint for tool in listed.tools)
            assert all(tool.output_schema for tool in listed.tools)
            # Bypass client schema checks to prove server validation is independent.
            invalid = await runtime.session.call_tool("inspect_dataset", {"dataset_id": request.dataset_id, "code": "x"})
            assert invalid.is_error and invalid.structured_content["error"]["code"] == "INVALID_TOOL_ARGUMENTS"
            unknown = await runtime.session.call_tool("submit_run", {})
            assert unknown.is_error and unknown.structured_content["error"]["code"] == "TOOL_NOT_FOUND"
            result = await runtime.invoke("inspect_dataset", {"dataset_id": request.dataset_id},
                                          request_id="request", tool_call_id="call")
            assert result.ok and result.data["row_count"] == 30
            assert not {"preview", "original_filename", "encoding"} & result.data.keys()
            assert result.data["target_column"] == "target"
            other = await runtime.invoke("inspect_dataset", {"dataset_id": "dataset_" + "0" * 32},
                                         request_id="request", tool_call_id="other")
            assert other.error.code == "DATASET_SCOPE_VIOLATION"
            for task in ("classification", "regression", "clustering", "dimensionality_reduction"):
                ranked = await runtime.invoke("list_models", {"task_type": task},
                                              request_id="request", tool_call_id=task)
                assert ranked.ok and len(ranked.data["models"]) == len(list_models(TaskType(task)))
            configured = await runtime.invoke("validate_model_config", {"model_name": "SVR", "task_type": "regression"},
                                               request_id="request", tool_call_id="model_config")
            assert configured.ok and configured.data["metrics"]["rmse"] == "minimize"
    asyncio.run(exercise())
    no_runs(settings)


def test_real_mcp_react_plan_matches_existing_run_contract_and_releases_child():
    settings, request = dataset_fixture()
    children_before = {child.pid for child in psutil.Process().children(recursive=True)}
    result = asyncio.run(run_agent(request, ScriptedIrisModel(), settings, AgentSettings()))
    assert result.status == "PLAN_READY" and result.plan.status == "PENDING_APPROVAL"
    assert result.rounds == 4 and result.tool_calls == 5
    plan = RunPlan.model_validate(result.plan.run_plan.model_dump(mode="json"))
    assert result.plan.plan_hash == plan_hash(plan)
    assert plan.dataset_id == request.dataset_id and plan.total_trials == 8
    assert plan.model_specs.keys() == {"LogisticRegression", "RandomForestClassifier"}
    assert [item["tool_name"] for item in result.trace if item["event"] == "tool_result"] == [
        "inspect_dataset", "list_models", "get_model_spec", "get_model_spec", "validate_experiment_plan",
    ]
    assert all(item["request_id"] == result.request_id for item in result.trace)
    assert not {child.pid for child in psutil.Process().children(recursive=True)} - children_before
    no_runs(settings)


def test_missing_user_target_returns_needs_input_without_plan():
    settings, request = dataset_fixture(target=False)
    result = asyncio.run(run_agent(request, ScriptedIrisModel(), settings, AgentSettings()))
    assert result.status == "NEEDS_INPUT" and result.plan is None
    assert result.error.code == "TARGET_CONFIRMATION_REQUIRED" and result.rounds == 1
    reply = ToolService(settings).invoke("validate_experiment_plan", {"plan": draft_for(settings, request)})
    assert reply.error.code == "TARGET_CONFIRMATION_REQUIRED"
    no_runs(settings)


@pytest.mark.parametrize("patch,code", [
    ({"models": ["XGBoost"]}, "MODEL_NOT_FOUND"),
    ({"models": ["LogisticRegression", "LogisticRegression"]}, "INVALID_RUN_BUDGET"),
    ({"total_trials": 1}, "INVALID_RUN_BUDGET"),
    ({"total_trials": True}, "INVALID_TOOL_ARGUMENTS"),
    ({"total_trials": "8"}, "INVALID_TOOL_ARGUMENTS"),
    ({"total_trials": 201}, "INVALID_RUN_BUDGET"),
    ({"total_trials": 401}, "INVALID_TOOL_ARGUMENTS"),
    ({"trials_per_model": 101}, "INVALID_TOOL_ARGUMENTS"),
    ({"dataset_sha256": "0" * 64}, "DATASET_CHANGED"),
    ({"target_column": "x"}, "TARGET_MISMATCH"),
    ({"task_type": "regression"}, "TASK_MISMATCH"),
    ({"metric": "rmse"}, "UNSUPPORTED_METRIC"),
    ({"direction": "minimize"}, "METRIC_DIRECTION_MISMATCH"),
    ({"model_specs": {}}, "INVALID_TOOL_ARGUMENTS"),
    ({"execution": {"device": "cuda"}}, "UNSUPPORTED_RESOURCE"),
    ({"execution": {"cpu_threads": 2}}, "UNSUPPORTED_RESOURCE"),
    ({"fixed_parameters": {"LogisticRegression": {"C": -1}}}, "INVALID_PARAMETER"),
    ({"fixed_parameters": {"LogisticRegression": {"n_jobs": 10}}}, "UNKNOWN_PARAMETER"),
    ({"fixed_parameters": {"XGBoost": {}}}, "INVALID_MODEL_PARAMETERS"),
])
def test_plan_validation_rejects_invalid_or_invented_config(patch, code):
    settings, request = dataset_fixture()
    draft = {**draft_for(settings, request), **patch}
    reply = ToolService(settings).invoke("validate_experiment_plan", {"plan": draft})
    assert not reply.ok and reply.error.code == code
    assert reply.error.execution_status == "NOT_EXECUTED"
    no_runs(settings)


def test_multiple_actions_all_receive_matching_observations_and_error_recovery():
    settings, request = dataset_fixture()
    model = SequenceModel([
        actions(("get_model_spec", {"model_name": "XGBoost"}),
                ("list_models", {"task_type": "classification"}), prefix="first"),
        actions(("get_model_spec", {"model_name": "LogisticRegression"}),
                ("get_model_spec", "{bad json"), prefix="second"),
        final("NEEDS_INPUT", "指定模型未注册，请确认可用模型。"),
    ])
    result = asyncio.run(run_agent(request, model, settings, AgentSettings()))
    assert result.status == "NEEDS_INPUT" and result.tool_calls == 4
    second_history = model.histories[1]
    observations = [item for item in second_history if item["role"] == "tool"]
    assert [item["tool_call_id"] for item in observations] == ["first_0", "first_1"]
    assert json.loads(observations[0]["content"])["error"]["code"] == "MODEL_NOT_FOUND"
    assert json.loads(observations[1]["content"])["ok"]
    last = [item for item in model.histories[2] if item["role"] == "tool"][-1]
    assert last["tool_call_id"] == "second_1"
    assert json.loads(last["content"])["error"]["code"] == "INVALID_TOOL_ARGUMENTS"
    no_runs(settings)


def test_refuses_invented_final_plan_and_validation_without_discovery_evidence():
    settings, request = dataset_fixture()
    model = SequenceModel([
        actions(("validate_experiment_plan", {"plan": draft_for(settings, request)})),
        final(),
    ])
    result = asyncio.run(run_agent(request, model, settings, AgentSettings()))
    assert result.status == "ERROR" and result.error.code == "PLAN_NOT_VALIDATED"
    observation = [item for item in result.trace if item["event"] == "tool_result"][0]
    assert observation["result"]["error"]["code"] == "PLAN_EVIDENCE_REQUIRED"
    no_runs(settings)


@pytest.mark.parametrize("task_type,other_task_type", [
    ("classification", "regression"),
    ("regression", "classification"),
])
def test_filtered_model_discovery_retains_earlier_evidence(task_type, other_task_type):
    settings, request = dataset_fixture()
    draft = draft_for(settings, request)
    if task_type == "regression":
        DatasetStore(settings).select_target(request.dataset_id, "x")
        request = AgentRequest(dataset_id=request.dataset_id, message="预测 x", task_type=TaskType.REGRESSION)
        draft.update(target_column="x", task_type=task_type, models=["LinearRegression"], metric="mae")
    model = SequenceModel([
        actions(("inspect_dataset", {"dataset_id": request.dataset_id}),
                ("list_models", {"task_type": task_type}),
                *(("get_model_spec", {"model_name": name}) for name in draft["models"]), prefix="first"),
        actions(("list_models", {"task_type": other_task_type}), prefix="other_task"),
        actions(("validate_experiment_plan", {"plan": draft}), prefix="validate"),
        final(),
    ])

    result = asyncio.run(run_agent(request, model, settings, AgentSettings()))

    assert result.status == "PLAN_READY"
    assert result.plan.run_plan.models == tuple(draft["models"])
    assert result.plan.run_plan.task_type == TaskType(task_type)
    no_runs(settings)


@pytest.mark.parametrize("corrected", [True, False])
def test_agent_retries_the_draft_or_explains_which_target_to_confirm(corrected):
    settings, request = dataset_fixture()
    draft = draft_for(settings, request)
    model = SequenceModel([
        actions(("inspect_dataset", {"dataset_id": request.dataset_id}),
                ("list_models", {"task_type": "classification"}),
                ("get_model_spec", {"model_name": "LogisticRegression"}),
                ("get_model_spec", {"model_name": "RandomForestClassifier"}), prefix="evidence"),
        actions(("validate_experiment_plan", {"plan": {**draft, "target_column": "x"}}), prefix="wrong"),
        *([actions(("validate_experiment_plan", {"plan": draft}), prefix="corrected")] if corrected else []),
        final(),
    ])
    result = asyncio.run(run_agent(request, model, settings, AgentSettings()))
    if corrected:
        assert result.status == "PLAN_READY" and result.plan.run_plan.target_column == "target"
    else:
        assert result.status == "NEEDS_INPUT" and result.plan is None
        assert result.error.code == "TARGET_MISMATCH" and "「x」" in result.message and "「target」" in result.message
    no_runs(settings)


def test_failed_revalidation_does_not_return_previous_good_plan():
    settings, request = dataset_fixture()
    draft = draft_for(settings, request)
    model = SequenceModel([
        actions(("inspect_dataset", {"dataset_id": request.dataset_id}),
                ("list_models", {"task_type": "classification"}),
                ("get_model_spec", {"model_name": "LogisticRegression"}),
                ("get_model_spec", {"model_name": "RandomForestClassifier"}), prefix="evidence"),
        actions(("validate_experiment_plan", {"plan": draft}), prefix="good"),
        actions(("validate_experiment_plan", {"plan": {**draft, "metric": "rmse"}}), prefix="bad"),
        final(),
    ])
    result = asyncio.run(run_agent(request, model, settings, AgentSettings()))
    assert result.status == "ERROR" and result.plan is None
    observations = [
        item for item in result.trace if item.get("tool_name") == "validate_experiment_plan"
    ]
    assert observations[0]["result"]["ok"] and not observations[1]["result"]["ok"]


def test_round_and_tool_limits_stop_without_running_extra_actions():
    settings, request = dataset_fixture()
    model = SequenceModel([actions(("list_models", {}))])
    result = asyncio.run(run_agent(request, model, settings, AgentSettings(max_rounds=1)))
    assert result.status == "LIMIT_REACHED" and result.tool_calls == 1
    model = SequenceModel([actions(("list_models", {}), ("get_model_spec", {"model_name": "LogisticRegression"}))])
    result = asyncio.run(run_agent(request, model, settings, AgentSettings(max_tool_calls=1)))
    assert result.status == "LIMIT_REACHED" and result.tool_calls == 0
    no_runs(settings)


def test_duplicate_tool_id_is_a_protocol_error():
    settings, request = dataset_fixture()
    model = SequenceModel([actions(("list_models", {})), actions(("list_models", {}))])
    result = asyncio.run(run_agent(request, model, settings, AgentSettings()))
    assert result.status == "ERROR" and result.error.code == "DUPLICATE_TOOL_CALL_ID"
    assert result.tool_calls == 1


@pytest.mark.parametrize("text", ["[]", "null", "{}", "```json\n{}\n```"])
def test_invalid_final_response_returns_structured_error(text):
    settings, request = dataset_fixture()
    result = asyncio.run(run_agent(request, SequenceModel([AssistantTurn(content=text)]), settings, AgentSettings()))
    assert result.status == "ERROR" and result.error.code == "INVALID_FINAL_RESPONSE"


@pytest.mark.parametrize("text", ['{"C":NaN}', '{"C":Infinity}', '{"x":1,"x":2}', 'null', '[]'])
def test_non_json_or_ambiguous_arguments_rejected(text):
    with pytest.raises(AgentCallError, match="JSON"):
        parse_arguments(text)


def test_mcp_timeout_and_invalid_result_are_structured_and_not_retried():
    definition = tool_definitions()
    session = SimpleNamespace(call_tool=AsyncMock(side_effect=MCPError(types.REQUEST_TIMEOUT, "private detail")))
    runtime = MCPToolRuntime(session, definition, 0.01)
    reply = asyncio.run(runtime.invoke("list_models", {}, request_id="request", tool_call_id="call"))
    assert reply.error.code == "MCP_TIMEOUT" and reply.error.retryable
    assert reply.error.execution_status == "UNKNOWN" and session.call_tool.await_count == 1
    assert "private detail" not in reply.model_dump_json()
    session.call_tool = AsyncMock(return_value=types.CallToolResult(
        content=[], structured_content={"ok": True, "data": {}}, is_error=True,
    ))
    reply = asyncio.run(runtime.invoke("list_models", {}, request_id="request", tool_call_id="call"))
    assert reply.error.code == "MCP_INVALID_RESULT"
    session.call_tool = AsyncMock(side_effect=RuntimeError("SDK output schema error with private detail"))
    reply = asyncio.run(runtime.invoke("list_models", {}, request_id="request", tool_call_id="call"))
    assert reply.error.code == "MCP_INVALID_RESULT" and "private detail" not in reply.model_dump_json()


def test_client_schema_check_occurs_before_transport():
    session = SimpleNamespace(call_tool=AsyncMock())
    runtime = MCPToolRuntime(session, tool_definitions(), 1)
    reply = asyncio.run(runtime.invoke("list_models", {"task_type": "code"}, request_id="r", tool_call_id="c"))
    assert reply.error.code == "INVALID_TOOL_ARGUMENTS"
    session.call_tool.assert_not_awaited()


def qwen_response(message=None, finish_reason="stop"):
    return {"choices": [{"finish_reason": finish_reason, "message": message or {
        "role": "assistant", "content": '{"status":"NEEDS_INPUT","message":"请明确任务"}',
    }}]}


def test_qwen_http_contract_includes_discovered_tools_and_matching_tool_history():
    captured = []
    tool = actions(("list_models", {})).tool_calls[0]
    messages = [{"role": "system", "content": "instructions"},
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": None, "tool_calls": [tool.model_dump()]},
                {"role": "tool", "tool_call_id": tool.id, "content": '{"ok":true,"data":{}}'}]

    def handler(request):
        captured.append(request)
        return httpx.Response(200, json=qwen_response())

    async def exercise():
        async with QwenClient(AgentSettings(api_key="unit-test-secret"), httpx.MockTransport(handler)) as model:
            return await model.complete(messages, [{"type": "function", "function": {
                "name": "list_models", "parameters": {"type": "object"},
            }}])
    turn = asyncio.run(exercise())
    assert turn.content and not turn.tool_calls
    payload = json.loads(captured[0].content)
    assert str(captured[0].url) == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    assert payload["messages"] == messages and payload["tools"][0]["function"]["name"] == "list_models"
    assert payload["enable_thinking"] is False
    assert captured[0].headers["authorization"] == "Bearer unit-test-secret"
    assert "unit-test-secret" not in repr(AgentSettings(api_key="unit-test-secret"))


def test_qwen_adapter_react_and_real_mcp_work_together_with_mock_http():
    settings, request = dataset_fixture()
    received = []

    async def handler(http_request):
        payload = json.loads(http_request.content)
        received.append(payload)
        turn = await ScriptedIrisModel().complete(payload["messages"], payload["tools"])
        return httpx.Response(200, json=qwen_response(
            turn.as_message(), "tool_calls" if turn.tool_calls else "stop",
        ))

    async def exercise():
        agent_settings = AgentSettings(api_key="mock-api-key")
        async with QwenClient(agent_settings, httpx.MockTransport(handler)) as model:
            return await run_agent(request, model, settings, agent_settings)
    result = asyncio.run(exercise())
    assert result.status == "PLAN_READY" and len(received) == 4
    assert result.tool_calls == 5
    final_history = received[-1]["messages"]
    action_ids = [call["id"] for message in final_history if message["role"] == "assistant"
                  for call in message.get("tool_calls", [])]
    observation_ids = [message["tool_call_id"] for message in final_history if message["role"] == "tool"]
    assert action_ids == observation_ids
    assert all("inputSchema" not in tool["function"] for tool in received[0]["tools"])
    no_runs(settings)


@pytest.mark.parametrize("status,code,retryable", [
    (401, "QWEN_AUTH_ERROR", False), (403, "QWEN_AUTH_ERROR", False),
    (429, "QWEN_HTTP_ERROR", True), (500, "QWEN_HTTP_ERROR", True),
    (302, "QWEN_HTTP_ERROR", False),
])
def test_qwen_http_errors_redact_provider_body_and_do_not_retry(status, code, retryable):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, json={"error": "echoed-secret"}, headers={"location": "https://other.example"})

    async def exercise():
        async with QwenClient(AgentSettings(api_key="unit-test-secret"), httpx.MockTransport(handler)) as model:
            await model.complete([], [])
    with pytest.raises(AgentCallError) as caught:
        asyncio.run(exercise())
    assert caught.value.error.code == code and caught.value.error.retryable == retryable
    assert "echoed-secret" not in caught.value.error.model_dump_json()
    assert len(requests) == 1


@pytest.mark.parametrize("payload", [
    {}, {"choices": []}, {"choices": None},
    qwen_response({"role": "assistant", "content": None}),
    qwen_response(finish_reason="length"),
    qwen_response({"role": "assistant", "tool_calls": [
        {"id": "same", "type": "function", "function": {"name": "list_models", "arguments": "{}"}},
        {"id": "same", "type": "function", "function": {"name": "list_models", "arguments": "{}"}},
    ]}, finish_reason="tool_calls"),
])
def test_malformed_or_incomplete_qwen_responses(payload):
    async def exercise():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
        async with QwenClient(AgentSettings(api_key="test"), transport) as model:
            await model.complete([], [])
    with pytest.raises(AgentCallError) as caught:
        asyncio.run(exercise())
    assert caught.value.error.code == "QWEN_PROTOCOL_ERROR"


def test_qwen_timeout_returns_unknown_without_exposing_request():
    def handler(request):
        raise httpx.ReadTimeout("secret in provider error", request=request)

    async def exercise():
        async with QwenClient(AgentSettings(api_key="test"), httpx.MockTransport(handler)) as model:
            await model.complete([], [])
    with pytest.raises(AgentCallError) as caught:
        asyncio.run(exercise())
    assert caught.value.error.code == "QWEN_TIMEOUT"
    assert caught.value.error.execution_status == "UNKNOWN"
    assert "secret" not in str(caught.value)


def test_missing_key_and_invalid_settings_fail_early(monkeypatch):
    with pytest.raises(AgentConfigurationError, match="LLM_API_KEY"):
        QwenClient(AgentSettings())
    for kwargs in ({"base_url": "http://remote.example"}, {"max_rounds": 0}, {"tool_timeout_seconds": float("nan")}):
        with pytest.raises(AgentConfigurationError):
            AgentSettings(**kwargs)
    monkeypatch.setattr("app.agent.config.dotenv_values", lambda path: {"LLM_API_KEY": "file-fixture"})
    monkeypatch.setenv("LLM_API_KEY", "process-fixture")
    monkeypatch.setenv("QWEN_API_KEY", "legacy-fixture")
    monkeypatch.setenv("AGENT_MAX_ROUNDS", "3")
    settings = AgentSettings.load()
    assert settings.api_key == "process-fixture" and settings.max_rounds == 3
    paths, request = dataset_fixture()
    child = server_parameters(paths, request.dataset_id)
    assert not any(key.startswith(("QWEN", "LLM")) for key in child.env)
    assert child.env["MCP_DATASET_ID"] == request.dataset_id



def test_class_histogram_preview_does_not_hide_a_rare_class():
    settings = isolated_settings()
    settings.prepare()
    store = DatasetStore(settings)
    store.initialize()
    staged = settings.tmp_dir / "rare-target.csv"
    with staged.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["feature", "target"])
        for label in range(21):
            writer.writerows([i, f"label-{label}"] for i in range(1 if label == 20 else 8))
    content = staged.read_bytes()
    dataset_id = store.accept(staged, "rare-target.csv", len(content), hashlib.sha256(content).hexdigest())["dataset_id"]
    store.select_target(dataset_id, "target")
    request = AgentRequest(dataset_id=dataset_id, message=DEMO_MESSAGE)
    result = ToolService(settings).invoke("validate_experiment_plan", {"plan": draft_for(settings, request)})
    assert result.error.code == "INSUFFICIENT_CLASS_SAMPLES"

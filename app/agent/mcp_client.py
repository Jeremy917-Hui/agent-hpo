"""Scoped stdio MCP connection; discover schemas before invoking any tool."""

import asyncio
import sys
from contextlib import asynccontextmanager

from jsonschema import Draft202012Validator
from mcp import types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import MCPError
from pydantic import ValidationError

from app.agent.contracts import ToolReply
from app.agent.qwen import AgentCallError
from app.config import SOURCE_ROOT
from app.tool_calls import ToolCallStore
from app.tool_runtime import Effect, RetryPolicy, ToolContext, ToolError as RuntimeErrorReply, ToolRuntime


def server_parameters(settings, dataset_id):
    # Explicit path/resource configuration only; Qwen keys are never forwarded.
    return StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], cwd=str(SOURCE_ROOT),
        env={
            "PROJECT_ROOT": str(settings.project_root), "DATA_DIR": str(settings.data_dir),
            "LOG_DIR": str(settings.log_dir), "MIN_FREE_DISK_GIB": str(settings.min_free_disk_gib),
            "MAX_UPLOAD_MB": str(settings.max_upload_mb), "MAX_DATASET_ROWS": str(settings.max_dataset_rows or ""),
            "MAX_DATASET_COLUMNS": str(settings.max_dataset_columns or ""), "MCP_DATASET_ID": dataset_id,
            "HPO_APP_DATABASE_URL": settings.app_database_url, "HPO_OPTUNA_STORAGE_URL": settings.optuna_storage_url,
            "HPO_LOCAL_WORKERS": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
        },
    )


class MCPToolRuntime:
    """D can wrap invoke(name, arguments, request_id=..., tool_call_id=...).

    No implicit retries: timeout means UNKNOWN, even for a read-only operation.
    Connection ownership remains with connect_mcp, including exception cleanup.
    """

    def __init__(self, session, definitions, timeout_seconds):
        self.session = session
        self.definitions = {definition["name"]: definition for definition in definitions}
        self.timeout_seconds = timeout_seconds

    def qwen_tools(self):
        return [{"type": "function", "function": {
            "name": item["name"], "description": item["description"], "parameters": item["input_schema"],
        }} for item in self.definitions.values()]

    async def invoke(self, name, arguments, *, request_id, tool_call_id):
        definition = self.definitions.get(name)
        if definition is None:
            return ToolReply.failure("TOOL_NOT_FOUND", "Qwen 请求的工具不在 MCP 发现结果中。",
                                     details={"tool_name": name})
        issues = list(Draft202012Validator(definition["input_schema"]).iter_errors(arguments))
        if issues:
            return ToolReply.failure("INVALID_TOOL_ARGUMENTS", "工具参数未通过已发现的 JSON Schema。",
                                     details={"paths": [list(issue.path) for issue in issues[:10]]})
        try:
            result = await self.session.call_tool(
                name, arguments, read_timeout_seconds=self.timeout_seconds,
                meta=types.RequestParamsMeta(**{
                    "request_id": request_id, "tool_call_id": tool_call_id,
                }),
            )
        except MCPError as error:
            timeout = error.error.code == types.REQUEST_TIMEOUT
            return ToolReply.failure(
                "MCP_TIMEOUT" if timeout else "MCP_PROTOCOL_ERROR",
                "MCP 请求超时。" if timeout else "MCP 请求未成功。",
                details={"mcp_code": error.error.code}, retryable=timeout,
                execution_status="UNKNOWN",
            )
        except (OSError, ConnectionError):
            return ToolReply.failure("MCP_CONNECTION_ERROR", "MCP 连接中断。",
                                     retryable=True, execution_status="UNKNOWN")
        except (ValidationError, RuntimeError):
            # SDK v2 validates protocol/output schemas before returning a result.
            return ToolReply.failure("MCP_INVALID_RESULT", "MCP 工具返回的协议或结构化结果无效。",
                                     execution_status="UNKNOWN")
        try:
            reply = ToolReply.model_validate(result.structured_content)
            if result.is_error == reply.ok or (reply.ok and (reply.data is None or reply.error is not None)) or (
                not reply.ok and (reply.error is None or reply.data is not None)
            ):
                raise ValueError("inconsistent envelope")
            return reply
        except (ValidationError, ValueError, AttributeError):
            return ToolReply.failure("MCP_INVALID_RESULT", "MCP 工具返回的结构化结果无效。",
                                     execution_status="UNKNOWN")


@asynccontextmanager
async def connect_mcp(settings, dataset_id, timeout_seconds=15):
    async with stdio_client(server_parameters(settings, dataset_id)) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timeout_seconds) as session:
            await session.initialize()
            definitions, cursors = [], set()
            params = None
            while True:
                page = await session.list_tools(params=params)
                definitions.extend({"name": item.name, "description": item.description or "",
                                    "input_schema": item.input_schema} for item in page.tools)
                cursor = page.next_cursor
                if not cursor:
                    break
                if cursor in cursors or len(cursors) >= 10:
                    raise AgentCallError("MCP_DISCOVERY_ERROR", "MCP 工具发现分页无效或超限。")
                cursors.add(cursor)
                params = types.PaginatedRequestParams(cursor=cursor)
            if not definitions or len({item["name"] for item in definitions}) != len(definitions):
                raise AgentCallError("MCP_DISCOVERY_ERROR", "MCP 工具为空或存在重名。")
            yield MCPToolRuntime(session, definitions, timeout_seconds)


class AuditedMCPRuntime:
    """Execute MCP calls on their owning loop and record bounded attempts."""

    def __init__(self, client, settings, timeout):
        self.client = client
        store = ToolCallStore(settings)
        store.initialize()
        self.runtime = ToolRuntime(
            RetryPolicy(timeout_seconds=timeout, total_budget_seconds=timeout * 2), store=store,
        )

    def qwen_tools(self):
        return self.client.qwen_tools()

    async def invoke(self, name, arguments, *, request_id, tool_call_id):
        loop = asyncio.get_running_loop()

        def transport(payload, key, timeout):
            future = asyncio.run_coroutine_threadsafe(
                self.client.invoke(name, payload, request_id=request_id, tool_call_id=tool_call_id), loop,
            )
            try:
                reply = future.result(timeout)
            except TimeoutError:
                future.cancel()
                raise
            if not reply.ok:
                error = reply.error
                effect = {
                    "NOT_EXECUTED": Effect.NOT_EXECUTED,
                    "UNKNOWN": Effect.UNCERTAIN,
                    "FAILED": Effect.DEFINITE,
                }[error.execution_status]
                raise RuntimeErrorReply(error.code, error.message, retryable=error.retryable,
                                        effect=effect, details=error.details)
            return reply.data

        call = await asyncio.to_thread(
            self.runtime.invoke, name, transport, arguments,
            ToolContext(request_id=request_id, tool_call_id=tool_call_id, transport="mcp_stdio"),
        )
        if call.ok:
            return ToolReply.success(call.result)
        error = call.record.error
        return ToolReply.failure(
            error["code"], error["message"], details=error["details"], retryable=error["retryable"],
            execution_status={
                "NOT_EXECUTED": "NOT_EXECUTED", "UNCERTAIN": "UNKNOWN", "DEFINITE": "FAILED",
            }[error["effect"]],
        )

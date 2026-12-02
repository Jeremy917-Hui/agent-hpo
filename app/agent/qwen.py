"""OpenAI-compatible Qwen function calling, using httpx without a framework."""

import json
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent.contracts import ToolError


class AgentCallError(Exception):
    def __init__(self, code, message, **kwargs):
        super().__init__(message)
        self.error = ToolError(code=code, message=message, **kwargs)


class FunctionCall(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(min_length=1, max_length=100)
    arguments: str = Field(max_length=65536)


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(min_length=1, max_length=256)
    type: Literal["function"]
    function: FunctionCall


class AssistantTurn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["assistant"] = "assistant"
    content: str | None = Field(default=None, max_length=32000)
    tool_calls: list[ToolCall] = Field(default_factory=list, max_length=80)

    def as_message(self):
        result = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            result["tool_calls"] = [call.model_dump() for call in self.tool_calls]
        return result


class QwenClient:
    def __init__(self, settings, transport=None):
        settings.require_qwen()
        self.settings = settings
        self.http = httpx.AsyncClient(
            base_url=settings.base_url.rstrip("/") + "/",
            headers={"Authorization": "Bearer " + settings.api_key},
            timeout=settings.qwen_timeout_seconds, transport=transport,
            follow_redirects=False,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.http.aclose()

    async def complete(self, messages, tools):
        try:
            payload = {
                "model": self.settings.model, "messages": messages, "temperature": 0,
                "max_tokens": self.settings.max_tokens, "enable_thinking": False,
            }
            if tools:
                payload.update(tools=tools, tool_choice="auto")
            response = await self.http.post("chat/completions", json=payload)
        except httpx.TimeoutException as error:
            raise AgentCallError("QWEN_TIMEOUT", "Qwen 请求超时。", retryable=True,
                                 execution_status="UNKNOWN") from error
        except httpx.RequestError as error:
            raise AgentCallError("QWEN_CONNECTION_ERROR", "无法连接 Qwen 服务。", retryable=True,
                                 execution_status="UNKNOWN") from error
        if response.status_code != 200:
            # Provider bodies can contain credentials or echoed prompts; do not relay them.
            status = response.status_code
            code = "QWEN_AUTH_ERROR" if status in (401, 403) else "QWEN_HTTP_ERROR"
            raise AgentCallError(code, "Qwen 服务返回错误。", details={"http_status": status},
                                 retryable=status == 429 or status >= 500,
                                 execution_status="FAILED")
        try:
            payload = response.json()
            choice = payload["choices"][0]
            if choice.get("finish_reason") not in {"stop", "tool_calls"}:
                raise ValueError("incomplete response")
            turn = AssistantTurn.model_validate(choice["message"])
            if not turn.tool_calls and not turn.content:
                raise ValueError("empty response")
            if len({call.id for call in turn.tool_calls}) != len(turn.tool_calls):
                raise ValueError("duplicate tool call IDs")
            return turn
        except (KeyError, IndexError, TypeError, ValueError, ValidationError) as error:
            raise AgentCallError("QWEN_PROTOCOL_ERROR", "Qwen 响应缺失、截断或工具调用格式无效。",
                                 execution_status="FAILED") from error


def parse_arguments(text):
    def reject_constant(value):
        raise ValueError("non-finite number")

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    try:
        value = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)
        if not isinstance(value, dict):
            raise ValueError("arguments must be an object")
        return value
    except (ValueError, TypeError, RecursionError) as error:
        raise AgentCallError("INVALID_TOOL_ARGUMENTS", "工具参数需要合法的 JSON 对象。") from error

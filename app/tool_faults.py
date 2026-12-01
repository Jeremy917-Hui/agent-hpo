"""Development-only fault injection for the Tool Runtime (issue #3).

A fault deliberately changes what a tool call looks like from the client side, so
this module must never be imported by `app.main`, `app.run_api` or any tool that
handles a real user request. Only `tests/` and `scripts/05_tool_faults.py` use it.

The important fault is `execute_then_timeout`: the server commits the write and
then the response is lost. That is the only ordering that can create a duplicate
Run if the client retries without an idempotency key, so it is the one the
experiment must reproduce.
"""

import time

from app.tool_runtime import ToolError, error_from_code

FAULT_KINDS = {
    "execute_then_timeout",     # 写入已提交，响应丢失：客户端超时，服务端状态已改变
    "server_error_after_execute",  # 写入已提交，服务端返回 5xx：结果不确定
    "drop_before_execute",      # 请求未送达：可安全重试
    "rate_limited",             # 限流：未执行，可退避重试
    "reject_invalid_arguments",  # schema 校验失败：未执行，禁止重试
    "reject_forbidden",         # 权限或审批拒绝：明确结果，禁止重试
}


class Fault:
    def __init__(self, kind: str, times: int = 1, delay_seconds: float = 0.6):
        if kind not in FAULT_KINDS:
            raise ValueError(f"unknown fault kind: {kind}")
        if times < 1:
            raise ValueError("times must be at least 1")
        self.kind, self.times, self.delay_seconds = kind, times, delay_seconds

    def __repr__(self):
        return f"Fault({self.kind}, times={self.times})"


class FaultTransport:
    """Transport wrapper that fires a scripted sequence of faults, then behaves."""

    def __init__(self, inner, faults, name="direct+faults"):
        self.inner = inner
        self.name = name
        self.fired: list[dict] = []
        self._queue = [fault for fault in faults for _ in range(fault.times)]

    def __call__(self, payload: dict, idempotency_key: str | None, timeout: float) -> dict:
        fault = self._queue.pop(0) if self._queue else None
        if fault is None:
            return self.inner(payload, idempotency_key, timeout)
        self.fired.append({"kind": fault.kind, "tool": payload.get("tool"), "idempotency_key": idempotency_key})
        if fault.kind == "execute_then_timeout":
            self.inner(payload, idempotency_key, timeout)  # 服务端写入生效
            time.sleep(fault.delay_seconds)                # 响应永远回不来
            raise error_from_code("TOOL_TIMEOUT", "注入故障：写入已提交，响应丢失。")
        if fault.kind == "server_error_after_execute":
            self.inner(payload, idempotency_key, timeout)
            raise error_from_code("TOOL_INTERNAL", "注入故障：写入已提交，服务端返回 500。")
        if fault.kind == "drop_before_execute":
            raise error_from_code("TOOL_UNAVAILABLE", "注入故障：请求未送达服务端。")
        if fault.kind == "rate_limited":
            raise error_from_code("TOOL_RATE_LIMITED", "注入故障：服务端限流。")
        if fault.kind == "reject_invalid_arguments":
            raise error_from_code("INVALID_ARGUMENTS", "注入故障：参数未通过 schema 校验。")
        if fault.kind == "reject_forbidden":
            raise error_from_code("PERMISSION_DENIED", "注入故障：调用方无权执行该方案。")
        raise ToolError("TOOL_INTERNAL", f"未实现的故障类型 {fault.kind}", retryable=False)

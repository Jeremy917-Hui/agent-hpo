"""Tool Runtime: bounded timeout, retry policy, structured errors and call evidence.

Owned by member D (issue #3). This module never imports FastAPI, Optuna, sklearn
or Qwen: it wraps one callable, so the same code serves the in-process direct
call, the HTTP/MCP transport and the Worker-facing tools.

Three ideas drive the design:

1. Every invocation produces a record whose ids (`tool_call_id`, `request_id`,
   `run_id`, `worker_id`, `trial_number`) join Run, Worker and Trial evidence.
2. Errors are structured: `code`, `retryable` and `effect`. `effect` answers the
   only question that matters after a timeout: did the remote side already
   execute the call? Retrying a request whose execution is unknown is how
   duplicate Runs are born, so it is never done blindly.
3. A write tool always carries an idempotency key, and every retry reuses the
   same key. The server decides whether the second delivery is the first one.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable
from uuid import uuid4

from app.telemetry import utc_now


class Effect(str, Enum):
    """What the remote side is known to have done with a request.

    NOT_EXECUTED - the request never reached execution (connection refused,
                   429, schema rejection before any side effect). Safe to retry.
    UNCERTAIN    - the request may have been applied (client timeout, dropped
                   connection, 5xx after commit). Must be reconciled, never
                   retried blindly against a state-changing tool.
    DEFINITE     - the call returned a structured answer, success or rejection.
                   Retrying cannot change the outcome.
    """

    NOT_EXECUTED = "NOT_EXECUTED"
    UNCERTAIN = "UNCERTAIN"
    DEFINITE = "DEFINITE"


class CallStatus(str, Enum):
    OK = "OK"
    RECONCILED = "RECONCILED"  # timeout resolved to a definite result by querying state
    ERROR = "ERROR"
    UNKNOWN = "UNKNOWN"  # the caller must query Run state before deciding anything


@dataclass(frozen=True)
class ErrorSpec:
    retryable: bool
    effect: Effect
    description: str


# Single source of truth for error semantics: tests and docs read this table.
ERROR_CATALOG: dict[str, ErrorSpec] = {
    "TOOL_NOT_FOUND": ErrorSpec(False, Effect.DEFINITE, "工具未在该服务上注册，工具发现失败。"),
    "INVALID_ARGUMENTS": ErrorSpec(False, Effect.NOT_EXECUTED, "参数未通过 schema 校验，服务端未执行。"),
    "UNAUTHENTICATED": ErrorSpec(False, Effect.DEFINITE, "缺少或无效的调用凭据。"),
    "PERMISSION_DENIED": ErrorSpec(False, Effect.DEFINITE, "调用方无权访问该资源或该工具。"),
    "NOT_APPROVED": ErrorSpec(False, Effect.DEFINITE, "实验方案未审批，或审批版本已过期。"),
    "IDEMPOTENCY_CONFLICT": ErrorSpec(False, Effect.DEFINITE, "同一幂等键已用于不同载荷。"),
    "RUN_NOT_FOUND": ErrorSpec(False, Effect.DEFINITE, "目标 Run 不存在。"),
    "TOOL_TIMEOUT": ErrorSpec(True, Effect.UNCERTAIN, "客户端等待响应超时；服务端可能已经执行。"),
    "TOOL_UNAVAILABLE": ErrorSpec(True, Effect.NOT_EXECUTED, "连接被拒绝或服务未就绪，请求未送达。"),
    "TOOL_RATE_LIMITED": ErrorSpec(True, Effect.NOT_EXECUTED, "服务端限流，请求未执行。"),
    "TOOL_INTERNAL": ErrorSpec(True, Effect.UNCERTAIN, "服务端内部错误或连接中断，执行结果不确定。"),
    "RETRY_EXHAUSTED": ErrorSpec(False, Effect.UNCERTAIN, "重试次数或总时间预算已用尽。"),
    "TOOL_CONTRACT_VIOLATION": ErrorSpec(False, Effect.DEFINITE, "工具返回值不符合约定的结构化结构。"),
}


def error_from_code(code: str, message: str | None = None, details: dict | None = None) -> "ToolError":
    spec = ERROR_CATALOG[code]
    return ToolError(code, message or spec.description, retryable=spec.retryable, effect=spec.effect, details=details)


class ToolError(Exception):
    """A failure that carries machine-readable retry semantics."""

    def __init__(self, code: str, message: str, *, retryable: bool = False,
                 effect: Effect = Effect.DEFINITE, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.effect = Effect(effect)
        self.details = details or {}

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "retryable": self.retryable,
                "effect": self.effect.value, "details": self.details}

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclass(frozen=True)
class RetryPolicy:
    """Bounds are absolute, not "until it works": count, per-attempt and total."""

    max_attempts: int = 3
    timeout_seconds: float = 5.0
    total_budget_seconds: float = 20.0
    backoff_base_seconds: float = 0.2
    backoff_max_seconds: float = 2.0
    jitter_fraction: float = 0.1

    def __post_init__(self):
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.total_budget_seconds < self.timeout_seconds:
            raise ValueError("total_budget_seconds must cover at least one attempt")
        if self.backoff_base_seconds < 0 or self.backoff_max_seconds < 0:
            raise ValueError("backoff must not be negative")

    def delay_for(self, attempt: int) -> float:
        """Exponential backoff after failure number `attempt` (1-based)."""
        base = min(self.backoff_base_seconds * (2 ** (attempt - 1)), self.backoff_max_seconds)
        return round(base * (1 + random.uniform(0, self.jitter_fraction)), 4)


@dataclass(frozen=True)
class ToolContext:
    """Correlation ids copied into every record so evidence can be joined."""

    request_id: str | None = None
    actor: str | None = None
    run_id: str | None = None
    worker_id: str | None = None
    trial_number: int | None = None
    approval_id: str | None = None
    transport: str = "direct"
    tool_call_id: str | None = None


@dataclass
class CallAttempt:
    attempt: int
    started_at: str
    duration_ms: float
    status: str
    code: str | None = None
    effect: str | None = None


@dataclass
class CallRecord:
    tool_call_id: str
    tool_name: str
    transport: str
    status: CallStatus
    started_at: str
    finished_at: str
    duration_ms: float
    attempts: list[CallAttempt] = field(default_factory=list)
    request_id: str | None = None
    run_id: str | None = None
    worker_id: str | None = None
    trial_number: int | None = None
    actor: str | None = None
    approval_id: str | None = None
    idempotency_key: str | None = None
    write: bool = False
    payload_sha256: str = ""
    error: dict | None = None
    server_ms: float | None = None
    client_overhead_ms: float | None = None
    result_sha256: str | None = None
    store_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status in (CallStatus.OK, CallStatus.RECONCILED)

    def to_dict(self) -> dict:
        record = asdict(self)
        record["status"] = self.status.value
        return record


@dataclass
class ToolInvocation:
    record: CallRecord
    result: dict | None = None

    @property
    def ok(self) -> bool:
        return self.record.ok

    def raise_for_status(self) -> dict:
        if self.ok and self.result is not None:
            return self.result
        error = self.record.error or {}
        raise ToolError(error.get("code", "TOOL_INTERNAL"), error.get("message", "工具调用失败。"),
                        retryable=error.get("retryable", False),
                        effect=Effect(error.get("effect", Effect.DEFINITE.value)),
                        details={"tool_call_id": self.record.tool_call_id, **error.get("details", {})})


# transport(payload, idempotency_key, timeout_seconds) -> structured dict
Transport = Callable[[dict, "str | None", float], dict]
# reconcile(idempotency_key) -> the record the server actually holds, or None
Reconciler = Callable[[str], "dict | None"]


def payload_fingerprint(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


class ToolRuntime:
    """Executes one tool call under a retry policy and records the evidence.

    `call` is the only transport-specific piece; the runtime owns timeout,
    attempt accounting, error classification and correlation ids.
    """

    def __init__(self, policy: RetryPolicy | None = None, store=None,
                 # perf_counter, not monotonic: on Windows monotonic() ticks at ~15.6ms,
                 # which would round every sub-millisecond tool call to zero.
                 clock: Callable[[], float] = time.perf_counter,
                 sleep: Callable[[float], None] = time.sleep):
        self.policy = policy or RetryPolicy()
        self.store = store
        self.clock = clock
        self.sleep = sleep
        self.records: list[CallRecord] = []

    # -- public API ---------------------------------------------------------
    def invoke(self, tool_name: str, call: Transport, payload: dict,
               context: ToolContext | None = None, *, write: bool = False,
               idempotency_key: str | None = None, reconcile: Reconciler | None = None,
               policy: RetryPolicy | None = None) -> ToolInvocation:
        """Call `tool_name` once, retrying only what is safe to retry.

        write=True attaches an idempotency key and reuses it across attempts.
        reconcile is how an UNCERTAIN write is resolved: it queries the server
        for the key and returns the existing record when the write did land.
        Without reconcile, an uncertain write stops as UNKNOWN instead of
        producing a duplicate Run.
        """
        policy = policy or self.policy
        context = context or ToolContext()
        if write and not idempotency_key:
            # 默认键必须能被调用方复算：同一 request_id + 同一载荷得到同一个键。
            # 否则上层（网页重试按钮、ReAct 重放）重发时拿到新键，就会多建一个 Run。
            if context.request_id:
                idempotency_key = "tool_" + payload_fingerprint(
                    {"request_id": context.request_id, "payload": payload})[:32]
            else:
                idempotency_key = "tool_" + uuid4().hex
        if idempotency_key is not None and not str(idempotency_key).strip():
            raise ValueError("idempotency_key must not be blank")

        started_clock = self.clock()
        started_at = utc_now()
        deadline = started_clock + policy.total_budget_seconds
        attempts: list[CallAttempt] = []
        status = CallStatus.ERROR
        error: ToolError | None = None
        result: dict | None = None
        server_ms: float | None = None
        notes: dict = {}

        for attempt in range(1, policy.max_attempts + 1):
            # 总预算要在“开始下一次投递”之前检查，并把单次等待压到剩余预算之内；
            # 否则 max_attempts × timeout 可以超出 total_budget_seconds。
            remaining = deadline - self.clock()
            if remaining <= 0:
                last = error or error_from_code("TOOL_INTERNAL")
                status = CallStatus.UNKNOWN if last.effect is Effect.UNCERTAIN else CallStatus.ERROR
                error = error_from_code("RETRY_EXHAUSTED", details={"last_code": last.code,
                                                                    "attempts": attempt - 1,
                                                                    "reason": "total_budget_seconds"})
                break
            attempt_started = utc_now()
            began = self.clock()
            try:
                result, server_ms = self._attempt(call, payload, idempotency_key,
                                                  min(policy.timeout_seconds, remaining), write)
            except ToolError as failure:
                error = failure
                attempts.append(CallAttempt(attempt, attempt_started, self._ms(self.clock() - began),
                                            "ERROR", failure.code, failure.effect.value))
                resolved = self._resolve_uncertain(
                    failure, reconcile, idempotency_key, write, notes, deadline - self.clock(),
                )
                if resolved is not None:
                    status, result = CallStatus.RECONCILED, resolved
                    error = None
                    break
                if failure.effect is Effect.UNCERTAIN and write:
                    # 写请求结果不确定又没有核对手段：停在这里，交给调用方查 Run 状态。
                    status = CallStatus.UNKNOWN
                    break
                if not failure.retryable:
                    status = CallStatus.UNKNOWN if failure.effect is Effect.UNCERTAIN else CallStatus.ERROR
                    break
                if attempt >= policy.max_attempts:
                    status = CallStatus.UNKNOWN if failure.effect is Effect.UNCERTAIN else CallStatus.ERROR
                    error = error_from_code("RETRY_EXHAUSTED",
                                            details={"last_code": failure.code, "attempts": attempt})
                    break
                delay = policy.delay_for(attempt)
                if self.clock() + delay >= deadline:
                    status = CallStatus.UNKNOWN if failure.effect is Effect.UNCERTAIN else CallStatus.ERROR
                    error = error_from_code("RETRY_EXHAUSTED",
                                            details={"last_code": failure.code, "attempts": attempt,
                                                     "reason": "total_budget_seconds"})
                    break
                self.sleep(delay)
                continue
            attempts.append(CallAttempt(attempt, attempt_started, self._ms(self.clock() - began), "OK"))
            status, error = CallStatus.OK, None
            break

        if error is not None and notes:
            error.details.update(notes)
        finished_at = utc_now()
        duration_ms = self._ms(self.clock() - started_clock)
        record = CallRecord(
            tool_call_id=context.tool_call_id or "call_" + uuid4().hex, tool_name=tool_name, transport=context.transport,
            status=status, started_at=started_at, finished_at=finished_at, duration_ms=duration_ms,
            attempts=attempts, request_id=context.request_id, run_id=context.run_id,
            worker_id=context.worker_id, trial_number=context.trial_number, actor=context.actor,
            approval_id=context.approval_id, idempotency_key=idempotency_key, write=write,
            payload_sha256=payload_fingerprint(payload), error=error.to_dict() if error else None,
            server_ms=server_ms,
            client_overhead_ms=round(duration_ms - server_ms, 3) if server_ms is not None and len(attempts) == 1 else None,
            result_sha256=_digest(result) if result is not None else None,
        )
        self._emit(record)
        return ToolInvocation(record=record, result=result if record.ok else None)

    # -- internals ----------------------------------------------------------
    @staticmethod
    def _ms(seconds: float) -> float:
        return round(seconds * 1000, 3)

    def _resolve_uncertain(self, failure: ToolError, reconcile: Reconciler | None,
                           key: str | None, write: bool, notes: dict, remaining: float) -> dict | None:
        """An uncertain call is settled by asking the server, not by guessing."""
        if failure.effect is not Effect.UNCERTAIN:
            return None
        if not write or not key or reconcile is None:
            return None
        try:
            if remaining <= 0:
                raise TimeoutError("核对预算已用尽。")
            reply = self._bounded_call(lambda: reconcile(key), remaining)
            if reply is not None and not isinstance(reply, dict):
                raise TypeError("核对结果不是结构化对象。")
            return reply
        except Exception as crashed:  # noqa: BLE001 - 核对失败不能盖掉原始失败
            # 核对本身要做一次查询（通常是数据库），它同样会失败。此时要上报的事实是
            # “这次写请求结果不明”，而不是“核对函数崩了”，更不能整次调用抛出去——
            # 那样调用方什么都看不到，只会再提交一次。notes 会并入最终错误的 details，
            # 因为后续的重试记账可能把 error 换成 RETRY_EXHAUSTED。
            notes["reconcile_error"] = type(crashed).__name__
            return None

    def _emit(self, record: CallRecord) -> None:
        self.records.append(record)
        if self.store is None:
            return
        try:
            self.store.write(record)
        except Exception as crashed:  # noqa: BLE001 - 证据落盘失败不能伪装成调用失败
            # 写请求已经在服务端生效，此时把异常抛给调用方，它会认为“调用失败”而重发，
            # 正好制造本模块要防的重复 Run。记录留在内存里，并显式标出落盘失败。
            record.store_error = f"{type(crashed).__name__}: {crashed}"

    def _attempt(self, call: Transport, payload: dict, key: str | None, timeout: float,
                 write: bool) -> tuple[dict, float | None]:
        """Run one transport call with a hard client-side deadline.

        The callable runs on a daemon thread. When the deadline expires the
        thread is abandoned, not killed: the server may still commit the write,
        which is exactly the "Run written, response lost" case. That is why the
        failure is reported as UNCERTAIN rather than NOT_EXECUTED.
        """
        try:
            value = self._bounded_call(lambda: call(payload, key, timeout), timeout)
        except Exception as failure:
            raise self._normalise(failure, write) from failure
        if not isinstance(value, dict):
            raise error_from_code("TOOL_CONTRACT_VIOLATION",
                                  f"工具 {call!r} 返回 {type(value).__name__}，约定为结构化 dict。")
        return value, self._server_ms(value)

    @staticmethod
    def _bounded_call(call, timeout):
        box = {}

        def runner():
            try:
                box["value"] = call()
            except BaseException as failure:
                box["error"] = failure

        thread = threading.Thread(target=runner, name="tool-call", daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            raise TimeoutError(f"{timeout:.3f}s 内未收到响应。")
        if "error" in box:
            raise box["error"]
        return box["value"]

    @staticmethod
    def _server_ms(value: dict) -> float | None:
        meta = value.get("_meta")
        if isinstance(meta, dict):
            measured = meta.get("server_ms")
            if isinstance(measured, (int, float)):
                return float(measured)
        return None

    def _normalise(self, failure: BaseException, write: bool) -> ToolError:
        """Keep local semantics, translate remote structured errors, never lose a code."""
        if isinstance(failure, ToolError):
            return failure
        code = getattr(failure, "code", None)
        if isinstance(code, str) and code:
            spec = ERROR_CATALOG.get(code)
            details = dict(getattr(failure, "details", {}) or {})
            if spec is not None:
                return ToolError(code, str(failure), retryable=spec.retryable, effect=spec.effect, details=details)
            # Structured rejection from the server: it executed and said no.
            return ToolError(code, str(failure), retryable=False, effect=Effect.DEFINITE,
                             details={**details, "remote_code": code})
        if isinstance(failure, TimeoutError):
            return error_from_code("TOOL_TIMEOUT", str(failure) or "调用超时。")
        if isinstance(failure, ConnectionRefusedError):
            return error_from_code("TOOL_UNAVAILABLE")
        if isinstance(failure, ConnectionError):
            return error_from_code("TOOL_INTERNAL", "连接已中断，执行结果未知。")
        # An unexpected local exception is a defect, not a transient outage: do not
        # hammer the server. The transport is responsible for mapping network
        # failures to TOOL_UNAVAILABLE/TOOL_TIMEOUT.
        return ToolError("TOOL_INTERNAL", f"{type(failure).__name__}: {failure}", retryable=False,
                         effect=Effect.UNCERTAIN if write else Effect.NOT_EXECUTED,
                         details={"exception": type(failure).__name__})

    def summary(self, records: list[CallRecord] | None = None) -> dict:
        """Cheap aggregate for reports; percentile maths lives in the bench script."""
        batch = records if records is not None else self.records
        counts: dict[str, int] = {}
        for record in batch:
            counts[record.status.value] = counts.get(record.status.value, 0) + 1
        return {"calls": len(batch), "by_status": counts,
                "retried_calls": sum(len(record.attempts) > 1 for record in batch)}


class DirectTransport:
    """In-process tool call: same contract as the network transports, no network."""

    def __init__(self, handler: Callable[[dict, "str | None"], dict]):
        self.handler = handler

    def __call__(self, payload: dict, idempotency_key: str | None, timeout: float) -> dict:
        began = time.perf_counter()
        result = self.handler(payload, idempotency_key)
        if isinstance(result, dict):
            meta = dict(result.get("_meta") or {})
            meta.setdefault("server_ms", round((time.perf_counter() - began) * 1000, 3))
            result = {**result, "_meta": meta}
        return result

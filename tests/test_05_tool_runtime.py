"""Tool Runtime acceptance (issue #3): timeout, retry bounds, idempotency, evidence.

No network, no Qwen and no training: every transport here is a local callable, so
the suite stays inside the course rule that CI must not call paid APIs.
"""

import json
import time

import pytest

from app.tool_calls import ToolCallStore
from app.tool_faults import Fault, FaultTransport
from app.tool_runtime import (ERROR_CATALOG, CallStatus, DirectTransport, Effect, RetryPolicy, ToolContext,
                             ToolError, ToolRuntime, error_from_code)
from test_00_foundation import isolated_settings


def fast_policy(**overrides):
    values = dict(max_attempts=3, timeout_seconds=0.2, total_budget_seconds=2.0,
                  backoff_base_seconds=0.01, backoff_max_seconds=0.02, jitter_fraction=0.0)
    values.update(overrides)
    return RetryPolicy(**values)


class FakeClock:
    """Deterministic monotonic clock so backoff assertions do not sleep."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def build(policy=None, store=None, clock=None):
    clock = clock or FakeClock()
    return ToolRuntime(policy=policy or fast_policy(), store=store, clock=clock, sleep=clock.sleep), clock


def transport(handler):
    """Adapt a 2-argument handler to the transport contract (payload, key, timeout)."""
    return lambda payload, key, timeout: handler(payload, key)


def counting_handler(seen):
    def handler(payload, idempotency_key):
        seen.append(idempotency_key)
        return {"run_id": "run_" + "a" * 32, "_meta": {"server_ms": 1.5}}
    return handler


def test_success_record_carries_correlation_ids_and_timing():
    runtime, _ = build()
    context = ToolContext(request_id="req_1", actor="user:local", run_id="run_" + "b" * 32,
                          worker_id="worker_1", trial_number=3, approval_id="plan_v1", transport="direct")
    invocation = runtime.invoke("run.status", DirectTransport(counting_handler([])), {"tool": "run.status"}, context)
    record = invocation.record
    assert record.ok and record.status is CallStatus.OK
    assert record.tool_call_id.startswith("call_") and len(record.tool_call_id) == 37
    assert (record.request_id, record.run_id, record.worker_id, record.trial_number) == \
        ("req_1", "run_" + "b" * 32, "worker_1", 3)
    assert record.approval_id == "plan_v1" and record.transport == "direct"
    assert record.attempts and record.attempts[0].status == "OK"
    assert record.duration_ms >= 0 and record.server_ms == 1.5
    assert record.client_overhead_ms == round(record.duration_ms - 1.5, 3)
    assert record.payload_sha256 and record.result_sha256 and record.error is None


def test_timeout_on_write_is_unknown_and_not_retried():
    runtime, _ = build(fast_policy(timeout_seconds=0.05))
    calls = []

    def slow(payload, idempotency_key):
        calls.append(idempotency_key)
        time.sleep(0.4)
        return {"run_id": "run_" + "c" * 32}

    record = runtime.invoke("run.submit", transport(slow), {"tool": "run.submit"}, write=True).record
    assert record.status is CallStatus.UNKNOWN and not record.ok
    assert record.error["code"] == "TOOL_TIMEOUT" and record.error["effect"] == Effect.UNCERTAIN.value
    assert len(record.attempts) == 1, "执行结果不确定的写请求不得盲目重试"
    assert len(calls) == 1 and record.idempotency_key.startswith("tool_")


def test_timeout_is_settled_by_reconciling_the_idempotency_key():
    runtime, _ = build(fast_policy(timeout_seconds=0.05))
    seen = []

    def slow(payload, idempotency_key):
        seen.append(idempotency_key)
        time.sleep(0.4)
        return {"run_id": "run_" + "d" * 32}

    invocation = runtime.invoke("run.submit", transport(slow), {"tool": "run.submit"}, write=True,
                                idempotency_key="key_fixed",
                                reconcile=lambda key: {"run_id": "run_" + "d" * 32, "status": "QUEUED"}
                                if key == "key_fixed" and seen else None)
    record = invocation.record
    assert record.status is CallStatus.RECONCILED and record.ok
    assert invocation.result["run_id"] == "run_" + "d" * 32
    assert record.error is None and len(record.attempts) == 1


def test_transient_errors_retry_with_backoff_then_succeed():
    runtime, clock = build()
    calls = []

    def flaky(payload, idempotency_key):
        calls.append(clock.now)
        if len(calls) < 3:
            raise error_from_code("TOOL_UNAVAILABLE")
        return {"status": "ok"}

    record = runtime.invoke("dataset.detail", transport(flaky), {}, ToolContext(transport="http")).record
    assert record.status is CallStatus.OK and len(record.attempts) == 3
    assert [attempt.code for attempt in record.attempts[:2]] == ["TOOL_UNAVAILABLE"] * 2
    assert clock.now > 0 and calls[2] > calls[0], "重试之间必须退避等待"


def test_retry_budget_is_bounded_by_attempt_count():
    runtime, _ = build(fast_policy(max_attempts=2))

    def always_down(payload, idempotency_key):
        raise error_from_code("TOOL_UNAVAILABLE")

    record = runtime.invoke("run.submit", transport(always_down), {}, write=True).record
    assert record.status is CallStatus.ERROR
    assert record.error["code"] == "RETRY_EXHAUSTED"
    assert record.error["details"]["last_code"] == "TOOL_UNAVAILABLE"
    assert len(record.attempts) == 2


def test_retry_budget_is_bounded_by_total_time():
    clock = FakeClock()
    runtime, _ = build(fast_policy(total_budget_seconds=1.0, backoff_base_seconds=0.5,
                                   backoff_max_seconds=1.0), clock=clock)

    def always_down(payload, idempotency_key):
        raise error_from_code("TOOL_UNAVAILABLE")

    record = runtime.invoke("run.submit", transport(always_down), {}, write=True).record
    assert record.error["details"]["reason"] == "total_budget_seconds"
    assert len(record.attempts) == 2 and clock.now >= 0.5


@pytest.mark.parametrize("code", ["INVALID_ARGUMENTS", "PERMISSION_DENIED", "NOT_APPROVED", "IDEMPOTENCY_CONFLICT"])
def test_definite_rejections_are_never_retried(code):
    runtime, _ = build()
    calls = []

    def rejected(payload, idempotency_key):
        calls.append(code)
        raise error_from_code(code)

    record = runtime.invoke("run.submit", transport(rejected), {}, write=True, idempotency_key="key_x").record
    assert record.status is CallStatus.ERROR and record.error["code"] == code
    assert len(calls) == 1 and len(record.attempts) == 1


def test_write_retries_reuse_one_idempotency_key():
    runtime, _ = build()
    keys = []

    def flaky(payload, idempotency_key):
        keys.append(idempotency_key)
        if len(keys) < 2:
            raise error_from_code("TOOL_RATE_LIMITED")
        return {"run_id": "run_" + "e" * 32}

    record = runtime.invoke("run.submit", transport(flaky), {}, write=True, idempotency_key="key_reuse").record
    assert record.ok and keys == ["key_reuse", "key_reuse"]
    assert record.idempotency_key == "key_reuse"


def test_unknown_exception_is_classified_not_leaked():
    runtime, _ = build()

    def broken(payload, idempotency_key):
        raise ValueError("unexpected")

    record = runtime.invoke("run.status", transport(broken), {}).record
    assert record.error["code"] == "TOOL_INTERNAL"
    assert record.error["details"]["exception"] == "ValueError"


def test_structured_remote_error_keeps_its_code():
    runtime, _ = build()

    class RemoteError(Exception):
        code, status_code, details = "LOCAL_QUEUE_FULL", 409, {"limit": 20}

    def remote(payload, idempotency_key):
        raise RemoteError("本地未完成 Run 已达到 20 个。")

    record = runtime.invoke("run.submit", transport(remote), {}, write=True).record
    assert record.error["code"] == "LOCAL_QUEUE_FULL"
    assert record.error["retryable"] is False and record.error["effect"] == Effect.DEFINITE.value
    assert len(record.attempts) == 1


def test_non_structured_result_violates_the_contract():
    runtime, _ = build()
    record = runtime.invoke("run.status", transport(lambda payload, key: "plain text"), {}).record
    assert record.error["code"] == "TOOL_CONTRACT_VIOLATION"
    assert len(record.attempts) == 1


def test_error_catalog_keeps_retry_semantics_documented():
    assert ERROR_CATALOG["INVALID_ARGUMENTS"].effect is Effect.NOT_EXECUTED
    assert ERROR_CATALOG["TOOL_UNAVAILABLE"].retryable is True
    assert ERROR_CATALOG["TOOL_TIMEOUT"].effect is Effect.UNCERTAIN
    assert ERROR_CATALOG["PERMISSION_DENIED"].retryable is False
    assert ERROR_CATALOG["RETRY_EXHAUSTED"].effect is Effect.UNCERTAIN
    assert all(spec.description for spec in ERROR_CATALOG.values())


def test_fault_injection_writes_once_then_loses_the_response():
    runtime, _ = build(fast_policy(timeout_seconds=0.05, max_attempts=3))
    seen = []
    handler = counting_handler(seen)
    faults = FaultTransport(DirectTransport(handler), [Fault("execute_then_timeout", delay_seconds=0.4)])

    record = runtime.invoke("run.submit", faults, {"tool": "run.submit"}, write=True,
                            idempotency_key="key_fault").record
    assert record.status is CallStatus.UNKNOWN
    assert seen == ["key_fault"], "客户端不得在结果未知时重复提交"
    assert faults.fired == [{"kind": "execute_then_timeout", "tool": "run.submit", "idempotency_key": "key_fault"}]


def test_fault_injection_dropped_request_is_safely_retried():
    runtime, _ = build()
    seen = []
    faults = FaultTransport(DirectTransport(counting_handler(seen)), [Fault("drop_before_execute")])

    record = runtime.invoke("run.submit", faults, {"tool": "run.submit"}, write=True,
                            idempotency_key="key_drop").record
    assert record.ok and record.status is CallStatus.OK
    # 第一次投递未到达服务端，第二次才执行；两次都带着同一个幂等键。
    assert seen == ["key_drop"] and len(record.attempts) == 2
    assert [attempt.code for attempt in record.attempts] == ["TOOL_UNAVAILABLE", None]


def test_records_persist_and_query_by_run_id():
    settings = isolated_settings()
    settings.prepare()
    store = ToolCallStore(settings)
    store.initialize()
    runtime, _ = build(store=store)
    run_id = "run_" + "f" * 32
    runtime.invoke("run.status", DirectTransport(counting_handler([])), {"tool": "run.status"},
                   ToolContext(run_id=run_id, request_id="req_persist"))

    stored = store.list_calls(run_id=run_id)
    assert len(stored) == 1 and stored[0]["request_id"] == "req_persist"
    assert store.count(tool_name="run.status") == 1
    lines = (settings.log_dir / "tool_calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["run_id"] == run_id


def test_summary_counts_statuses_and_retries():
    runtime, _ = build()
    runtime.invoke("run.status", DirectTransport(counting_handler([])), {})

    def missing(payload, idempotency_key):
        raise error_from_code("TOOL_NOT_FOUND")

    runtime.invoke("run.status", transport(missing), {})
    summary = runtime.summary()
    assert summary["calls"] == 2 and summary["by_status"] == {"OK": 1, "ERROR": 1}


def test_default_idempotency_key_is_recomputable_from_the_request():
    """上层重试（网页重试按钮 / ReAct 重放）必须算出同一个键，否则会多建一个 Run。"""
    runtime, _ = build()
    used = []

    def handler(payload, idempotency_key):
        used.append(idempotency_key)
        return {"run_id": "run_" + "a" * 32}

    context = ToolContext(request_id="req_stable")
    runtime.invoke("run.submit", transport(handler), {"plan": 1}, context, write=True)
    runtime.invoke("run.submit", transport(handler), {"plan": 1}, context, write=True)
    runtime.invoke("run.submit", transport(handler), {"plan": 2}, context, write=True)
    assert used[0] == used[1], "同一 request_id 与同一载荷必须得到同一个幂等键"
    assert used[0] != used[2], "载荷变化必须得到不同的键"
    assert all(key.startswith("tool_") for key in used)


def test_attempt_wait_is_capped_by_the_remaining_budget():
    """max_attempts × timeout 不能突破 total_budget：每次等待都要压到剩余预算之内。"""
    # 这个用例必须用真实时钟：预算按实际流逝的时间算，FakeClock 不会自己走。
    runtime = ToolRuntime(policy=fast_policy(timeout_seconds=0.4, total_budget_seconds=0.6, max_attempts=5,
                                             backoff_base_seconds=0.05, backoff_max_seconds=0.05))
    observed = []

    def slow(payload, idempotency_key, timeout):
        observed.append(timeout)
        time.sleep(1.0)
        return {"ok": True}

    started = time.perf_counter()
    record = runtime.invoke("dataset.detail", slow, {}).record
    elapsed = time.perf_counter() - started
    assert round(observed[0], 2) == 0.4, "第一次用满单次超时"
    assert observed[1] < 0.4, "第二次等待必须被剩余预算截断，而不是照搬 timeout_seconds"
    assert sum(observed) <= 0.62, "所有等待之和不得突破总预算"
    assert record.error["code"] == "RETRY_EXHAUSTED" and elapsed < 0.9


def test_failing_reconcile_still_reports_the_original_uncertainty():
    """核对要做一次查询，它自己也会失败；此时不能把整次调用抛掉，否则调用方会重发。"""
    runtime, _ = build(fast_policy(timeout_seconds=0.05, max_attempts=1))

    def slow(payload, idempotency_key, timeout):
        time.sleep(0.3)
        return {"run_id": "run_" + "g" * 32}

    def broken_reconcile(key):
        raise ConnectionError("sqlite 不可达")

    record = runtime.invoke("run.submit", slow, {}, write=True, idempotency_key="key_r",
                            reconcile=broken_reconcile).record
    assert record.status is CallStatus.UNKNOWN
    assert record.error["effect"] == Effect.UNCERTAIN.value
    assert record.error["code"] == "TOOL_TIMEOUT"
    assert record.error["details"]["reconcile_error"] == "ConnectionError"
    assert len(runtime.records) == 1, "核对失败也必须留下一条记录"


def test_store_failure_does_not_turn_a_finished_call_into_an_error():
    class BrokenStore:
        def write(self, record):
            raise OSError("disk full")

    runtime, _ = build(store=BrokenStore())
    invocation = runtime.invoke("run.status", DirectTransport(counting_handler([])), {"tool": "run.status"})
    assert invocation.ok and invocation.result["run_id"] == "run_" + "a" * 32
    assert invocation.record.store_error.startswith("OSError")
    assert len(runtime.records) == 1


def test_invalid_policy_and_blank_key_are_rejected():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(total_budget_seconds=0.1, timeout_seconds=1.0)
    runtime, _ = build()
    with pytest.raises(ValueError):
        runtime.invoke("run.status", transport(lambda payload, key: {}), {}, write=True, idempotency_key="   ")
    failed = runtime.invoke("run.status", transport(
        lambda payload, key: (_ for _ in ()).throw(error_from_code("TOOL_NOT_FOUND"))), {})
    with pytest.raises(ToolError) as raised:
        failed.raise_for_status()
    assert raised.value.code == "TOOL_NOT_FOUND" and raised.value.details["tool_call_id"]



def test_write_reset_and_failed_reconciliation_do_not_resend():
    sends = []
    for action in ("reset", "timeout"):
        sends.clear()

        def connection(payload, key, timeout):
            sends.append(key)
            if action == "reset":
                raise ConnectionResetError("response lost")
            raise TimeoutError("response deadline")

        def lookup(key):
            raise OSError("lookup unavailable")

        runtime, _ = build(fast_policy(max_attempts=3))
        record = runtime.invoke("run.submit", connection, {}, write=True, reconcile=lookup).record
        assert record.status is CallStatus.UNKNOWN
        assert record.error["effect"] == Effect.UNCERTAIN.value
        assert record.error["details"]["reconcile_error"] == "OSError"
        assert len(sends) == 1


def test_reconciliation_uses_remaining_time_budget():
    runtime = ToolRuntime(RetryPolicy(max_attempts=2, timeout_seconds=0.03, total_budget_seconds=0.05))

    def connection(payload, key, timeout):
        raise TimeoutError("response deadline")

    def lookup(key):
        time.sleep(0.5)
        return {"run_id": "late"}

    result = runtime.invoke("run.submit", connection, {}, write=True, reconcile=lookup)
    assert result.record.status is CallStatus.UNKNOWN
    assert result.record.error["details"]["reconcile_error"] == "TimeoutError"
    assert result.record.duration_ms < 300

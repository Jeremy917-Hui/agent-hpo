"""Reproducible fault injection for "Run written, response lost" (issue #3).

The experiment reproduces the one ordering that can duplicate a Run:

    server commits the write  ->  client never receives the response

Then it checks the three questions the issue asks:

1. same key + same payload  -> does the retry return the *original* Run ID?
2. same key + changed plan  -> is it rejected as a conflict?
3. server side              -> how many Runs actually exist for that key?

Evidence goes to `logs/tool_runtime/fault_injection_<utc>.json` plus the
append-only `logs/tool_calls.jsonl`. No Qwen call, no training, no cloud rent.

Usage (Windows):
  .\\.venv\\Scripts\\python.exe scripts/05_tool_faults.py --demo iris
  .\\.venv\\Scripts\\python.exe scripts/05_tool_faults.py --dataset-id dataset_xxx --keep
"""

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.datasets import DatasetError
from app.models.base import ModelError
from app.runs import RunPlan, RunStore, build_plan
from app.tool_calls import ToolCallStore
from app.tool_faults import Fault, FaultTransport
from app.tool_runtime import (CallStatus, DirectTransport, RetryPolicy, ToolContext, ToolRuntime,
                              payload_fingerprint)


def demo_dataset(settings):
    """Reuse the Iris generator from the M2 CLI instead of duplicating it."""
    spec = importlib.util.spec_from_file_location("baseline_cli", Path(__file__).with_name("03_baseline.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.iris_demo(settings)


def count_runs(store, idempotency_key):
    with store.connect() as database:
        return database.execute("SELECT count(*) FROM hpo_runs WHERE idempotency_key=?",
                                (idempotency_key,)).fetchone()[0]


def run_id_for(store, idempotency_key):
    with store.connect() as database:
        row = database.execute("SELECT run_id FROM hpo_runs WHERE idempotency_key=?",
                               (idempotency_key,)).fetchone()
    return row["run_id"] if row else None


def build_payload(plan):
    return plan.model_dump(mode="json")


def main():
    parser = argparse.ArgumentParser(description="Tool Runtime fault injection: Run written, response lost")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-id")
    source.add_argument("--demo", choices=["iris"])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=0.2, help="客户端等待响应的上限（秒）")
    parser.add_argument("--fault-delay", type=float, default=0.6, help="注入的响应丢失时长（秒）")
    parser.add_argument("--policy-attempts", type=int, default=3)
    parser.add_argument("--keep", action="store_true", help="保留实验创建的 Run，不自动取消")
    arguments = parser.parse_args()

    try:
        settings = Settings.load()
        settings.prepare()
        store = RunStore(settings)
        store.initialize()
        call_store = ToolCallStore(settings)
        call_store.initialize()
        dataset_id = demo_dataset(settings) if arguments.demo else arguments.dataset_id

        plan = build_plan(settings, dataset_id, models=("LogisticRegression",),
                          total_trials=max(1, arguments.trials))
        payload = build_payload(plan)
        changed = build_payload(build_plan(settings, dataset_id, models=("LogisticRegression",),
                                           total_trials=max(1, arguments.trials) + 1))

        def submit(payload_request, idempotency_key):
            # 服务端执行体：真正写入 Run，与 HTTP 入口共用同一个 RunStore。
            run = store.submit(RunPlan(**payload_request), idempotency_key)
            return {"run_id": run["run_id"], "status": run["status"]}

        def reconcile(idempotency_key):
            found = run_id_for(store, idempotency_key)
            return {"run_id": found, "status": "QUEUED", "source": "sqlite:hpo_runs"} if found else None

        policy = RetryPolicy(max_attempts=arguments.policy_attempts, timeout_seconds=arguments.timeout,
                             total_budget_seconds=max(5.0, arguments.timeout * 6))
        runtime = ToolRuntime(policy=policy, store=call_store)
        context = ToolContext(request_id="req_fault_" + uuid4().hex, actor="dev:local",
                              transport="direct+faults")

        key_lost = "fault_" + uuid4().hex
        key_reconciled = "reconcile_" + uuid4().hex
        steps = []
        fired = []

        def record(name, question, invocation, expected):
            created = count_runs(store, invocation.record.idempotency_key)
            steps.append({
                "scenario": name, "question": question, "expected": expected,
                "status": invocation.record.status.value,
                "error_code": (invocation.record.error or {}).get("code"),
                "attempts": len(invocation.record.attempts),
                "run_id": (invocation.result or {}).get("run_id"),
                "server_created_runs": created,
                "tool_call_id": invocation.record.tool_call_id,
            })
            return steps[-1]

        # 1. 注入：写入已提交，响应丢失。不提供核对入口时必须停在 UNKNOWN。
        faults = FaultTransport(DirectTransport(submit), [Fault("execute_then_timeout",
                                                                delay_seconds=arguments.fault_delay)])
        first = runtime.invoke("run.submit", faults, payload, context, write=True, idempotency_key=key_lost)
        fired.extend(faults.fired)
        step = record("inject_lost_response", "写入成功但客户端超时时系统如何标记", first,
                      f"{CallStatus.UNKNOWN.value} 且只投递一次")
        assert step["status"] == CallStatus.UNKNOWN.value and step["attempts"] == 1, step
        assert step["server_created_runs"] == 1, step
        original_run_id = run_id_for(store, key_lost)

        # 2. 同键同载荷重试：服务端应把它当成同一次提交。
        retry = runtime.invoke("run.submit", DirectTransport(submit), payload, context,
                               write=True, idempotency_key=key_lost)
        step = record("retry_same_key_same_payload", "同键重试是否取回原 Run ID", retry,
                      f"{CallStatus.OK.value} 且 run_id 不变")
        assert step["run_id"] == original_run_id and step["server_created_runs"] == 1, step

        # 3. 同键改载荷：必须冲突，不能悄悄创建第二个 Run。
        conflict = runtime.invoke("run.submit", DirectTransport(submit), changed, context,
                                  write=True, idempotency_key=key_lost)
        step = record("retry_same_key_changed_payload", "同键改方案是否被拒绝", conflict,
                      "IDEMPOTENCY_CONFLICT 且不新增 Run")
        assert step["error_code"] == "IDEMPOTENCY_CONFLICT" and step["server_created_runs"] == 1, step

        # 4. 同样注入，但提供核对入口：UNKNOWN 可以收敛成确定的 Run ID。
        faults = FaultTransport(DirectTransport(submit), [Fault("execute_then_timeout",
                                                                delay_seconds=arguments.fault_delay)])
        settled = runtime.invoke("run.submit", faults, payload, context, write=True,
                                 idempotency_key=key_reconciled, reconcile=reconcile)
        fired.extend(faults.fired)
        step = record("inject_lost_response_with_reconcile", "超时后按幂等键核对能否确定结果", settled,
                      f"{CallStatus.RECONCILED.value} 且服务端只有 1 条 Run")
        assert step["status"] == CallStatus.RECONCILED.value and step["server_created_runs"] == 1, step

        evidence = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "environment": "local-windows / sqlite / single worker not started",
            "dataset_id": dataset_id,
            "plan": {"models": list(plan.models), "total_trials": plan.total_trials,
                     "metric": plan.metric, "payload_sha256": payload_fingerprint(payload)},
            "policy": {"max_attempts": policy.max_attempts, "timeout_seconds": policy.timeout_seconds,
                       "total_budget_seconds": policy.total_budget_seconds},
            "faults_fired": fired,
            "steps": steps,
            "totals": {"runs_created": count_runs(store, key_lost) + count_runs(store, key_reconciled)},
            "tool_calls": [item.to_dict() for item in runtime.records],
        }
        target = settings.log_dir / "tool_runtime"
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"fault_injection_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")

        if not arguments.keep:
            for run_id in (run_id_for(store, key_lost), run_id_for(store, key_reconciled)):
                if run_id:
                    store.cancel(run_id)

        print(json.dumps({"evidence": str(path), "steps": steps, "totals": evidence["totals"],
                          "kept_runs": arguments.keep}, ensure_ascii=False, indent=2))
        return 0
    except AssertionError as error:
        print(json.dumps({"error": "UNEXPECTED_BEHAVIOUR", "message": str(error)}, ensure_ascii=False),
              file=sys.stderr)
        return 3
    except (ModelError, DatasetError, ValueError, OSError) as error:
        print(json.dumps({"error": getattr(error, "code", "INVALID_INPUT"), "message": str(error)},
                         ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

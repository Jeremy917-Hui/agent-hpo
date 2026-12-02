"""Compare the same read-only tool across transports (issue #3).

One handler, two (or three) paths:

  direct  - in-process call to the same function the HTTP route uses
  http    - the local FastAPI service, so the real socket/JSON boundary is included
  custom  - any callable via `--call-module package.module:function`, which is how
            B's MCP server gets measured once issue #2 lands (same harness, same CSV)

Reported per transport: success rate, P50/P95/P99, mean/min/max, and the error
codes that occurred. The script labels where time is spent:

  * `duration_ms`  - client-observed total for one call
  * `server_ms`    - handler time reported by the transport (direct only)
  * derived transport overhead - http P50 minus direct P50 (labelled as derived)

Outputs JSON + CSV under `logs/tool_runtime/`. No paid API is called.

Usage (Windows):
  .\\.venv\\Scripts\\python.exe scripts/06_tool_latency.py --iterations 200
  .\\.venv\\Scripts\\python.exe scripts/06_tool_latency.py --base-url http://127.0.0.1:8000
"""

import argparse
import csv
import importlib
import json
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from app.config import SOURCE_ROOT, Settings
from app.models.base import TaskType
from app.models.registry import get_model_spec, list_models
from app.tool_calls import ToolCallStore
from app.tool_runtime import (DirectTransport, RetryPolicy, ToolContext, ToolError,
                              ToolRuntime, error_from_code)

TOOLS = {
    "models.list": {
        "path": "/api/models",
        # 与服务端 ?task_type=classification 保持同一份工作，否则两边比的不是同一件事。
        "direct": lambda payload, key: {
            "models": [spec.model_dump(mode="json") for spec in list_models(TaskType.CLASSIFICATION)]},
    },
    "models.spec": {
        "path": "/api/models/LogisticRegression",
        "direct": lambda payload, key: get_model_spec("LogisticRegression").model_dump(mode="json"),
    },
}


class HttpTransport:
    """Real HTTP call with the same error contract as DirectTransport."""

    def __init__(self, base_url, tool):
        self.base_url, self.tool = base_url.rstrip("/"), tool
        # 长连接 + 忽略代理：测的是请求/响应与序列化开销，不含每次建连和本机代理。
        self.client = httpx.Client(trust_env=False, timeout=30)

    def __call__(self, payload, idempotency_key, timeout):
        url = self.base_url + self.tool["path"]
        params = payload.get("params") or {}
        try:
            response = self.client.get(url, params=params, timeout=timeout)
        except httpx.TimeoutException as error:
            raise error_from_code("TOOL_TIMEOUT", f"HTTP 超时: {error}") from error
        except httpx.ConnectError as error:
            raise error_from_code("TOOL_UNAVAILABLE", f"连接失败: {error}") from error
        except httpx.HTTPError as error:
            raise error_from_code("TOOL_INTERNAL", f"HTTP 层错误: {error}") from error
        if response.status_code >= 400:
            body = {}
            try:
                body = response.json()
            except ValueError:
                pass
            detail = body.get("error") if isinstance(body, dict) else None
            code = detail.get("code") if isinstance(detail, dict) else None
            raise ToolError(code or f"HTTP_{response.status_code}", f"HTTP {response.status_code}: {body}",
                            retryable=False, effect="DEFINITE")
        return {"tool": self.tool["path"], "result": response.json()}

    def close(self):
        self.client.close()


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def start_server(port):
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=str(SOURCE_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1, trust_env=False).status_code == 200:
                return process, f"http://127.0.0.1:{port}"
        except httpx.HTTPError:
            time.sleep(0.2)
    process.terminate()
    raise OSError("本地服务在 30s 内未就绪")


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 3)


def summarise(name, records):
    durations = [record.duration_ms for record in records]
    server = [record.server_ms for record in records if record.server_ms is not None]
    failures: dict[str, int] = {}
    for record in records:
        if not record.ok:
            code = (record.error or {}).get("code", "UNKNOWN")
            failures[code] = failures.get(code, 0) + 1
    return {
        "transport": name,
        "calls": len(records),
        "success_rate": round(sum(record.ok for record in records) / len(records), 4) if records else None,
        "p50_ms": percentile(durations, 0.5),
        "p95_ms": percentile(durations, 0.95),
        "p99_ms": percentile(durations, 0.99),
        "mean_ms": round(statistics.fmean(durations), 3) if durations else None,
        "min_ms": min(durations) if durations else None,
        "max_ms": max(durations) if durations else None,
        "server_p50_ms": percentile(server, 0.5),
        "errors": failures,
    }


def custom_transport(specification):
    module_name, _, function = specification.partition(":")
    if not function:
        raise ValueError("--call-module 需要 package.module:function 形式")
    return getattr(importlib.import_module(module_name), function)


def main():
    parser = argparse.ArgumentParser(description="Direct vs HTTP vs custom (MCP) tool-call latency")
    parser.add_argument("--tool", choices=sorted(TOOLS), default="models.list")
    parser.add_argument("--transports", default="direct,http")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--base-url", help="复用已启动的服务；缺省时脚本自己拉起本地服务")
    parser.add_argument("--call-module", help="额外接入的调用入口，形式 package.module:function")
    parser.add_argument("--no-record", action="store_true",
                        help="不落调用记录；用于区分纯 handler 耗时与含 SQLite/JSONL 落盘的耗时")
    arguments = parser.parse_args()
    if arguments.iterations < 1:
        raise SystemExit("--iterations 至少为 1")

    settings = Settings.load()
    settings.prepare()
    call_store = ToolCallStore(settings)
    if not arguments.no_record:
        call_store.initialize()
    tool = TOOLS[arguments.tool]
    payload = {"tool": arguments.tool, "params": {"task_type": "classification"}} if arguments.tool == "models.list" \
        else {"tool": arguments.tool, "params": {}}

    process = None
    base_url = arguments.base_url
    transports: dict[str, object] = {}
    requested = [name.strip() for name in arguments.transports.split(",") if name.strip()]
    try:
        if "http" in requested and not base_url:
            process, base_url = start_server(free_port())
        if "direct" in requested:
            transports["direct"] = DirectTransport(tool["direct"])
        if "http" in requested:
            transports["http"] = HttpTransport(base_url, tool)
        if "custom" in requested:
            if not arguments.call_module:
                raise ValueError("--transports custom 需要同时给出 --call-module")
            transports["custom"] = custom_transport(arguments.call_module)

        runtime = ToolRuntime(policy=RetryPolicy(max_attempts=1, timeout_seconds=arguments.timeout,
                                                 total_budget_seconds=arguments.timeout),
                              store=None if arguments.no_record else call_store)
        rows, summaries = [], []
        for name, transport in transports.items():
            for _ in range(arguments.warmup):
                runtime.invoke(arguments.tool, transport, payload, ToolContext(transport=name))
            records = [runtime.invoke(arguments.tool, transport, payload,
                                      ToolContext(request_id=f"bench_{name}", transport=name)).record
                       for _ in range(arguments.iterations)]
            summaries.append(summarise(name, records))
            for index, record in enumerate(records):
                rows.append({"transport": name, "tool": arguments.tool, "iteration": index,
                             "status": record.status.value, "error_code": (record.error or {}).get("code"),
                             "duration_ms": record.duration_ms, "server_ms": record.server_ms,
                             "tool_call_id": record.tool_call_id})
            print(json.dumps(summaries[-1], ensure_ascii=False))

        derived = {}
        by_name = {item["transport"]: item for item in summaries}
        if "direct" in by_name and "http" in by_name and by_name["direct"]["p50_ms"] and by_name["http"]["p50_ms"]:
            derived["http_minus_direct_p50_ms"] = round(by_name["http"]["p50_ms"] - by_name["direct"]["p50_ms"], 3)
            derived["note"] = "派生值：同一 handler 的 HTTP P50 减进程内 P50，用于估计通信与序列化开销"

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = settings.log_dir / "tool_runtime"
        target.mkdir(parents=True, exist_ok=True)
        json_path, csv_path = target / f"latency_{stamp}.json", target / f"latency_{stamp}.csv"
        json_path.write_text(json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "environment": "local-windows", "tool": arguments.tool, "iterations": arguments.iterations,
            "storage_overhead_included": not arguments.no_record,
            "warmup": arguments.warmup, "base_url": base_url, "summaries": summaries,
            "derived": derived, "records": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        with csv_path.open("x", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({"json": str(json_path), "csv": str(csv_path), "derived": derived,
                          "recorded": not arguments.no_record,
                          "calls_recorded": 0 if arguments.no_record else call_store.count(tool_name=arguments.tool)},
                         ensure_ascii=False, indent=2))
        return 0
    except (ToolError, ValueError, OSError) as error:
        print(json.dumps({"error": getattr(error, "code", "INVALID_INPUT"), "message": str(error)},
                         ensure_ascii=False), file=sys.stderr)
        return 2
    finally:
        for transport in transports.values():
            if isinstance(transport, HttpTransport):
                transport.close()
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    raise SystemExit(main())

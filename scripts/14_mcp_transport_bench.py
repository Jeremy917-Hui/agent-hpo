"""Compare the same read-only planning tools over Python, stdio, and loopback HTTP."""

import argparse
import asyncio
import json
import socket
import statistics
import sys
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from threading import Thread

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx2
import uvicorn
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Mount

from app.agent.contracts import ToolReply
from app.agent.mcp_client import connect_mcp
from app.agent.tools import ToolService
from app.baseline import iris_demo, write_json
from app.config import Settings
from app.datasets import DatasetStore
from app.mcp_server import create_server


@contextmanager
def loopback_http(settings, dataset_id):
    manager = StreamableHTTPSessionManager(create_server(settings, dataset_id), json_response=True)

    @asynccontextmanager
    async def lifespan(_):
        async with manager.run():
            yield

    app = Starlette(routes=[Mount("/", app=manager.handle_request)], lifespan=lifespan)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise TimeoutError("Loopback HTTP server did not start.")
                time.sleep(.02)
            yield url
        finally:
            server.should_exit = True
            thread.join(10)


async def measure(settings, dataset_id, url, iterations):
    service = ToolService(settings, dataset_id)
    workload = {"list_models": {"task_type": "classification"}, "get_model_spec": {"model_name": "LogisticRegression"}}
    samples = []
    async with connect_mcp(settings, dataset_id) as stdio, httpx2.AsyncClient(trust_env=False) as client:
        async with streamable_http_client(url, http_client=client) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=15) as http:
                await http.initialize()
                assert {tool.name for tool in (await http.list_tools()).tools} == set(stdio.definitions)
                sessions = {"stdio": stdio.session, "http": http}
                paths = ("python", "stdio", "http")
                for name, args in workload.items():
                    expected = service.invoke(name, args)
                    for index in range(-10, iterations):
                        n = index % len(paths)
                        for path in paths[n:] + paths[:n]:
                            start = time.perf_counter_ns()
                            if path == "python":
                                reply = service.invoke(name, args)
                            else:
                                response = await sessions[path].call_tool(name, args)
                                reply = ToolReply.model_validate(response.structured_content)
                            elapsed = (time.perf_counter_ns() - start) / 1e6
                            assert reply.ok and reply == expected, (path, name)
                            if index >= 0:
                                samples.append({"tool": name, "path": path, "iteration": index, "ms": round(elapsed, 5)})
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calls", type=int, default=200)
    args = parser.parse_args()
    if args.calls < 2:
        parser.error("--calls must be at least 2")
    root = args.output.resolve()
    settings = Settings(project_root=root, data_dir=root / "data", log_dir=root / "logs")
    settings.prepare()
    DatasetStore(settings).initialize()
    dataset_id = iris_demo(settings)
    with loopback_http(settings, dataset_id) as url:
        samples = asyncio.run(measure(settings, dataset_id, url, args.calls))
    summary = {}
    for name in sorted({item["tool"] for item in samples}):
        summary[name] = {}
        for path in ("python", "stdio", "http"):
            times = [item["ms"] for item in samples if item["tool"] == name and item["path"] == path]
            summary[name][path] = {"p50_ms": statistics.median(times), "p95_ms": statistics.quantiles(times, n=20, method="inclusive")[-1]}
    write_json(root / "measurements.json", {"samples": samples, "summary": summary, "http": "loopback, stateful JSON responses"})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Dashboard access to resource queries exposed by MatPool Desktop MCP."""

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager

import httpx2
from fastapi import APIRouter, Query, Request
from jsonschema import Draft202012Validator
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, PaginatedRequestParams
from pydantic import BaseModel, ConfigDict, Field

from app.experiment_api import Operator
from app.models.base import ModelError
from app.telemetry import utc_now

router = APIRouter(prefix="/api/matpool", tags=["matpool"])
MCP_URL = "http://127.0.0.1:9033/mcp"
MATPOOL_CATALOG = {"domain_list", "instance_list", "rental_get_image_config", "rental_list_images", "rental_list_pools"}
RESOURCE_NAME = re.compile(r"(?:matpool_)?(?:list|get|search|query|describe)_(?:(?:available|gpu|cpu|compute|market|host)_)?(?:gpus?|cpus?|instances?|resources?|offers?|machines?|hosts?|regions?|inventory|stock|products?|prices?|market|zones?)", re.ASCII)
MUTATION_NAME = re.compile(r"rent|create|buy|order|charge|release|delete|stop|start|exec|renew|pay|update|cancel", re.I)
PRIVATE_FIELD = re.compile(r"password|secret|token|private.?key|credential", re.I)


class ResourceQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_.-]+$")
    arguments: dict = Field(default_factory=dict, max_length=32)


def resource_tool(tool, configured_names):
    annotations = tool.annotations
    if annotations is not None and (annotations.read_only_hint is False or annotations.destructive_hint is True):
        return False
    # Some desktop versions omit readOnlyHint. An operator can explicitly allow a catalog query by name.
    if tool.name in configured_names and not MUTATION_NAME.search(tool.name):
        return True
    is_catalog = tool.name in MATPOOL_CATALOG or RESOURCE_NAME.fullmatch(tool.name)
    return bool(is_catalog and annotations is not None and annotations.read_only_hint is True)


def public_json(payload):
    if isinstance(payload, dict):
        return {key: public_json(value) for key, value in payload.items() if not PRIVATE_FIELD.search(key)}
    if isinstance(payload, list):
        return [public_json(value) for value in payload]
    return payload


def resource_result(result):
    data = result.structured_content
    if data is None and len(result.content) == 1 and result.content[0].type == "text":
        try:
            data = json.loads(result.content[0].text)
        except ValueError:
            pass
    if isinstance(data, (dict, list)):
        return {"data": public_json(data), "text": []}
    return {"data": None, "text": [item.text[:16000] for item in result.content[:16] if item.type == "text"]}


@asynccontextmanager
async def matpool_session(settings):
    if not settings.matpool_enabled:
        raise ModelError("MATPOOL_DISABLED", "请先启用矩池云客户端的只读 MCP 服务。", status_code=503)
    try:
        async with asyncio.timeout(12), httpx2.AsyncClient(trust_env=False) as client:
            async with streamable_http_client(MCP_URL, http_client=client) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    reply = await session.list_tools()
                    available = list(reply.tools)
                    cursors = set()
                    while reply.next_cursor and len(cursors) < 8:
                        if reply.next_cursor in cursors:
                            raise ValueError("Repeated MCP cursor")
                        cursors.add(reply.next_cursor)
                        reply = await session.list_tools(params=PaginatedRequestParams(cursor=reply.next_cursor))
                        available.extend(reply.tools)
                    yield session, {tool.name: tool for tool in available
                                    if resource_tool(tool, settings.matpool_resource_tools)}
    except Exception as error:
        logging.getLogger(__name__).info("matpool_mcp_unavailable type=%s", type(error).__name__)
        raise ModelError("MATPOOL_UNAVAILABLE", "矩池云 MCP 暂不可用。请检查客户端、登录状态和只读服务开关。", status_code=503) from error


@router.get("/tools")
async def list_queries(request: Request, actor: Operator):
    async with matpool_session(request.app.state.settings) as (_, tools):
        return {"tools": [{"name": tool.name, "description": tool.description, "schema": tool.input_schema}
                          for tool in tools.values()]}


@router.post("/query")
async def query_resource(query: ResourceQuery, request: Request, actor: Operator):
    failure = None
    async with matpool_session(request.app.state.settings) as (session, tools):
        tool = tools.get(query.tool)
        if tool is None:
            failure = ModelError("MATPOOL_TOOL_FORBIDDEN", "只允许调用已发现的资源查询工具。", status_code=403)
        elif not Draft202012Validator(tool.input_schema).is_valid(query.arguments):
            failure = ModelError("MATPOOL_ARGUMENTS_INVALID", "查询参数未通过工具 schema 校验。")
        else:
            result = await session.call_tool(tool.name, query.arguments)
            if isinstance(result, CallToolResult) and not result.is_error:
                return {"tool": tool.name, **resource_result(result)}
            failure = ModelError("MATPOOL_QUERY_FAILED", "矩池云返回查询错误，请检查参数与账号状态。", status_code=502)
    raise failure


@router.get("/market")
async def market(request: Request, actor: Operator, category: int = Query(default=0, ge=0, le=1)):
    result = await query_resource(ResourceQuery(tool="rental_list_pools", arguments={"category": category}), request, actor)
    data = result["data"]
    if not isinstance(data, dict) or not isinstance(data.get("pools"), list):
        raise ModelError("MATPOOL_MARKET_INVALID", "矩池云未返回可读取的主机市场数据。", status_code=502)
    regions = {item["domain"]: item["displayName"] for item in data.get("domainInfos", [])}
    offers = []
    for pool in data["pools"]:
        hardware = (pool.get("machine") or {}).get("hardware") or {}
        machine, gpu = hardware.get("machine") or {}, hardware.get("gpu") or {}
        name = pool.get("gpu_model") or gpu.get("gpuName") if category == 0 else machine.get("cpuName")
        price = hardware.get("priceMillicent")
        domain = pool.get("domain")
        offers.append({"region": regions.get(domain) or str(domain or "未知区域"),
                       "model": name or ("GPU 主机" if category == 0 else "CPU 主机"),
                       "available": pool.get("max_available_units"), "disk_gb": machine.get("diskGB"),
                       "ram_mb": machine.get("ramMB"), "vram_mb": gpu.get("gpuRamMB") if category == 0 else None,
                       "hourly_price_cny": price / 100000 if isinstance(price, (int, float)) else None})
    return {"offers": offers, "observed_at": utc_now()}

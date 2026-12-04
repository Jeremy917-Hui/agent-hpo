"""Dashboard access to resource queries exposed by MatPool Desktop MCP."""

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import httpx2
from fastapi import APIRouter, Query, Request
from jsonschema import Draft202012Validator
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, PaginatedRequestParams
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from app.experiment_api import Operator
from app.models.base import ModelError
from app.telemetry import utc_now

router = APIRouter(prefix="/api/matpool", tags=["matpool"])
MCP_URL = "http://127.0.0.1:9033/mcp"
MATPOOL_CATALOG = {"domain_list", "instance_list", "rental_get_image_config", "rental_list_images", "rental_list_pools"}
RESOURCE_NAME = re.compile(r"(?:matpool_)?(?:list|get|search|query|describe)_(?:(?:available|gpu|cpu|compute|market|host)_)?(?:gpus?|cpus?|instances?|resources?|offers?|machines?|hosts?|regions?|inventory|stock|products?|prices?|market|zones?)", re.ASCII)
MUTATION_NAME = re.compile(r"rent|create|buy|order|charge|release|delete|stop|start|exec|renew|pay|update|cancel", re.I)
PRIVATE_FIELD = re.compile(r"password|secret|token|private.?key|credential", re.I)
SSH_TOOLS = {"instance_list", "terminal_open", "terminal_close"}
SSH_FINGERPRINT = r"^SHA256:[A-Za-z0-9+/]{43}=?$"
SSH_HOST = r"[A-Za-z0-9][A-Za-z0-9.\-]{0,252}"
SSH_USERNAME = r"[A-Za-z0-9_.-]{1,64}"


class ResourceQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_.-]+$")
    arguments: dict = Field(default_factory=dict, max_length=32)


class SSHCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instance_id: StrictInt = Field(gt=0, le=2**53 - 1)
    trusted_fingerprint: str | None = Field(default=None, pattern=SSH_FINGERPRINT)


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


def structured_result(result):
    data = result.structured_content
    if data is None and len(result.content) == 1 and result.content[0].type == "text":
        try:
            data = json.loads(result.content[0].text)
        except ValueError:
            pass
    return data


def resource_result(result):
    data = structured_result(result)
    if isinstance(data, (dict, list)):
        return {"data": public_json(data), "text": []}
    return {"data": None, "text": [item.text[:16000] for item in result.content[:16] if item.type == "text"]}


@asynccontextmanager
async def matpool_session(settings, *, ssh=False, session_timeout=None):
    if not settings.matpool_enabled:
        raise ModelError("MATPOOL_DISABLED", "请先启用矩池云客户端的只读 MCP 服务。", status_code=503)
    failure = None
    try:
        async with asyncio.timeout(session_timeout or (35 if ssh else 12)), httpx2.AsyncClient(trust_env=False) as client:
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
                    tools = {tool.name: tool for tool in available if (
                        tool.name in SSH_TOOLS and tool.annotations and tool.annotations.destructive_hint is not True
                        if ssh else resource_tool(tool, settings.matpool_resource_tools)
                    )}
                    try:
                        yield session, tools
                    except ModelError as error:
                        failure = error
    except Exception as error:
        logging.getLogger(__name__).info("matpool_mcp_unavailable type=%s", type(error).__name__)
        raise ModelError("MATPOOL_UNAVAILABLE", "矩池云 MCP 暂不可用。请检查客户端、登录状态和只读服务开关。", status_code=503) from error
    if failure:
        raise failure


async def call_ssh_tool(session, tools, name, arguments, timeout=8):
    tool = tools.get(name)
    if tool is None:
        raise ModelError("MATPOOL_SSH_TOOL_UNAVAILABLE", "客户端没有开放所需的实例或终端工具，请检查 MCP 权限。", status_code=503)
    if not Draft202012Validator(tool.input_schema).is_valid(arguments):
        raise ModelError("MATPOOL_SSH_SCHEMA_CHANGED", "客户端的 SSH 工具接口已变化，请核对客户端版本。", status_code=502)
    try:
        async with asyncio.timeout(timeout):
            reply = await session.call_tool(name, arguments)
    except TimeoutError:
        raise ModelError("MATPOOL_SSH_TIMEOUT", "矩池云未在时限内确认 SSH 请求。请在客户端核对实例和会话状态。",
                         status_code=504) from None
    data = structured_result(reply)
    if reply.is_error or (isinstance(data, dict) and data.get("code", 0) != 0):
        raise ModelError("MATPOOL_SSH_REQUEST_FAILED", "矩池云未完成 SSH 请求。请检查实例状态或在客户端尝试连接。", status_code=502)
    return data


def ssh_endpoint(ports):
    if not isinstance(ports, list):
        return None
    for mapping in ports:
        if not isinstance(mapping, dict) or mapping.get("protocol") != 1:
            continue
        value = mapping.get("url")
        if not isinstance(value, str) or len(value) > 512:
            continue
        try:
            # Display only validated fields, even if the vendor URL contains user info.
            url = urlsplit(value if "://" in value else "ssh://" + value)
            host, port, username = url.hostname, url.port or mapping.get("destPort"), url.username
        except ValueError:
            continue
        if (url.scheme == "ssh" and host and re.fullmatch(SSH_HOST, host)
                and type(port) is int and 1 <= port <= 65535):
            return {"host": host, "port": port,
                    "username": username if username and re.fullmatch(SSH_USERNAME, username) else None}
    return None


async def running_instances(session, tools):
    payload = await call_ssh_tool(session, tools, "instance_list", {"statuses": "2", "perPage": 100})
    if not isinstance(payload, dict) or not isinstance(payload.get("userNodes"), list):
        raise ModelError("MATPOOL_INSTANCE_LIST_INVALID", "客户端返回的实例列表格式无法读取。", status_code=502)
    instances = []
    for row in payload["userNodes"]:
        if not isinstance(row, dict) or row.get("status") != 2 or not isinstance(row.get("node"), dict):
            continue
        node = row["node"]
        instance_id = node.get("id")
        if type(instance_id) is not int or not 0 < instance_id <= 2**53 - 1:
            continue
        desc = row.get("desc")
        name = desc.get("name") if isinstance(desc, dict) else None
        instances.append({"instance_id": instance_id, "name": name[:100] if isinstance(name, str) else "",
                          "ssh": ssh_endpoint(node.get("ports"))})
    return instances


@router.get("/ssh/instances")
async def list_ssh_instances(request: Request, actor: Operator):
    async with matpool_session(request.app.state.settings, ssh=True) as (session, tools):
        return {"instances": await running_instances(session, tools),
                "can_check": {"terminal_open", "terminal_close"} <= tools.keys()}


@router.post("/ssh/check")
async def check_ssh(check: SSHCheck, request: Request, actor: Operator):
    async with matpool_session(request.app.state.settings, ssh=True) as (session, tools):
        if not {"terminal_open", "terminal_close"} <= tools.keys():
            raise ModelError("MATPOOL_SSH_TOOL_UNAVAILABLE", "矩池云客户端尚未开放所需的 SSH 终端工具。", status_code=503)
        instance = next((row for row in await running_instances(session, tools)
                         if row["instance_id"] == check.instance_id), None)
        if instance is None:
            raise ModelError("MATPOOL_INSTANCE_NOT_RUNNING", "所选实例未出现在当前账号的运行中列表。", status_code=404)
        arguments = {"id": check.instance_id}
        if check.trusted_fingerprint:
            arguments["trustedFingerprint"] = check.trusted_fingerprint
        data = await call_ssh_tool(session, tools, "terminal_open", arguments, timeout=15)
        if isinstance(data, dict):
            session_id, fingerprint = data.get("sessionId"), data.get("fingerprint")
            if isinstance(session_id, str) and session_id:
                try:
                    closed = await call_ssh_tool(session, tools, "terminal_close", {"sessionId": session_id}, timeout=4)
                except ModelError:
                    closed = False
                if closed is False or (isinstance(closed, dict) and (closed.get("closed") is False or closed.get("result") is False)):
                    raise ModelError("MATPOOL_SSH_CLOSE_FAILED", "SSH 终端已打开，关闭未获确认。请在矩池云客户端查看会话。",
                                     status_code=502)
                return {"status": "verified", "instance": instance}
            if isinstance(fingerprint, str) and re.fullmatch(SSH_FINGERPRINT, fingerprint):
                return {"status": "trust_required", "instance": instance, "fingerprint": fingerprint}
        raise ModelError("MATPOOL_SSH_REPLY_INVALID", "客户端没有返回可用的 SSH 终端会话。", status_code=502)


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

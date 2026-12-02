"""Real MCP stdio server. stdout is reserved exclusively for MCP messages."""

import asyncio
import logging
import os

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from app.agent.contracts import ToolReply, json_text
from app.agent.tools import ToolService, tool_definitions
from app.config import Settings
from app.datasets import DatasetStore


def create_server(settings, allowed_dataset_id=None):
    service = ToolService(settings, allowed_dataset_id)
    definitions = tool_definitions()

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[
            types.Tool(
                **definition, output_schema=ToolReply.model_json_schema(),
                annotations=types.ToolAnnotations(
                    read_only_hint=True, idempotent_hint=True,
                    destructive_hint=False, open_world_hint=False,
                ),
            ) for definition in definitions
        ])

    async def call_tool(ctx, params):
        # SQLite and full CSV scans must not block the protocol event loop.
        reply = await asyncio.to_thread(service.invoke, params.name, params.arguments or {})
        payload = reply.model_dump(mode="json")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json_text(payload))],
            structured_content=payload, is_error=not reply.ok,
        )

    return Server("agent-hpo-planning", version="0.1.0",
                  on_list_tools=list_tools, on_call_tool=call_tool)


async def serve():
    settings = Settings.load()
    settings.prepare()
    DatasetStore(settings).initialize()
    server = create_server(settings, os.environ.get("MCP_DATASET_ID"))
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)  # stderr, never stdout
    asyncio.run(serve())

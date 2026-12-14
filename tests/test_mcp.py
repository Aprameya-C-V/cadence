"""Tests for cadence.mcp against a real stdio MCP server subprocess."""

from __future__ import annotations

import sys

import pytest

mcp = pytest.importorskip("mcp")

from cadence.mcp import (  # noqa: E402 - skip first when the extra is missing
    MCPClient,
    UnsupportedSchema,
)
from cadence.tools import (  # noqa: E402
    AuthorizationError,
    ToolExecutor,
    ValidationError,
)

SERVER = '''
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

server = MCPServer("fixture")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def add(a: int, b: int) -> int:
    return a + b


@server.tool()
def remember(note: str) -> str:
    return "stored: " + note


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def fail(message: str) -> str:
    raise ToolError(message)


if __name__ == "__main__":
    server.run("stdio")
'''

ARRAY_SERVER = '''
from mcp.server.mcpserver import MCPServer

server = MCPServer("arrays")


@server.tool()
def tags(values: list[str]) -> str:
    return ",".join(values)


if __name__ == "__main__":
    server.run("stdio")
'''


def _script(tmp_path, body: str) -> str:
    path = tmp_path / "server.py"
    path.write_text(body)
    return str(path)


@pytest.fixture
def client(tmp_path):
    return MCPClient(sys.executable, [_script(tmp_path, SERVER)], timeout=5.0)


@pytest.mark.asyncio
async def test_list_and_adapt_tools(client):
    async with client:
        tools = {tool.name: tool for tool in await client.tools(readonly={"add"})}
        assert set(tools) == {"add", "remember", "fail"}
        assert tools["add"].sensitive is False
        assert tools["remember"].sensitive is True
        assert tools["fail"].sensitive is True
        schema = tools["add"].schema
        assert schema["type"] == "object"
        assert schema["properties"]["a"]["type"] == "integer"
        assert schema["required"] == ["a", "b"]


@pytest.mark.asyncio
async def test_readonly_hint_without_allowlist_stays_sensitive(client):
    async with client:
        tools = {tool.name: tool for tool in await client.tools()}
        assert tools["add"].sensitive is True


@pytest.mark.asyncio
async def test_calls_go_through_tool_executor(client):
    async with client:
        tools = await client.tools(readonly={"add", "fail"})
        with ToolExecutor(tools=tools) as executor:
            result = await executor.execute("add", {"a": 2, "b": 3}, session_id="s1")
            assert result.status == "committed"
            assert result.result == {"result": 5}

            with pytest.raises(ValidationError):
                await executor.execute("add", {"a": "two", "b": 3}, session_id="s1")

            with pytest.raises(AuthorizationError):
                await executor.execute("remember", {"note": "x"}, session_id="s1")

            readback = executor.request_readback(
                "remember", {"note": "x"}, session_id="s1"
            )
            assert executor.playback_receipt(readback.readback_id) is True
            confirmation = executor.confirm(readback.readback_id)
            assert confirmation is not None
            result = await executor.execute(
                "remember",
                {"note": "x"},
                session_id="s1",
                confirmation=confirmation,
            )
            assert result.status == "committed"
            assert result.result == {"result": "stored: x"}

            result = await executor.execute(
                "fail", {"message": "boom"}, session_id="s1"
            )
            assert result.status == "uncertain"
            assert "boom" in (result.error or "")


@pytest.mark.asyncio
async def test_unsupported_schema_is_rejected(tmp_path):
    client = MCPClient(sys.executable, [_script(tmp_path, ARRAY_SERVER)], timeout=5.0)
    async with client:
        with pytest.raises(UnsupportedSchema):
            await client.tools()


@pytest.mark.asyncio
async def test_not_connected_raises():
    client = MCPClient(sys.executable, ["-c", "pass"])
    with pytest.raises(Exception, match="not connected"):
        await client.listed()

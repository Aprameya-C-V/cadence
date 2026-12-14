"""MCP client that exposes a stdio server's tools to :mod:`cadence.tools`.

One :class:`MCPClient` owns a subprocess and an official `mcp` SDK
`ClientSession`.  :meth:`MCPClient.tools` turns the server's listing into
`cadence.tools.Tool` objects, so every call still passes through
`ToolExecutor` (validation, idempotency, confirmation).

Two rules are deliberate:

* A tool is **sensitive** unless the server sets `readOnlyHint: true` *and*
  the caller puts its name in the read-only allowlist.  A hint from the server
  is not an authorization decision.
* The server's `inputSchema` is translated onto the JSON Schema subset
  `cadence.tools.validate` actually enforces.  A schema using keywords the
  validator would silently ignore (`$ref`, arrays, unions, patterns, ...) is
  rejected with :class:`UnsupportedSchema` rather than exposed with weaker
  validation than the server declared.

Nothing here talks to a network transport; the only I/O is the child process's
stdin/stdout.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client, types

from .tools import Tool, ToolError, ToolExecutor

__all__ = [
    "MCPClient",
    "MCPError",
    "MCPToolError",
    "UnsupportedSchema",
    "adapt_schema",
    "register",
]

# Keywords this module understands and maps onto cadence.tools.validate.
_ANNOTATIONS = frozenset(
    {
        "$comment",
        "$schema",
        "default",
        "deprecated",
        "description",
        "examples",
        "readOnly",
        "title",
        "writeOnly",
    }
)
_TYPES = frozenset({"boolean", "integer", "number", "object", "string"})
_CONSTRAINTS = frozenset({"additionalProperties", "enum", "maximum", "minimum", "properties", "required", "type"})
_MAX_PAGES = 50


class MCPError(ToolError):
    """Base error for MCP connection, schema and call failures."""


class UnsupportedSchema(MCPError):
    """The server declared a schema the local validator cannot enforce."""


class MCPToolError(MCPError):
    """The server reported a tool call as an error."""


def _adapt(schema: Any, path: str) -> dict[str, Any]:
    if not isinstance(schema, dict):
        raise UnsupportedSchema(f"{path}: schema must be an object")
    unsupported = set(schema) - _ANNOTATIONS - _CONSTRAINTS
    if unsupported:
        raise UnsupportedSchema(
            f"{path}: unsupported keywords {', '.join(sorted(unsupported))}"
        )
    kind = schema.get("type")
    if kind not in _TYPES:
        raise UnsupportedSchema(f"{path}: unsupported type {kind!r}")
    clean: dict[str, Any] = {"type": kind}
    if "description" in schema:
        if not isinstance(schema["description"], str):
            raise UnsupportedSchema(f"{path}: description must be a string")
        clean["description"] = schema["description"]
    if "enum" in schema:
        enum = schema["enum"]
        if not isinstance(enum, list) or not enum:
            raise UnsupportedSchema(f"{path}: enum must be a non-empty list")
        clean["enum"] = list(enum)
    for bound in ("minimum", "maximum"):
        if bound in schema:
            value = schema[bound]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise UnsupportedSchema(f"{path}: {bound} must be a number")
            if not math.isfinite(value):
                raise UnsupportedSchema(f"{path}: {bound} must be finite")
            clean[bound] = value
    if kind == "object":
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise UnsupportedSchema(f"{path}: properties must be an object")
        clean["properties"] = {
            name: _adapt(value, f"{path}.{name}")
            for name, value in properties.items()
        }
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(
            isinstance(name, str) for name in required
        ):
            raise UnsupportedSchema(f"{path}: required must be a list of strings")
        clean["required"] = list(required)
        extra = schema.get("additionalProperties", True)
        if extra not in (True, False):
            raise UnsupportedSchema(
                f"{path}: additionalProperties must be true or false"
            )
        clean["additionalProperties"] = extra
    return clean


def adapt_schema(schema: Any) -> dict[str, Any]:
    """Translate an MCP `inputSchema` to the subset `validate` enforces.

    Raises :class:`UnsupportedSchema` rather than dropping a keyword the local
    validator does not implement.
    """
    clean = _adapt(schema, "$")
    if clean.get("type") != "object":
        raise UnsupportedSchema("$: tool inputSchema must have type 'object'")
    return clean


def _text(result: Any) -> str:
    parts = [
        block.text for block in result.content if isinstance(block, types.TextContent)
    ]
    return "\n".join(parts)


class MCPClient:
    """A connected MCP server and its exposed tools."""

    def __init__(
        self,
        command: str,
        args: Collection[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = 10.0,
    ):
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty str")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
            raise ValueError("timeout must be a positive number")
        if timeout <= 0:
            raise ValueError("timeout must be a positive number")
        self.command = command
        self.args = list(args)
        self.env = dict(env) if env is not None else None
        self.cwd = cwd
        self.timeout = float(timeout)
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def connect(self) -> MCPClient:
        if self._session is not None:
            return self
        stack = AsyncExitStack()
        params = StdioServerParameters(
            command=self.command,
            args=self.args,
            env=self.env,
            cwd=self.cwd,
        )
        try:
            streams = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(*streams))
            await session.initialize()
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack
        self._session = session
        return self

    async def __aenter__(self) -> MCPClient:
        return await self.connect()

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def close(self) -> None:
        stack, self._stack = self._stack, None
        self._session = None
        if stack is not None:
            await stack.aclose()

    def _require(self) -> ClientSession:
        if self._session is None:
            raise MCPError("client is not connected")
        return self._session

    async def listed(self) -> list[types.Tool]:
        """The server's raw tool listing, following pagination."""
        session = self._require()
        tools: list[types.Tool] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
            result = await session.list_tools(params=params)
            tools.extend(result.tools)
            cursor = result.next_cursor
            if cursor is None:
                return tools
        raise MCPError(f"tool listing exceeded {_MAX_PAGES} pages")

    def _handler(self, tool: types.Tool):
        async def call(arguments: dict[str, Any], _key: str) -> Any:
            result = await self._require().call_tool(
                tool.name, arguments, read_timeout_seconds=self.timeout
            )
            if result.is_error:
                raise MCPToolError(_text(result) or f"{tool.name} failed")
            if result.structured_content is not None:
                return result.structured_content
            text = _text(result)
            if text:
                return {"content": text}
            return {
                "content": [
                    block.model_dump(mode="json", by_alias=True)
                    for block in result.content
                ]
            }

        return call

    async def tools(self, readonly: Collection[str] = ()) -> list[Tool]:
        """Adapt the listing to `cadence.tools.Tool` objects.

        `readonly` names tools the caller trusts to be side-effect free when
        the server also marks them `readOnlyHint: true`.  Every other tool is
        sensitive and needs the executor's readback and confirmation gates.
        """
        allowed = frozenset(readonly)
        if not all(isinstance(name, str) for name in allowed):
            raise TypeError("readonly must contain tool names")
        exposed: list[Tool] = []
        for raw in await self.listed():
            hint = bool(raw.annotations and raw.annotations.read_only_hint is True)
            exposed.append(
                Tool(
                    name=raw.name,
                    description=raw.description or "",
                    schema=adapt_schema(raw.input_schema),
                    handler=self._handler(raw),
                    sensitive=not (hint and raw.name in allowed),
                    timeout=self.timeout,
                )
            )
        return exposed

    async def register(
        self, executor: ToolExecutor, readonly: Collection[str] = ()
    ) -> list[str]:
        """Register every exposed tool on an executor and return their names."""
        names = []
        for tool in await self.tools(readonly):
            executor.register(tool)
            names.append(tool.name)
        return names


async def register(
    executor: ToolExecutor, client: MCPClient, readonly: Collection[str] = ()
) -> list[str]:
    """Register `client`'s tools on `executor`."""
    return await client.register(executor, readonly)

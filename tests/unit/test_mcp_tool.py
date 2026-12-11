from typing import Any

from shiwarcode.core.mcp.client import (
    McpRpcError,
    McpServerUnavailableError,
    McpToolDef,
)
from shiwarcode.core.mcp.tool import McpTool


class _FakeClient:
    def __init__(self, result: str = "ok", exc: BaseException | None = None) -> None:
        self.result = result
        self.exc = exc
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append((name, arguments))
        if self.exc is not None:
            raise self.exc
        return self.result


def _tool_def(
    name: str = "echo",
    description: str = "",
    schema: dict[str, Any] | None = None,
) -> McpToolDef:
    return McpToolDef(name=name, description=description, input_schema=schema or {})


def test_name_prefix_and_defaults() -> None:
    tool = McpTool(_FakeClient(), "srv", _tool_def())
    assert tool.name == "srv__echo"
    assert tool.description == "MCP tool from srv"
    assert tool.input_schema == {"type": "object", "properties": {}}
    assert tool.params_model is None


def test_custom_description_and_schema() -> None:
    schema = {"type": "object", "properties": {"text": {"type": "string"}}}
    tool = McpTool(_FakeClient(), "srv", _tool_def("t", "Echo text", schema))
    assert tool.name == "srv__t"
    assert tool.description == "Echo text"
    assert tool.input_schema == schema


async def test_invoke_returns_text_and_forwards_arguments() -> None:
    client = _FakeClient("hello")
    tool = McpTool(client, "srv", _tool_def())

    result = await tool.invoke({"text": "hi"})

    assert not result.is_error
    assert result.content == "hello"
    assert client.calls == [("echo", {"text": "hi"})]


async def test_server_unavailable_is_error() -> None:
    tool = McpTool(_FakeClient(exc=McpServerUnavailableError("gone")), "srv", _tool_def())
    result = await tool.invoke({})
    assert result.is_error
    assert result.error_type == "runtime_error"
    assert "unavailable" in result.content


async def test_rpc_error_is_error() -> None:
    tool = McpTool(_FakeClient(exc=McpRpcError("boom", code=-1)), "srv", _tool_def())
    result = await tool.invoke({})
    assert result.is_error
    assert "boom" in result.content
    assert "srv__echo" in result.content


async def test_unexpected_error_is_error() -> None:
    tool = McpTool(_FakeClient(exc=RuntimeError("oops")), "srv", _tool_def())
    result = await tool.invoke({})
    assert result.is_error
    assert "unexpected" in result.content

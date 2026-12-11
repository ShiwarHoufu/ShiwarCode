from typing import Any

from shiwarcode.core.mcp.client import (
    McpClient,
    McpRpcError,
    McpServerUnavailableError,
    McpToolDef,
)
from shiwarcode.core.tools.base import BaseTool, ToolResult


# 把 MCP 工具包装为 BaseTool，使 ToolRegistry 可透明调用
class McpTool(BaseTool):
    params_model = None  # input_schema 来自 MCP tool_def，不做 pydantic 校验

    # 工具名加 server 前缀防止不同 server 重名
    def __init__(self, client: McpClient, server_name: str, tool_def: McpToolDef) -> None:
        self._client = client
        self._server_name = server_name
        self._tool_def = tool_def
        self.name = f"{server_name}__{tool_def.name}"
        self.description = tool_def.description or f"MCP tool from {server_name}"
        self.input_schema: dict[str, Any] = tool_def.input_schema or {
            "type": "object",
            "properties": {},
        }

    # 调用 MCP server 上的工具；连接 / RPC / 未知错误都转成工具失败
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        try:
            content = await self._client.call_tool(self._tool_def.name, dict(params))
            return ToolResult(content=content)
        except McpServerUnavailableError as exc:
            return ToolResult(
                content=f"mcp server '{self._server_name}' unavailable: {exc}",
                is_error=True,
                error_type="runtime_error",
            )
        except McpRpcError as exc:
            return ToolResult(
                content=f"mcp tool '{self.name}' error: {exc}",
                is_error=True,
                error_type="runtime_error",
            )
        except Exception as exc:
            return ToolResult(
                content=f"mcp tool '{self.name}' unexpected error: {exc}",
                is_error=True,
                error_type="runtime_error",
            )

import asyncio
import json
import sys
from pathlib import Path

import pytest

import shiwarcode.core.mcp.client as client_module
from shiwarcode.core.mcp.client import (
    McpClient,
    McpRpcError,
    McpServerUnavailableError,
)

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "fake_mcp_server.py"


async def test_stdio_handshake_list_and_call() -> None:
    client = McpClient()
    await client.connect_stdio(sys.executable, [str(_FIXTURE)])
    try:
        tools = await client.list_tools()
        by_name = {tool.name: tool for tool in tools}
        assert {"echo", "fail", "hang", "junk"} <= set(by_name)
        assert by_name["echo"].input_schema["type"] == "object"

        assert await client.call_tool("echo", {"text": "hi"}) == '{"text": "hi"}'
        # server 先发一行非 JSON，客户端跳过它继续等响应
        assert await client.call_tool("junk", {}) == "after junk"
    finally:
        await client.close()


async def test_rpc_error_includes_code() -> None:
    client = McpClient()
    await client.connect_stdio(sys.executable, [str(_FIXTURE)])
    try:
        with pytest.raises(McpRpcError) as exc_info:
            await client.call_tool("fail", {})
        assert exc_info.value.code == -32001
        assert "boom" in str(exc_info.value)

        with pytest.raises(McpRpcError) as unknown:
            await client.call_tool("nope", {})
        assert unknown.value.code == -32601
    finally:
        await client.close()


async def test_read_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    client = McpClient()
    await client.connect_stdio(sys.executable, [str(_FIXTURE)])
    # 握手完成后再缩短超时，避免进程启动时间把 initialize 拖超时
    monkeypatch.setattr(client_module, "_READ_TIMEOUT_S", 0.05)
    try:
        with pytest.raises(McpServerUnavailableError, match="timeout"):
            await client.call_tool("hang", {})
    finally:
        await client.close()


async def test_eof_is_unavailable() -> None:
    client = McpClient()
    script = "import sys; sys.stdin.readline(); sys.exit(0)"
    with pytest.raises(McpServerUnavailableError, match="closed"):
        await client.connect_stdio(sys.executable, ["-c", script])
    await client.close()


async def test_call_before_connect_is_unavailable() -> None:
    with pytest.raises(McpServerUnavailableError, match="not connected"):
        await McpClient().list_tools()


async def test_tcp_transport_and_string_ids() -> None:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                line = await reader.readline()
                if not line:
                    return
                request = json.loads(line)
                method = request.get("method")
                request_id = request.get("id")
                if method == "notifications/initialized":
                    continue
                if method == "initialize":
                    result: dict[str, object] = {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "serverInfo": {"name": "tcp-fake", "version": "0.1"},
                    }
                elif method == "tools/list":
                    result = {
                        "tools": [
                            {"name": "tcp_echo", "description": "d", "inputSchema": {}}
                        ]
                    }
                elif method == "tools/call":
                    result = {"content": [{"type": "text", "text": "tcp ok"}]}
                else:
                    result = {}
                # 故意用字符串 id 返回，验证客户端兼容
                payload = {"jsonrpc": "2.0", "id": str(request_id), "result": result}
                writer.write((json.dumps(payload) + "\n").encode())
                await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    assert server.sockets is not None
    port = int(server.sockets[0].getsockname()[1])

    client = McpClient()
    try:
        await client.connect_tcp("127.0.0.1", port)
        tools = await client.list_tools()
        assert [tool.name for tool in tools] == ["tcp_echo"]
        assert await client.call_tool("tcp_echo", {}) == "tcp ok"
    finally:
        await client.close()
        server.close()
        await server.wait_closed()

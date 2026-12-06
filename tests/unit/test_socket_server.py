import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest

from shiwarcode.core.bus.commands import PingCommand, PongResult
from shiwarcode.core.bus.envelope import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
)
from shiwarcode.core.transport.socket_server import CommandHandler, SocketServer

_PING_REQ = (
    b'{"jsonrpc": "2.0", "id": "1", "method": "core.ping", "params": {"client": "cli/0.1.0"}}'
)


# 校验参数并返回固定 PongResult 的 ping handler
async def ping_handler(params: dict[str, Any]) -> PongResult:
    PingCommand.model_validate(params)
    return PongResult(
        server_version="0.1.0",
        uptime_ms=42,
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


# 注册 handlers 并启动 server，返回实际监听端口
async def start(server: SocketServer, handlers: dict[str, CommandHandler]) -> int:
    for method, handler in handlers.items():
        server.register(method, handler)
    _host, port = (await server.start()).rsplit(":", 1)
    return int(port)


# 向 server 发送若干行，返回每一行对应的响应
async def exchange(port: int, *lines: bytes) -> list[dict[str, Any]]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        for line in lines:
            writer.write(line + b"\n")
        await writer.drain()
        responses = []
        for _ in lines:
            raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
            responses.append(json.loads(raw))
        return responses
    finally:
        writer.close()
        await writer.wait_closed()


# 模拟对端已重置连接：写入正常，drain 时抛 ConnectionResetError
class _ResetWriter:
    def write(self, data: bytes) -> None: ...

    async def drain(self) -> None:
        raise ConnectionResetError("reset by peer")

    def close(self) -> None: ...

    async def wait_closed(self) -> None: ...

    def get_extra_info(self, name: str, default: Any = None) -> Any:
        return default


# 每个用例一个 SocketServer，用完自动关闭
@pytest.fixture
async def server() -> AsyncIterator[SocketServer]:
    srv = SocketServer("127.0.0.1", 0)
    yield srv
    await srv.stop()


async def test_ping_roundtrip(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    [resp] = await exchange(port, _PING_REQ)
    assert resp["id"] == "1"
    assert resp["result"] == {
        "server_version": "0.1.0",
        "uptime_ms": 42,
        "received_at": "2026-01-01T00:00:00Z",
    }


async def test_multiple_requests_on_one_connection(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    first, second = await exchange(port, _PING_REQ, _PING_REQ.replace(b'"id": "1"', b'"id": "2"'))
    assert first["id"] == "1"
    assert second["id"] == "2"


async def test_handler_receives_params(server: SocketServer) -> None:
    seen: list[dict[str, Any]] = []

    async def handler(params: dict[str, Any]) -> dict[str, Any]:
        seen.append(params)
        return {"ok": True}

    port = await start(server, {"echo": handler})
    [resp] = await exchange(
        port, b'{"jsonrpc": "2.0", "id": "1", "method": "echo", "params": {"a": 1}}'
    )
    assert seen == [{"a": 1}]
    assert resp["result"] == {"ok": True}  # handler 返回非 pydantic 对象时原样透传


async def test_invalid_json_returns_parse_error(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    [resp] = await exchange(port, b"{not json")
    assert resp["error"]["code"] == PARSE_ERROR
    assert resp["id"] is None


async def test_invalid_utf8_returns_parse_error(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    [resp] = await exchange(port, b"\xff\xfe\xfd")
    assert resp["error"]["code"] == PARSE_ERROR


async def test_non_object_json_returns_invalid_request(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    [resp] = await exchange(port, b"[1, 2]")
    assert resp["error"]["code"] == INVALID_REQUEST


async def test_missing_id_returns_invalid_request(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    [resp] = await exchange(port, b'{"jsonrpc": "2.0", "method": "core.ping"}')
    assert resp["error"]["code"] == INVALID_REQUEST
    assert resp["id"] is None


async def test_unknown_method_returns_method_not_found(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    [resp] = await exchange(port, b'{"jsonrpc": "2.0", "id": "7", "method": "core.nope"}')
    assert resp["error"]["code"] == METHOD_NOT_FOUND
    assert resp["id"] == "7"


async def test_handler_validation_error_returns_invalid_params(server: SocketServer) -> None:
    async def handler(params: dict[str, Any]) -> None:
        PingCommand.model_validate(params)  # 缺 client → ValidationError

    port = await start(server, {"core.ping": handler})
    [resp] = await exchange(
        port, b'{"jsonrpc": "2.0", "id": "1", "method": "core.ping", "params": {}}'
    )
    assert resp["error"]["code"] == INVALID_PARAMS
    assert resp["id"] == "1"


async def test_handler_exception_returns_internal_error(server: SocketServer) -> None:
    async def handler(params: dict[str, Any]) -> None:
        raise RuntimeError("secret detail")

    port = await start(server, {"boom": handler})
    [resp] = await exchange(port, b'{"jsonrpc": "2.0", "id": "1", "method": "boom"}')
    assert resp["error"]["code"] == INTERNAL_ERROR
    assert resp["error"]["message"] == "Internal error"
    assert "secret detail" not in json.dumps(resp)  # 异常细节不泄漏给客户端


async def test_oversized_line_returns_error_and_closes(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(b" " * (1024 * 1024 + 1) + b"\n")
        await writer.drain()
        resp = json.loads(await asyncio.wait_for(reader.readline(), timeout=5.0))
        assert resp["error"]["message"] == "Request too large"
        assert await asyncio.wait_for(reader.readline(), timeout=5.0) == b""  # 服务端已关闭连接
    finally:
        writer.close()
        await writer.wait_closed()


async def test_client_reset_is_swallowed(server: SocketServer) -> None:
    await start(server, {"core.ping": ping_handler})
    reader = asyncio.StreamReader()
    reader.feed_data(_PING_REQ + b"\n")
    reader.feed_eof()
    await server._handle_connection(reader, _ResetWriter())  # type: ignore[arg-type] 不应抛异常


async def test_start_exits_when_port_in_use(server: SocketServer) -> None:
    port = await start(server, {})
    other = SocketServer("127.0.0.1", port)
    with pytest.raises(SystemExit, match="core already running"):
        await other.start()


async def test_stop_closes_listening_socket(server: SocketServer) -> None:
    port = await start(server, {})
    await server.stop()
    with pytest.raises(OSError):
        await asyncio.open_connection("127.0.0.1", port)

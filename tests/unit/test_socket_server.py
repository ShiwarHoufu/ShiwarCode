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
    RUN_IN_PROGRESS,
    RpcError,
)
from shiwarcode.core.transport.socket_server import CommandHandler, SocketServer

_PING_REQ = (
    b'{"jsonrpc": "2.0", "id": "1", "method": "core.ping", "params": {"client": "cli/0.1.0"}}'
)


# 校验参数并返回固定 PongResult 的 ping handler
async def ping_handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> PongResult:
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


# 记录 on_disconnect 收到的 writer，并提供等待回调触发的 event
class _DisconnectRecorder:
    def __init__(self) -> None:
        self.writers: list[asyncio.StreamWriter] = []
        self.called = asyncio.Event()

    def __call__(self, writer: asyncio.StreamWriter) -> None:
        self.writers.append(writer)
        self.called.set()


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

    async def handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any]:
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
    async def handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        PingCommand.model_validate(params)  # 缺 client → ValidationError

    port = await start(server, {"core.ping": handler})
    [resp] = await exchange(
        port, b'{"jsonrpc": "2.0", "id": "1", "method": "core.ping", "params": {}}'
    )
    assert resp["error"]["code"] == INVALID_PARAMS
    assert resp["id"] == "1"


async def test_handler_exception_returns_internal_error(server: SocketServer) -> None:
    async def handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        raise RuntimeError("secret detail")

    port = await start(server, {"boom": handler})
    [resp] = await exchange(port, b'{"jsonrpc": "2.0", "id": "1", "method": "boom"}')
    assert resp["error"]["code"] == INTERNAL_ERROR
    assert resp["error"]["message"] == "Internal error"
    assert "secret detail" not in json.dumps(resp)  # 异常细节不泄漏给客户端


async def test_handler_receives_its_own_writer(server: SocketServer) -> None:
    seen: list[asyncio.StreamWriter] = []

    async def handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any]:
        seen.append(writer)
        return {"ok": True}

    port = await start(server, {"echo": handler})
    clients = [await asyncio.open_connection("127.0.0.1", port) for _ in range(2)]
    try:
        for _reader, client in clients:
            client.write(b'{"jsonrpc": "2.0", "id": "1", "method": "echo", "params": {}}\n')
            await client.drain()
        for reader, _client in clients:
            await asyncio.wait_for(reader.readline(), timeout=5.0)

        # 每条连接的 handler 拿到的是服务端那一侧的 writer，且互不相同
        assert len(seen) == 2
        assert seen[0] is not seen[1]
        assert all(server_side is not client for server_side, (_r, client) in zip(seen, clients))
        # 服务端 writer 的对端端口 = 对应客户端的本地端口（不依赖两条连接的先后顺序）
        assert {w.get_extra_info("peername")[1] for w in seen} == {
            c.get_extra_info("sockname")[1] for _r, c in clients
        }
    finally:
        for _reader, client in clients:
            client.close()
            await client.wait_closed()


async def test_rpc_error_is_returned_with_its_own_code(server: SocketServer) -> None:
    async def handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        raise RpcError(RUN_IN_PROGRESS, "a run is already in progress")

    port = await start(server, {"agent.run": handler})
    [resp] = await exchange(
        port, b'{"jsonrpc": "2.0", "id": "9", "method": "agent.run", "params": {}}'
    )
    assert resp["id"] == "9"
    assert resp["error"]["code"] == RUN_IN_PROGRESS
    assert resp["error"]["message"] == "a run is already in progress"
    assert "result" not in resp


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


async def test_on_disconnect_is_called_once_per_connection() -> None:
    recorder = _DisconnectRecorder()
    srv = SocketServer("127.0.0.1", 0, on_disconnect=recorder)
    try:
        port = await start(srv, {"core.ping": ping_handler})

        await exchange(port, _PING_REQ)
        await asyncio.wait_for(recorder.called.wait(), timeout=5.0)
        assert len(recorder.writers) == 1

        recorder.called.clear()
        await exchange(port, _PING_REQ)
        await asyncio.wait_for(recorder.called.wait(), timeout=5.0)
        assert len(recorder.writers) == 2
        assert recorder.writers[0] is not recorder.writers[1]
    finally:
        await srv.stop()


async def test_on_disconnect_is_called_when_oversized_line_closes_connection() -> None:
    recorder = _DisconnectRecorder()
    srv = SocketServer("127.0.0.1", 0, on_disconnect=recorder)
    try:
        port = await start(srv, {"core.ping": ping_handler})
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(b" " * (1024 * 1024 + 1) + b"\n")
            await writer.drain()
            resp = json.loads(await asyncio.wait_for(reader.readline(), timeout=5.0))
            assert resp["error"]["message"] == "Request too large"
            assert await asyncio.wait_for(reader.readline(), timeout=5.0) == b""  # 服务端已关闭连接
            await asyncio.wait_for(recorder.called.wait(), timeout=5.0)
            assert len(recorder.writers) == 1
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await srv.stop()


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


# 长 RPC 还在等的时候，同一连接上的后续命令必须能被读进来并先返回
async def test_slow_handler_does_not_block_other_commands(server: SocketServer) -> None:
    release = asyncio.Event()
    started = asyncio.Event()

    async def slow(params: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any]:
        started.set()
        await release.wait()
        return {"slow": True}

    port = await start(server, {"slow": slow, "core.ping": ping_handler})
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(b'{"jsonrpc": "2.0", "id": "slow", "method": "slow", "params": {}}\n')
        await writer.drain()
        await asyncio.wait_for(started.wait(), timeout=5.0)

        writer.write(_PING_REQ + b"\n")
        await writer.drain()

        # slow 还没结束，ping 的响应应该先到，并按自己的 id 返回
        first = json.loads(await asyncio.wait_for(reader.readline(), timeout=5.0))
        assert first["id"] == "1"
        assert first["result"]["server_version"] == "0.1.0"

        release.set()
        second = json.loads(await asyncio.wait_for(reader.readline(), timeout=5.0))
        assert second["id"] == "slow"
        assert second["result"] == {"slow": True}
    finally:
        release.set()
        writer.close()
        await writer.wait_closed()


# stop() 会取消还在执行的 handler，而不是干等它自然结束
async def test_stop_cancels_running_handlers(server: SocketServer) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow(params: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    port = await start(server, {"slow": slow})
    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(b'{"jsonrpc": "2.0", "id": "1", "method": "slow", "params": {}}\n')
        await writer.drain()
        await asyncio.wait_for(started.wait(), timeout=5.0)

        await asyncio.wait_for(server.stop(), timeout=2.0)
        assert cancelled.is_set()
    finally:
        writer.close()
        await writer.wait_closed()


# 客户端在 handler 返回前断线：迟到的响应写失败被吞掉，服务端继续可用
async def test_handler_finishing_after_disconnect_does_not_crash(server: SocketServer) -> None:
    release = asyncio.Event()
    started = asyncio.Event()

    async def slow(params: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any]:
        started.set()
        await release.wait()
        return {"late": True}

    port = await start(server, {"slow": slow, "core.ping": ping_handler})
    _reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b'{"jsonrpc": "2.0", "id": "1", "method": "slow", "params": {}}\n')
    await writer.drain()
    await asyncio.wait_for(started.wait(), timeout=5.0)

    writer.close()
    await writer.wait_closed()
    release.set()
    await asyncio.sleep(0.05)  # 让迟到的响应走到 _send

    [resp] = await exchange(port, _PING_REQ)
    assert resp["id"] == "1"
    assert resp["result"]["server_version"] == "0.1.0"


async def test_stop_closes_idle_connections(server: SocketServer) -> None:
    port = await start(server, {"core.ping": ping_handler})
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(_PING_REQ + b"\n")
        await writer.drain()
        assert json.loads(await asyncio.wait_for(reader.readline(), timeout=5.0))["id"] == "1"

        # 连接还开着（没有新请求）：stop() 之后客户端应该马上读到 EOF，而不是一直挂着
        await asyncio.wait_for(server.stop(), timeout=1.0)
        assert await asyncio.wait_for(reader.readline(), timeout=1.0) == b""
    finally:
        writer.close()
        await writer.wait_closed()

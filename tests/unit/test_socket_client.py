import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.envelope import (
    METHOD_NOT_FOUND,
    RUN_IN_PROGRESS,
    EventPushEnvelope,
    RpcError,
)
from shiwarcode.core.bus.events import RunStartedEvent
from shiwarcode.core.transport.socket_client import IpcError, SocketClient
from shiwarcode.core.transport.socket_server import CommandHandler, SocketServer
from tests.conftest import wait_until


# 手写的最小服务端：只收请求行，回复和推送都由测试直接控制
# （用来制造真实 SocketServer 做不到的场景：乱序响应、坏行、已读不回、主动挂断）
class _RawServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.received = asyncio.Event()
        self._writer: asyncio.StreamWriter | None = None
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._on_client, "127.0.0.1", 0)
        return int(self._server.sockets[0].getsockname()[1])

    async def stop(self) -> None:
        self.hang_up()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _on_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._writer = writer
        while line := await reader.readline():
            self.requests.append(json.loads(line))
            self.received.set()

    # 写一行原始文本（发坏行用）
    def send(self, raw: str) -> None:
        assert self._writer is not None
        self._writer.write(raw.encode() + b"\n")

    def reply(self, req_id: str, result: dict[str, Any]) -> None:
        self.send(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}))

    def push(self, event: dict[str, Any]) -> None:
        self.send(json.dumps({"kind": "event", "event": event}))

    def hang_up(self) -> None:
        if self._writer is not None:
            self._writer.close()


# 起一个真实的 SocketServer 并连上 client；结束时先停读循环，再关连接和服务器
@asynccontextmanager
async def connected_to(handlers: dict[str, CommandHandler]) -> AsyncIterator[SocketClient]:
    server = SocketServer("127.0.0.1", 0)
    for method, handler in handlers.items():
        server.register(method, handler)
    _host, port = (await server.start()).rsplit(":", 1)

    client = SocketClient("127.0.0.1", int(port))
    await client.connect()
    loop_task = asyncio.create_task(client.run_event_loop())
    try:
        yield client
    finally:
        loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)
        await client.close()
        await server.stop()


# 起一个手写的最小服务端并连上 client
@asynccontextmanager
async def connected_to_raw(server: _RawServer) -> AsyncIterator[SocketClient]:
    port = await server.start()
    client = SocketClient("127.0.0.1", port)
    await client.connect()
    loop_task = asyncio.create_task(client.run_event_loop())
    try:
        yield client
    finally:
        loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)
        await client.close()
        await server.stop()


def _started(run_id: str = "r1") -> dict[str, Any]:
    return RunStartedEvent(run_id=run_id, goal="g").model_dump(mode="json")


async def test_send_command_returns_result() -> None:
    async def echo(params: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any]:
        return {"echo": params["n"]}

    async with connected_to({"echo": echo}) as client:
        assert await client.send_command("echo", {"n": 1}) == {"echo": 1}


async def test_concurrent_commands_get_their_own_results() -> None:
    release = asyncio.Event()

    async def echo(params: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any]:
        if params.get("wait"):
            await release.wait()
        return {"echo": params["n"]}

    async with connected_to({"echo": echo}) as client:
        slow = asyncio.create_task(client.send_command("echo", {"n": 1, "wait": True}))
        fast = asyncio.create_task(client.send_command("echo", {"n": 2}))
        await wait_until(lambda: len(client._pending) == 2)
        release.set()

        assert await slow == {"echo": 1}
        assert await fast == {"echo": 2}


async def test_responses_are_matched_by_id() -> None:
    server = _RawServer()
    async with connected_to_raw(server) as client:
        first = asyncio.create_task(client.send_command("a", {"n": 1}))
        second = asyncio.create_task(client.send_command("b", {"n": 2}))
        await wait_until(lambda: len(server.requests) == 2)

        server.reply(server.requests[1]["id"], {"echo": 2})  # 故意先回后发的那个
        assert await asyncio.wait_for(second, timeout=5.0) == {"echo": 2}
        assert not first.done()

        server.reply(server.requests[0]["id"], {"echo": 1})
        assert await asyncio.wait_for(first, timeout=5.0) == {"echo": 1}


async def test_server_push_reaches_every_handler_as_typed_event() -> None:
    first: list[BaseModel] = []
    second: list[BaseModel] = []

    async def collect_first(event: BaseModel) -> None:
        first.append(event)

    async def collect_second(event: BaseModel) -> None:
        second.append(event)

    async def push_then_ok(
        params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> dict[str, Any]:
        envelope = EventPushEnvelope(event=_started())
        writer.write(envelope.model_dump_json().encode() + b"\n")
        return {"ok": True}

    async with connected_to({"push": push_then_ok}) as client:
        client.on_event(collect_first)
        client.on_event(collect_second)
        assert await client.send_command("push", {}) == {"ok": True}
        # 推送行排在响应行前面，send_command 返回时 handler 已经跑完了

    assert len(first) == 1 and len(second) == 1
    assert isinstance(first[0], RunStartedEvent)
    assert first[0].run_id == "r1"
    assert first[0].goal == "g"


async def test_unknown_event_type_is_skipped() -> None:
    server = _RawServer()
    received: list[BaseModel] = []

    async def collect(event: BaseModel) -> None:
        received.append(event)

    async with connected_to_raw(server) as client:
        client.on_event(collect)
        pending = asyncio.create_task(client.send_command("x", {}))
        await server.received.wait()

        server.push({"type": "future.event", "run_id": "r1"})
        server.push(_started())
        server.reply(server.requests[0]["id"], {"ok": True})
        assert await pending == {"ok": True}

    assert [type(e).__name__ for e in received] == ["RunStartedEvent"]


async def test_failing_event_handler_does_not_break_the_loop() -> None:
    server = _RawServer()
    received: list[BaseModel] = []

    async def boom(event: BaseModel) -> None:
        raise RuntimeError("boom")

    async def collect(event: BaseModel) -> None:
        received.append(event)

    async with connected_to_raw(server) as client:
        client.on_event(boom)
        client.on_event(collect)
        pending = asyncio.create_task(client.send_command("x", {}))
        await server.received.wait()

        server.push(_started())
        server.reply(server.requests[0]["id"], {"ok": True})
        assert await pending == {"ok": True}

    assert len(received) == 1


async def test_malformed_line_is_ignored() -> None:
    server = _RawServer()
    async with connected_to_raw(server) as client:
        pending = asyncio.create_task(client.send_command("x", {}))
        await server.received.wait()

        server.send("not json")
        server.reply(server.requests[0]["id"], {"ok": True})
        assert await pending == {"ok": True}


async def test_rpc_error_raises_ipc_error() -> None:
    async def busy(params: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        raise RpcError(RUN_IN_PROGRESS, "a run is already in progress")

    async with connected_to({"agent.run": busy}) as client:
        with pytest.raises(IpcError) as excinfo:
            await client.send_command("agent.run", {})

    assert excinfo.value.code == RUN_IN_PROGRESS
    assert excinfo.value.message == "a run is already in progress"


async def test_unknown_method_raises_ipc_error() -> None:
    async with connected_to({}) as client:
        with pytest.raises(IpcError) as excinfo:
            await client.send_command("nope", {})
    assert excinfo.value.code == METHOD_NOT_FOUND


async def test_disconnect_while_command_is_pending_raises_connection_error() -> None:
    server = _RawServer()
    async with connected_to_raw(server) as client:
        pending = asyncio.create_task(client.send_command("slow", {}, timeout=5.0))
        await server.received.wait()
        server.hang_up()

        with pytest.raises(ConnectionError):
            await pending
        assert client._pending == {}


async def test_send_command_times_out_and_clears_pending() -> None:
    server = _RawServer()
    async with connected_to_raw(server) as client:
        with pytest.raises(TimeoutError):
            await client.send_command("slow", {}, timeout=0.05)
        assert client._pending == {}

        # 超时之后连接照常可用；迟到的响应没人认领，不会串到下一条命令上
        pending = asyncio.create_task(client.send_command("x", {}))
        await wait_until(lambda: len(server.requests) == 2)
        server.reply(server.requests[0]["id"], {"late": True})
        server.reply(server.requests[1]["id"], {"ok": True})
        assert await pending == {"ok": True}


async def test_commands_require_connect() -> None:
    client = SocketClient("127.0.0.1", 1)
    with pytest.raises(RuntimeError):
        await client.send_command("x", {})
    with pytest.raises(RuntimeError):
        await client.run_event_loop()
    await client.close()  # 没连过时 close 什么都不做

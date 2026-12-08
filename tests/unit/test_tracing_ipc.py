import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shiwarcode.core.bus.commands import PingCommand, PongResult
from shiwarcode.core.bus.events import RunStartedEvent
from shiwarcode.core.trace.writer import TraceWriter
from shiwarcode.core.transport.ipc_broadcaster import IpcEventBroadcaster
from shiwarcode.core.transport.socket_server import SocketServer


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


async def _ping_handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> PongResult:
    PingCommand.model_validate(params)
    return PongResult(
        server_version="0.1.0",
        uptime_ms=42,
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


# 发一行请求并读回一行响应
async def _exchange(port: int, line: bytes) -> dict[str, Any]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(line + b"\n")
        await writer.drain()
        return json.loads(await asyncio.wait_for(reader.readline(), timeout=5.0))
    finally:
        writer.close()
        await writer.wait_closed()


def _request(method: str) -> bytes:
    return json.dumps(
        {"jsonrpc": "2.0", "id": "1", "method": method, "params": {"client": "cli/0.1.0"}}
    ).encode()


# 先收到命令、后发出响应，都带 client_id
async def test_command_and_response_are_traced(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    trace = TraceWriter(path)
    await trace.start()
    server = SocketServer("127.0.0.1", 0, trace=trace)
    server.register("core.ping", _ping_handler)
    _host, port = (await server.start()).rsplit(":", 1)

    try:
        await _exchange(int(port), _request("core.ping"))
    finally:
        await server.stop()
        await trace.stop()

    command, response = _records(path)
    assert (command["direction"], command["layer"], command["kind"]) == (
        "CLIENT→CORE",
        "ipc",
        "command",
    )
    assert command["client_id"].startswith("127.0.0.1:")
    assert command["data"]["method"] == "core.ping"
    assert (response["direction"], response["kind"]) == ("CORE→CLIENT", "response")
    assert response["data"]["result"]["server_version"] == "0.1.0"


# 错误响应记成 kind=error，data 里有完整的错误对象
async def test_error_response_is_traced_as_an_error(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    trace = TraceWriter(path)
    await trace.start()
    server = SocketServer("127.0.0.1", 0, trace=trace)
    _host, port = (await server.start()).rsplit(":", 1)

    try:
        await _exchange(int(port), _request("nope.method"))
    finally:
        await server.stop()
        await trace.stop()

    command, error = _records(path)
    assert command["data"]["method"] == "nope.method"
    assert error["kind"] == "error"
    assert error["data"]["error"]["code"] == -32601


# 广播器每推一条就记一条 push，带 event_type / sub_id / run_id
async def test_push_is_traced(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    trace = TraceWriter(path)
    await trace.start()
    broadcaster = IpcEventBroadcaster(trace=trace)
    writer = _FakeWriter()
    sub_id = broadcaster.subscribe(writer, ["run.*"])  # type: ignore[arg-type]

    try:
        await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))
    finally:
        await trace.stop()

    (push,) = _records(path)
    assert (push["direction"], push["layer"], push["kind"]) == ("CORE→CLIENT", "ipc", "push")
    assert push["run_id"] == "r1"
    assert push["client_id"] == "127.0.0.1:5000"
    assert push["data"] == {"sub_id": sub_id, "event_type": "run.started"}


# 没设 trace 的广播器照常推送，只是不记
async def test_broadcaster_without_trace_still_pushes() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _FakeWriter()
    broadcaster.subscribe(writer, ["run.*"])  # type: ignore[arg-type]

    await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))

    assert [line["event"]["type"] for line in writer.written] == ["run.started"]


# 假 writer：记下写入的行；用作广播目标
class _FakeWriter:
    def __init__(self) -> None:
        self.written: list[dict[str, Any]] = []

    def write(self, data: bytes) -> None:
        self.written.append(json.loads(data))

    async def drain(self) -> None: ...

    def get_extra_info(self, name: str, default: Any = None) -> Any:
        return ("127.0.0.1", 5000) if name == "peername" else default

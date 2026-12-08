import asyncio
import re
from datetime import UTC, datetime
from typing import Any

import pytest

import shiwarcode
from shiwarcode.cli.commands.ping import cmd_ping
from shiwarcode.core.bus.commands import PongResult
from shiwarcode.core.config import Settings
from shiwarcode.core.transport.socket_server import SocketServer

pytestmark = pytest.mark.usefixtures("isolated_env")


# 启动一个只注册 core.ping 的 server，返回 (server, port)
async def start_ping_server(handler: Any) -> tuple[SocketServer, int]:
    server = SocketServer("127.0.0.1", 0)
    server.register("core.ping", handler)
    _host, port = (await server.start()).rsplit(":", 1)
    return server, int(port)


async def test_ping_prints_pong(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[dict[str, Any]] = []

    async def handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> PongResult:
        seen.append(params)
        return PongResult(
            server_version="0.1.0",
            uptime_ms=42,
            received_at=datetime(2026, 1, 1, tzinfo=UTC),
        )

    server, port = await start_ping_server(handler)
    try:
        await asyncio.to_thread(cmd_ping, Settings(host="127.0.0.1", port=port))
    finally:
        await server.stop()

    assert seen == [{"type": "core.ping", "client": f"cli/{shiwarcode.__version__}"}]
    out = capsys.readouterr().out.strip()
    assert re.fullmatch(r"pong server=0\.1\.0 uptime=42ms latency=\d+ms", out)


async def test_ping_prints_error_response(capsys: pytest.CaptureFixture[str]) -> None:
    async def handler(params: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        raise RuntimeError("boom")

    server, port = await start_ping_server(handler)
    try:
        with pytest.raises(SystemExit) as excinfo:
            await asyncio.to_thread(cmd_ping, Settings(host="127.0.0.1", port=port))
    finally:
        await server.stop()

    assert excinfo.value.code == 1
    assert capsys.readouterr().err.strip() == "error: -32603 Internal error"


def test_ping_reports_core_not_running(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def refuse(*args: Any, **kwargs: Any) -> None:
        raise ConnectionRefusedError

    monkeypatch.setattr(asyncio, "open_connection", refuse)  # 真实连接被拒绝要等 ~2s，这里直接桩掉
    with pytest.raises(SystemExit) as excinfo:
        cmd_ping(Settings(host="127.0.0.1", port=1))

    assert excinfo.value.code == 1
    assert capsys.readouterr().err.strip() == "error: core not running (127.0.0.1:1)"

import asyncio
import json
from datetime import datetime
from typing import Any

import pytest

import shiwarcode
from shiwarcode.cli.commands.ping import cmd_ping
from shiwarcode.core.bus.envelope import METHOD_NOT_FOUND, PARSE_ERROR
from shiwarcode.core.config import Settings

pytestmark = pytest.mark.usefixtures("isolated_env")

_PING = (
    b'{"jsonrpc": "2.0", "id": "test-1", "method": "core.ping", "params": {"client": "test/0.1.0"}}'
)


# 向 daemon 发一行请求，返回解析后的响应
async def request(host: str, port: int, line: bytes) -> dict[str, Any]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(line + b"\n")
        await writer.drain()
        raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
    finally:
        writer.close()
        await writer.wait_closed()
    return json.loads(raw)


async def test_ping_returns_pong(daemon: tuple[str, int]) -> None:
    host, port = daemon
    resp = await request(host, port, _PING)
    assert resp["jsonrpc"] == "2.0"
    assert resp["id"] == "test-1"
    assert resp["result"]["server_version"] == shiwarcode.__version__
    assert resp["result"]["uptime_ms"] >= 0
    assert datetime.fromisoformat(resp["result"]["received_at"]).tzinfo is not None


async def test_unknown_method_returns_error(daemon: tuple[str, int]) -> None:
    host, port = daemon
    resp = await request(
        host,
        port,
        b'{"jsonrpc": "2.0", "id": "test-2", "method": "core.nonexistent", "params": {}}',
    )
    assert resp["error"]["code"] == METHOD_NOT_FOUND


async def test_invalid_json_returns_error(daemon: tuple[str, int]) -> None:
    host, port = daemon
    resp = await request(host, port, b"not valid json")
    assert resp["error"]["code"] == PARSE_ERROR


async def test_cli_ping_against_daemon(
    daemon: tuple[str, int], capsys: pytest.CaptureFixture[str]
) -> None:
    host, port = daemon
    await asyncio.to_thread(cmd_ping, Settings(host=host, port=port))
    out = capsys.readouterr().out.strip()
    assert out.startswith(f"pong server={shiwarcode.__version__} uptime=")
    assert out.endswith("ms")

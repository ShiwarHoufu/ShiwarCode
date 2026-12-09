import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.bus.envelope import SESSION_BUSY, SESSION_CLOSED, SESSION_NOT_FOUND
from tests.conftest import BlockingProvider, MockProvider, end_turn, running_core_app

pytestmark = pytest.mark.usefixtures("isolated_env")


# 发一条 JSON-RPC 请求并读回响应
async def _send_recv(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    method: str,
    params: dict[str, Any],
    req_id: str = "1",
    timeout: float = 10.0,
) -> dict[str, Any]:
    req = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
    writer.write((json.dumps(req) + "\n").encode())
    await writer.drain()
    line = await asyncio.wait_for(reader.readline(), timeout=timeout)
    return json.loads(line)


# 开一条独立连接发一次请求，返回响应
async def _call(
    host: str, port: int, method: str, params: dict[str, Any]
) -> dict[str, Any]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        return await _send_recv(reader, writer, method, params)
    finally:
        writer.close()
        await writer.wait_closed()


# 读取 sessions/<sid>/meta.json
def _meta(tmp_path: Path, sid: str) -> dict[str, Any]:
    return json.loads((tmp_path / "sessions" / sid / "meta.json").read_text(encoding="utf-8"))


# create / get_history / close 三个命令走真实 daemon，不触发 LLM
async def test_session_create_history_close_over_ipc(
    daemon: tuple[str, int],
) -> None:
    host, port = daemon
    reader, writer = await asyncio.open_connection(host, port)
    try:
        created = await _send_recv(
            reader,
            writer,
            "session.create",
            {"type": "session.create", "mode": "chat", "title": "ipc test"},
            req_id="create",
        )
        assert "result" in created, created
        sid = created["result"]["session_id"]
        assert created["result"]["status"] == "active"

        history = await _send_recv(
            reader,
            writer,
            "session.get_history",
            {"type": "session.get_history", "session_id": sid},
            req_id="history",
        )
        assert history["result"]["messages"] == []

        closed = await _send_recv(
            reader,
            writer,
            "session.close",
            {"type": "session.close", "session_id": sid},
            req_id="close",
        )
        assert closed["result"]["status"] == "closed"
    finally:
        writer.close()
        await writer.wait_closed()


# 一轮 chat：send_message 阻塞到 run 结束，thread / meta / waiting 状态都已落盘
async def test_chat_turn_over_ipc(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider([end_turn("hi there")])
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        created = await _call(host, port, "session.create", {"type": "session.create"})
        sid = created["result"]["session_id"]

        response = await _call(
            host,
            port,
            "session.send_message",
            {"type": "session.send_message", "session_id": sid, "content": "hello"},
        )
        assert "result" in response, response
        run_id = response["result"]["run_id"]

        history = await _call(
            host,
            port,
            "session.get_history",
            {"type": "session.get_history", "session_id": sid},
        )

    assert history["result"]["messages"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "hi there"}]},
    ]
    meta = _meta(tmp_path, sid)
    assert meta["status"] == "waiting_for_input"
    assert meta["run_ids"] == [run_id]
    assert meta["title"] == "hello"


# 未知 / 已关闭的 session 返回结构化错误码
async def test_session_error_codes_over_ipc(free_port: int) -> None:
    provider = MockProvider([end_turn()])
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        missing = await _call(
            host, port, "session.get_history", {"session_id": "sess-missing"}
        )
        assert missing["error"]["code"] == SESSION_NOT_FOUND

        created = await _call(host, port, "session.create", {"type": "session.create"})
        sid = created["result"]["session_id"]
        await _call(host, port, "session.close", {"session_id": sid})

        closed = await _call(
            host,
            port,
            "session.send_message",
            {"session_id": sid, "content": "again"},
        )
        assert closed["error"]["code"] == SESSION_CLOSED


# 同一 session 的 run 还没结束：第二条消息被 SESSION_BUSY 拒绝
async def test_second_message_is_busy_while_chat_running(free_port: int) -> None:
    provider = BlockingProvider()
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        created = await _call(host, port, "session.create", {"type": "session.create"})
        sid = created["result"]["session_id"]

        first = asyncio.create_task(
            _call(
                host,
                port,
                "session.send_message",
                {"session_id": sid, "content": "first"},
            )
        )
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)

        second = await _call(
            host,
            port,
            "session.send_message",
            {"session_id": sid, "content": "second"},
        )
        assert second["error"]["code"] == SESSION_BUSY

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

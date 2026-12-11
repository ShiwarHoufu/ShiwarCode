import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.bus.envelope import COMPACTION_FAILED, SESSION_NOT_FOUND
from shiwarcode.core.llm.types import LlmResponse
from tests.conftest import MockProvider, end_turn, running_core_app

pytestmark = pytest.mark.usefixtures("isolated_env")


# 开一条连接发一次 JSON-RPC 请求，读完响应就关闭
async def _call(
    host: str, port: int, method: str, params: dict[str, Any]
) -> dict[str, Any]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        req = {"jsonrpc": "2.0", "id": "1", "method": method, "params": params}
        writer.write((json.dumps(req) + "\n").encode())
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout=10.0)
        return json.loads(line)
    finally:
        writer.close()
        await writer.wait_closed()


# 手动压缩落盘；下一轮 send_message 从摘要开始，而不是旧完整历史
async def test_manual_compact_persists_and_next_turn_starts_from_summary(
    free_port: int, tmp_path: Path
) -> None:
    provider = MockProvider(
        [
            end_turn("first answer"),
            LlmResponse(stop_reason="end_turn", text="SUMMARY"),
            end_turn("second answer"),
        ]
    )

    async with running_core_app(provider, port=free_port) as (_app, host, port):
        created = await _call(host, port, "session.create", {"type": "session.create"})
        sid = created["result"]["session_id"]

        first = await _call(
            host,
            port,
            "session.send_message",
            {"type": "session.send_message", "session_id": sid, "content": "first"},
        )
        assert "result" in first, first

        compacted = await _call(
            host,
            port,
            "session.compact",
            {"type": "session.compact", "session_id": sid, "focus": "timeline"},
        )
        assert "result" in compacted, compacted
        assert compacted["result"]["summary_tokens"] >= 0
        assert compacted["result"]["saved_tokens"] >= 0

        history = await _call(
            host,
            port,
            "session.get_history",
            {"type": "session.get_history", "session_id": sid},
        )
        assert history["result"]["messages"] == [
            {"role": "user", "content": "SUMMARY"},
            {
                "role": "assistant",
                "content": "Understood, I'll continue from this summary.",
            },
        ]

        second = await _call(
            host,
            port,
            "session.send_message",
            {"type": "session.send_message", "session_id": sid, "content": "second"},
        )
        assert "result" in second, second

    session_dir = tmp_path / "sessions" / sid
    assert list(session_dir.glob("thread_*.jsonl.bak"))
    assert list(session_dir.glob("summary_*.md"))

    # calls: 0=第一轮, 1=压缩请求, 2=第二轮
    assert len(provider.calls) == 3
    assert "timeline" in provider.calls[1][0]["content"]
    assert "first answer" in provider.calls[1][0]["content"]
    assert provider.calls[2][0] == {"role": "user", "content": "SUMMARY"}
    assert provider.calls[2][-1] == {"role": "user", "content": "second"}


# 未知 session / 空 session 的错误码
async def test_compact_error_codes_over_ipc(free_port: int) -> None:
    provider = MockProvider([end_turn()])
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        missing = await _call(
            host,
            port,
            "session.compact",
            {"type": "session.compact", "session_id": "sess-missing"},
        )
        assert missing["error"]["code"] == SESSION_NOT_FOUND

        created = await _call(host, port, "session.create", {"type": "session.create"})
        sid = created["result"]["session_id"]
        empty = await _call(
            host,
            port,
            "session.compact",
            {"type": "session.compact", "session_id": sid},
        )
        assert empty["error"]["code"] == COMPACTION_FAILED

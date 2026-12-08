import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.bus.envelope import INVALID_PARAMS
from tests.conftest import MockProvider, end_turn, running_core_app

pytestmark = pytest.mark.usefixtures("isolated_env")


# 极简测试客户端：发 JSON-RPC 请求，把推送事件和响应分开收集
class _Client:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._seq = 0
        self.events: list[dict[str, Any]] = []  # 收到的所有推送里的 event

    @classmethod
    async def connect(cls, host: str, port: int) -> "_Client":
        reader, writer = await asyncio.open_connection(host, port)
        return cls(reader, writer)

    async def close(self) -> None:
        self._writer.close()
        await self._writer.wait_closed()

    # 发一条请求，读到它的响应为止；途中的推送事件先记进 self.events
    async def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._seq += 1
        req = {"jsonrpc": "2.0", "id": f"t-{self._seq}", "method": method, "params": params}
        self._writer.write(json.dumps(req).encode() + b"\n")
        await self._writer.drain()
        while True:
            msg = await self._read()
            if "jsonrpc" in msg:
                return msg
            self.events.append(msg["event"])

    # 读到一条 type 命中的推送为止，返回这次读到的所有事件
    async def read_until(self, event_type: str) -> list[dict[str, Any]]:
        start = len(self.events)
        while True:
            msg = await self._read()
            self.events.append(msg["event"])
            if msg["event"]["type"] == event_type:
                return self.events[start:]

    async def _read(self) -> dict[str, Any]:
        line = await asyncio.wait_for(self._reader.readline(), timeout=5.0)
        assert line, "connection closed by core"
        return json.loads(line)


def _subscribe(topics: list[str], replay_from_run: str | None = None) -> dict[str, Any]:
    return {"type": "event.subscribe", "topics": topics, "replay_from_run": replay_from_run}


# 跑完一次 run，返回 run_id
async def _run_once(host: str, port: int) -> str:
    client = await _Client.connect(host, port)
    try:
        await client.request("event.subscribe", _subscribe(["run.finished"]))
        resp = await client.request("agent.run", {"type": "agent.run", "goal": "hello"})
        await client.read_until("run.finished")
        return str(resp["result"]["run_id"])
    finally:
        await client.close()


# 读取 runs/<run_id>/events.jsonl 里的每一行
def _logged(tmp_path: Path, run_id: str) -> list[dict[str, Any]]:
    lines = (tmp_path / "runs" / run_id / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


async def test_subscriber_receives_live_events(free_port: int) -> None:
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (_app, host, port):
        client = await _Client.connect(host, port)
        try:
            resp = await client.request("event.subscribe", _subscribe(["run.*", "step.*"]))
            assert resp["result"]["subscription_id"].startswith("sub-")
            assert resp["result"]["replayed_count"] == 0

            run = await client.request("agent.run", {"type": "agent.run", "goal": "hello"})
            run_id = run["result"]["run_id"]
            events = await client.read_until("run.finished")

            assert [e["type"] for e in events] == [
                "run.started",
                "step.started",
                "step.finished",
                "run.finished",
            ]
            assert all(e["run_id"] == run_id for e in events)
        finally:
            await client.close()


async def test_only_matching_topics_are_pushed(free_port: int) -> None:
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (_app, host, port):
        client = await _Client.connect(host, port)
        try:
            await client.request("event.subscribe", _subscribe(["run.finished"]))
            await client.request("agent.run", {"type": "agent.run", "goal": "hello"})
            assert [e["type"] for e in await client.read_until("run.finished")] == ["run.finished"]
        finally:
            await client.close()


async def test_two_clients_both_receive_the_run(free_port: int) -> None:
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (_app, host, port):
        first = await _Client.connect(host, port)
        second = await _Client.connect(host, port)
        try:
            await first.request("event.subscribe", _subscribe(["run.*"]))
            await second.request("event.subscribe", _subscribe(["run.*"]))

            run = await first.request("agent.run", {"type": "agent.run", "goal": "hello"})
            run_id = run["result"]["run_id"]

            for client in (first, second):
                events = await client.read_until("run.finished")
                assert [e["type"] for e in events] == ["run.started", "run.finished"]
                assert all(e["run_id"] == run_id for e in events)
        finally:
            await first.close()
            await second.close()


async def test_replay_from_run_returns_history(free_port: int, tmp_path: Path) -> None:
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (_app, host, port):
        run_id = await _run_once(host, port)
        logged = _logged(tmp_path, run_id)

        client = await _Client.connect(host, port)
        try:
            resp = await client.request(
                "event.subscribe", _subscribe(["run.*", "step.*"], replay_from_run=run_id)
            )
            assert resp["result"]["replayed_count"] == len(logged) == 4
            # 回放的事件行先于响应到达，内容与 events.jsonl 完全一致
            assert client.events == logged
        finally:
            await client.close()


async def test_replay_respects_topics(free_port: int) -> None:
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (_app, host, port):
        run_id = await _run_once(host, port)

        client = await _Client.connect(host, port)
        try:
            resp = await client.request(
                "event.subscribe", _subscribe(["run.*"], replay_from_run=run_id)
            )
            assert resp["result"]["replayed_count"] == 2
            assert [e["type"] for e in client.events] == ["run.started", "run.finished"]
        finally:
            await client.close()


async def test_replay_of_unknown_run_is_empty(free_port: int) -> None:
    async with running_core_app(MockProvider([]), port=free_port) as (_app, host, port):
        client = await _Client.connect(host, port)
        try:
            resp = await client.request(
                "event.subscribe", _subscribe(["run.*"], replay_from_run="does-not-exist")
            )
            assert resp["result"]["replayed_count"] == 0
            assert client.events == []
        finally:
            await client.close()


async def test_replay_skips_malformed_lines(free_port: int, tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "manual"
    run_dir.mkdir(parents=True)
    (run_dir / "events.jsonl").write_text(
        '{"type": "step.started", "run_id": "manual", "step": 1, "ts": "2026-01-01T00:00:00Z"}\n'
        "not json\n"
        "[1, 2]\n"
        '{"type": "llm.token", "run_id": "manual", "token": "x", "ts": "2026-01-01T00:00:00Z"}\n',
        encoding="utf-8",
    )
    async with running_core_app(MockProvider([]), port=free_port) as (_app, host, port):
        client = await _Client.connect(host, port)
        try:
            resp = await client.request(
                "event.subscribe", _subscribe(["step.*"], replay_from_run="manual")
            )
            assert resp["result"]["replayed_count"] == 1
            assert [e["type"] for e in client.events] == ["step.started"]
        finally:
            await client.close()


async def test_subscribe_rejects_empty_topics(free_port: int) -> None:
    async with running_core_app(MockProvider([]), port=free_port) as (_app, host, port):
        client = await _Client.connect(host, port)
        try:
            resp = await client.request("event.subscribe", _subscribe([]))
            assert resp["error"]["code"] == INVALID_PARAMS
        finally:
            await client.close()

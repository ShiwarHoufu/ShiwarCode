import asyncio
import json
from typing import Any

import pytest

from shiwarcode.core.bus.events import (
    RunStartedEvent,
    StepStartedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.core.transport import ipc_broadcaster as broadcaster_module
from shiwarcode.core.transport.ipc_broadcaster import IpcEventBroadcaster, matches_topic

_TOOL = {"run_id": "r1", "tool_use_id": "t1", "tool_name": "read_file"}


# 记录写入行的假 writer；fail=True 时 drain 抛错模拟死连接，hang=True 时 drain 永不返回
class _FakeWriter:
    def __init__(self, *, fail: bool = False, hang: bool = False) -> None:
        self.written: list[dict[str, Any]] = []
        self._fail = fail
        self._hang = hang

    def write(self, data: bytes) -> None:
        self.written.append(json.loads(data))

    async def drain(self) -> None:
        if self._fail:
            raise ConnectionResetError("reset by peer")
        if self._hang:
            await asyncio.sleep(3600)


# 返回某个 writer 收到的所有推送里 event 的 type
def _types(writer: _FakeWriter) -> list[str]:
    return [line["event"]["type"] for line in writer.written]


@pytest.mark.parametrize(
    "event_type,topics,expected",
    [
        ("llm.token", ["llm.token"], True),  # 精确匹配
        ("run.started", ["run.*"], True),  # glob
        ("run.finished", ["step.*", "run.*"], True),  # 命中列表里任意一个
        ("step.started", ["run.*", "tool.*"], False),
        ("run", ["run.*"], False),  # "." 是普通字符，不是通配
        ("run.started", [], False),
        ("anything", ["*"], True),
    ],
)
def test_matches_topic(event_type: str, topics: list[str], expected: bool) -> None:
    assert matches_topic(event_type, topics) is expected


async def test_handle_pushes_event_envelope() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _FakeWriter()
    broadcaster.subscribe(writer, ["run.*"])

    await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))

    assert len(writer.written) == 1
    line = writer.written[0]
    assert line["kind"] == "event"
    assert "jsonrpc" not in line  # 推送不是 JSON-RPC 响应
    assert line["event"]["type"] == "run.started"
    assert line["event"]["run_id"] == "r1"
    assert line["event"]["goal"] == "g"
    assert isinstance(line["event"]["ts"], str)  # mode="json"：datetime 已经变成字符串


async def test_handle_only_pushes_matching_topics() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _FakeWriter()
    broadcaster.subscribe(writer, ["tool.*", "llm.token"])

    await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))
    await broadcaster.handle(StepStartedEvent(run_id="r1", step=1))
    assert writer.written == []

    await broadcaster.handle(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
    assert _types(writer) == ["tool.call_started"]


async def test_handle_fans_out_to_every_subscriber() -> None:
    broadcaster = IpcEventBroadcaster()
    first, second, third = _FakeWriter(), _FakeWriter(), _FakeWriter()
    broadcaster.subscribe(first, ["run.*"])
    broadcaster.subscribe(second, ["run.*", "step.*"])
    broadcaster.subscribe(third, ["step.*"])

    await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))

    assert _types(first) == ["run.started"]
    assert _types(second) == ["run.started"]
    assert third.written == []


async def test_handle_drops_dead_connection_and_keeps_the_others() -> None:
    broadcaster = IpcEventBroadcaster()
    alive, dead = _FakeWriter(), _FakeWriter(fail=True)
    broadcaster.subscribe(alive, ["run.*"])
    broadcaster.subscribe(dead, ["run.*"])

    await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))
    await broadcaster.handle(RunStartedEvent(run_id="r2", goal="g"))

    assert _types(alive) == ["run.started", "run.started"]
    # 第一次是 write 成功、drain 才失败；摘掉订阅后第二次事件不再写给它
    assert _types(dead) == ["run.started"]


async def test_handle_drops_connection_that_stops_draining(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(broadcaster_module, "_DRAIN_TIMEOUT", 0.05)
    broadcaster = IpcEventBroadcaster()
    stuck = _FakeWriter(hang=True)
    broadcaster.subscribe(stuck, ["run.*"])

    await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))
    await broadcaster.handle(RunStartedEvent(run_id="r2", goal="g"))

    assert _types(stuck) == ["run.started"]  # 第一次超时后就被摘掉，第二次不再写


async def test_unsubscribe_removes_only_that_connection() -> None:
    broadcaster = IpcEventBroadcaster()
    first, second = _FakeWriter(), _FakeWriter()
    broadcaster.subscribe(first, ["run.*"])
    broadcaster.subscribe(second, ["run.*"])

    broadcaster.unsubscribe(first)
    broadcaster.unsubscribe(_FakeWriter())  # 没订阅过的连接：静默忽略
    await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))

    assert first.written == []
    assert _types(second) == ["run.started"]


async def test_unsubscribe_removes_every_subscription_of_a_connection() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _FakeWriter()
    broadcaster.subscribe(writer, ["run.*"])
    broadcaster.subscribe(writer, ["step.*"])

    await broadcaster.handle(RunStartedEvent(run_id="r1", goal="g"))
    assert _types(writer) == ["run.started"]

    broadcaster.unsubscribe(writer)
    await broadcaster.handle(StepStartedEvent(run_id="r1", step=1))
    assert _types(writer) == ["run.started"]


async def test_subscribe_returns_distinct_subscription_ids() -> None:
    broadcaster = IpcEventBroadcaster()
    writer = _FakeWriter()
    first = broadcaster.subscribe(writer, ["run.*"])
    second = broadcaster.subscribe(writer, ["step.*"])
    assert first != second
    assert first.startswith("sub-") and second.startswith("sub-")

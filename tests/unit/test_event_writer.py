import json
import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.writer import EventWriter


class _Ping(BaseModel):
    n: int


class _Unserializable(BaseModel):
    x: object


# 把 JSONL 文件解析成字典列表
def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_writes_one_json_line_per_event(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "r1" / "events.jsonl"  # 父目录还不存在
    async with EventWriter(path) as writer:
        await writer.handle(_Ping(n=1))
        await writer.handle(_Ping(n=2))
    assert _lines(path) == [{"n": 1}, {"n": 2}]


async def test_appends_to_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"n": 0}\n', encoding="utf-8")
    async with EventWriter(path) as writer:
        await writer.handle(_Ping(n=1))
    assert _lines(path) == [{"n": 0}, {"n": 1}]


async def test_flushes_each_line_before_close(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    async with EventWriter(path) as writer:
        await writer.handle(_Ping(n=1))
        assert _lines(path) == [{"n": 1}]  # 还没退出 with，内容就已经落盘


async def test_handle_without_open_is_silent(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    await EventWriter(path).handle(_Ping(n=1))
    assert not path.exists()


async def test_write_failure_does_not_raise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "events.jsonl"
    async with EventWriter(path) as writer:
        with caplog.at_level(logging.ERROR, logger="shiwarcode.core.bus.writer"):
            await writer.handle(_Unserializable(x=object()))
    assert "failed to write event" in caplog.text
    assert _lines(path) == []


async def test_subscribe_registers_handle_on_bus(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    bus = EventBus()
    async with EventWriter(path) as writer:
        writer.subscribe(bus)
        await bus.publish(_Ping(n=1))
    assert _lines(path) == [{"n": 1}]

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from shiwarcode.core.trace.record import TraceRecord
from shiwarcode.core.trace.writer import TraceWriter


def _record(kind: str = "command") -> TraceRecord:
    return TraceRecord(
        ts=datetime(2026, 12, 8, 10, 15, 0, tzinfo=UTC),
        direction="CLIENT→CORE",
        layer="ipc",
        kind=kind,
        data={"method": "core.ping"},
    )


def _lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# emit 后 stop：队列里的记录全部写进文件
async def test_writes_every_emitted_record(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    writer = TraceWriter(path)
    await writer.start()
    writer.emit(_record("command"))
    writer.emit(_record("response"))
    await writer.stop()

    assert [line["kind"] for line in _lines(path)] == ["command", "response"]


# 父目录不存在时自动创建
async def test_creates_missing_directories(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "trace.jsonl"
    writer = TraceWriter(path)
    await writer.start()
    writer.emit(_record())
    await writer.stop()

    assert path.is_file()


# 追加写：已有的内容不会被覆盖
async def test_appends_to_an_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text('{"old": true}\n', encoding="utf-8")

    writer = TraceWriter(path)
    await writer.start()
    writer.emit(_record())
    await writer.stop()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"old": true}'
    assert json.loads(lines[1])["kind"] == "command"


# 写出去的行能按 TraceRecord 原样读回来
async def test_written_lines_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    record = _record()
    writer = TraceWriter(path)
    await writer.start()
    writer.emit(record)
    await writer.stop()

    first = path.read_text(encoding="utf-8").splitlines()[0]
    assert TraceRecord.model_validate_json(first) == record


# 没有 emit 任何记录时 stop 也能正常返回
async def test_stop_without_records(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    writer = TraceWriter(path)
    await writer.start()
    await writer.stop()
    assert path.exists()
    assert path.read_text(encoding="utf-8") == ""


# 每写一条都 flush：stop 之前文件里已经有内容，进程崩了也留得下
async def test_each_record_is_flushed_immediately(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    writer = TraceWriter(path)
    await writer.start()
    writer.emit(_record())
    # 让出事件循环，等 drain task 把这条写完
    for _ in range(100):
        if path.read_text(encoding="utf-8"):
            break
        await asyncio.sleep(0.01)
    assert _lines(path) == [_record().model_dump(mode="json")]

    await writer.stop()  # 收尾，避免泄漏 task


# 大量记录：一条不少、顺序不乱
async def test_many_records_keep_their_order(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    writer = TraceWriter(path)
    await writer.start()
    for i in range(500):
        writer.emit(_record(f"kind-{i}"))
    await writer.stop()

    assert [line["kind"] for line in _lines(path)] == [f"kind-{i}" for i in range(500)]

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.cli.commands.trace import _summarize, cmd_trace
from shiwarcode.core.config import Settings
from shiwarcode.core.trace.record import TraceRecord

pytestmark = pytest.mark.usefixtures("isolated_env")

_TS = datetime(2026, 12, 8, 10, 15, 0, 123456, tzinfo=UTC)


# 写一个 trace 文件，返回指向它的配置
def _config(tmp_path: Path, *records: TraceRecord) -> Settings:
    path = tmp_path / "trace.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8")
    return Settings(trace_file=str(path))


def _command(run_id: str | None = None, goal: str = "g") -> TraceRecord:
    return TraceRecord(
        ts=_TS,
        direction="CLIENT→CORE",
        layer="ipc",
        kind="command",
        run_id=run_id,
        data={"method": "agent.run", "id": "1", "params": {"goal": goal}},
    )


def _event(run_id: str = "r1") -> TraceRecord:
    return TraceRecord(
        ts=_TS,
        direction="CORE",
        layer="event",
        kind="event",
        run_id=run_id,
        data={"type": "run.started", "run_id": run_id, "goal": "g"},
    )


def _out(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return [line for line in capsys.readouterr().out.splitlines() if line]


# 文件不存在：提示并退出码 1
def test_missing_file_exits_with_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = Settings(trace_file=str(tmp_path / "nope.jsonl"))
    with pytest.raises(SystemExit) as excinfo:
        cmd_trace(None, config)
    assert excinfo.value.code == 1
    assert "trace file not found" in capsys.readouterr().err


# 默认输出彩色摘要：时间（按本机时区）、方向、类别、run / step、要点
def test_prints_a_formatted_line_per_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cmd_trace(None, _config(tmp_path, _command(run_id="r1")))
    (line,) = _out(capsys)

    # 记录里是 UTC，显示时转成本机时区；期望值也按本机时区算，测试不依赖跑在哪台机器
    local = _TS.astimezone().strftime("%H:%M:%S.%f")[:-3]
    assert line.startswith(local)
    assert "CLIENT→CORE" in line
    assert "command" in line
    assert "run=r1" in line
    assert 'method=agent.run  goal="g"' in line


# --raw 原样输出 NDJSON
def test_raw_outputs_the_original_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _event()
    cmd_trace(None, _config(tmp_path, record), raw=True)
    (line,) = _out(capsys)
    assert json.loads(line) == record.model_dump(mode="json")


# 按 run_id 过滤
def test_filters_by_run_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _config(tmp_path, _command(run_id="r1"), _event("r1"), _event("r2"))
    cmd_trace("r2", config)
    lines = _out(capsys)
    assert len(lines) == 1
    assert "run=r2" in lines[0]


# 按 layer / direction 过滤，可以叠加
def test_filters_by_layer_and_direction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path, _command(run_id="r1"), _event("r1"))

    cmd_trace(None, config, layer="event")
    assert all("event" in line for line in _out(capsys))

    cmd_trace(None, config, direction="CLIENT→CORE")
    lines = _out(capsys)
    assert len(lines) == 1
    assert "command" in lines[0]


# 坏行（不是 JSON / 字段不对）跳过，不影响其它行
def test_malformed_lines_are_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text(
        "not json\n"
        + json.dumps({"direction": "SIDEWAYS", "layer": "ipc", "kind": "x", "data": {}})
        + "\n"
        + _event().model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    cmd_trace(None, Settings(trace_file=str(path)))
    lines = _out(capsys)
    assert len(lines) == 1
    assert "run=r1" in lines[0]


# 空文件：什么都不输出，不报错
def test_empty_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text("", encoding="utf-8")
    cmd_trace(None, Settings(trace_file=str(path)))
    assert _out(capsys) == []


# ---- 摘要 ----


def _record(kind: str, **data: Any) -> TraceRecord:
    return TraceRecord(
        ts=_TS, direction="CORE→CLIENT", layer="ipc", kind=kind, data=dict(data)
    )


def test_summarize_command() -> None:
    assert _summarize(_command()) == 'method=agent.run  goal="g"'


def test_summarize_response() -> None:
    assert _summarize(_record("response", result={"run_id": "20261208-101500-abc123"})) == (
        "run_id=20261208"
    )


def test_summarize_error() -> None:
    record = _record("error", error={"code": -32601, "message": "Method not found"})
    assert _summarize(record) == "code=-32601  Method not found"


def test_summarize_push() -> None:
    record = _record("push", event_type="run.started", sub_id="sub-abcd1234")
    assert _summarize(record) == "event=run.started  sub=sub-abcd1234"


def test_summarize_event() -> None:
    assert _summarize(_event()) == "type=run.started"


def test_summarize_api_call_with_payload() -> None:
    record = _record("api_call", messages=[{}, {}], tool_schemas=[{}])
    assert _summarize(record) == "msgs=2  tools=1"


def test_summarize_api_call_without_payload() -> None:
    record = _record("api_call", message_count=5, tool_count=8)
    assert _summarize(record) == "msgs=5  tools=8"


def test_summarize_api_response() -> None:
    record = _record(
        "api_response",
        stop_reason="tool_use",
        usage={"output_tokens": 57},
        latency_ms=1203,
    )
    assert _summarize(record) == "stop=tool_use  latency=1203ms  out_tokens=57"


def test_summarize_unknown_kind_falls_back_to_data() -> None:
    assert _summarize(_record("custom", foo="bar")) == "{'foo': 'bar'}"

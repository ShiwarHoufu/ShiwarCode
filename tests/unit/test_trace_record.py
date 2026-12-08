import json
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from shiwarcode.core.trace.record import TraceRecord


def _record(**overrides: object) -> TraceRecord:
    fields: dict[str, object] = {
        "direction": "CORE→LLM",
        "layer": "llm",
        "kind": "api_call",
        "data": {"message_count": 3},
    }
    fields.update(overrides)
    return TraceRecord(**fields)  # type: ignore[arg-type]


# ts 默认是当前时间；run_id / step / client_id 默认空
def test_defaults() -> None:
    before = datetime.now(UTC)
    record = _record()
    assert record.run_id is None
    assert record.step is None
    assert record.client_id is None
    assert record.ts >= before


# 序列化成一行 JSON：ts 是 ISO 8601 字符串，data 原样保留
def test_serializes_to_json() -> None:
    record = _record(
        ts=datetime(2026, 12, 8, 10, 15, 0, 123456, tzinfo=UTC),
        run_id="r1",
        step=2,
        client_id="127.0.0.1:51234",
    )
    raw = json.loads(record.model_dump_json())
    assert raw == {
        "ts": "2026-12-08T10:15:00.123456Z",
        "direction": "CORE→LLM",
        "layer": "llm",
        "kind": "api_call",
        "run_id": "r1",
        "step": 2,
        "client_id": "127.0.0.1:51234",
        "data": {"message_count": 3},
    }


# JSON 往返后相等
def test_round_trip() -> None:
    record = _record(run_id="r1", step=1)
    assert TraceRecord.model_validate_json(record.model_dump_json()) == record


# 五种方向都接受
@pytest.mark.parametrize(
    "direction",
    ["CLIENT→CORE", "CORE→CLIENT", "CORE", "CORE→LLM", "LLM→CORE"],
)
def test_accepts_every_direction(direction: str) -> None:
    assert _record(direction=direction).direction == direction


# 未知方向被拒
def test_rejects_unknown_direction() -> None:
    with pytest.raises(ValidationError):
        _record(direction="CORE→DISK")


# 三个 layer 都接受，未知的拒绝
@pytest.mark.parametrize("layer", ["ipc", "event", "llm"])
def test_accepts_every_layer(layer: str) -> None:
    assert _record(layer=layer).layer == layer


def test_rejects_unknown_layer() -> None:
    with pytest.raises(ValidationError):
        _record(layer="db")


# kind 是自由字符串：新增一种记录不用改模型
def test_kind_is_a_free_string() -> None:
    assert _record(kind="custom.kind").kind == "custom.kind"


# data 是必填的 dict
def test_data_is_required() -> None:
    with pytest.raises(ValidationError):
        TraceRecord(direction="CORE", layer="event", kind="event")  # type: ignore[call-arg]

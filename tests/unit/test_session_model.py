import re
from typing import Any

import pytest

from shiwarcode.core.session.model import Session, new_session_id

_SESSION_ID = re.compile(r"^sess-\d{8}-\d{6}-[0-9a-f]{6}$")


def _session(**overrides: Any) -> Session:
    fields: dict[str, Any] = {
        "id": "sess-1",
        "mode": "chat",
        "status": "active",
        "title": "hello",
        "created_at": "2026-12-09T10:00:00+00:00",
        "updated_at": "2026-12-09T10:01:00+00:00",
        "run_ids": ["run-1"],
    }
    fields.update(overrides)
    return Session(**fields)


# 会话 ID 的前缀和 run ID 的格式一致，日志里便于区分
def test_new_session_id_format() -> None:
    assert _SESSION_ID.match(new_session_id())


# to_dict 的键就是 meta.json 里的键，值都是 JSON 原生类型
def test_to_dict_uses_the_json_field_names() -> None:
    assert _session().to_dict() == {
        "id": "sess-1",
        "mode": "chat",
        "status": "active",
        "title": "hello",
        "created_at": "2026-12-09T10:00:00+00:00",
        "updated_at": "2026-12-09T10:01:00+00:00",
        "run_ids": ["run-1"],
    }


# to_dict 返回的是副本：改它不会影响 Session 本身
def test_to_dict_copies_run_ids() -> None:
    session = _session()
    session.to_dict()["run_ids"].append("run-2")
    assert session.run_ids == ["run-1"]


# to_dict → from_dict 往返后完全相等
def test_round_trip() -> None:
    session = _session(status="waiting_for_input", mode="one_shot")
    assert Session.from_dict(session.to_dict()) == session


# 可选字段缺失时给默认值
def test_from_dict_fills_in_optional_fields() -> None:
    session = Session.from_dict({"id": "sess-7"})
    assert session == Session(
        id="sess-7",
        mode="chat",
        status="active",
        title="",
        created_at="",
        updated_at="",
        run_ids=[],
    )


# 必填字段缺失
def test_from_dict_requires_id() -> None:
    with pytest.raises(KeyError):
        Session.from_dict({"mode": "chat"})


# 非法的 mode / status 直接拒绝，不让坏状态混进内存索引
def test_from_dict_rejects_invalid_mode_and_status() -> None:
    with pytest.raises(ValueError, match="invalid mode: 'thread'"):
        Session.from_dict({"id": "s", "mode": "thread"})
    with pytest.raises(ValueError, match="invalid status: 'done'"):
        Session.from_dict({"id": "s", "status": "done"})

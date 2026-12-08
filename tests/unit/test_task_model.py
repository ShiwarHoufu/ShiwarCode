from typing import Any

import pytest

from shiwarcode.core.task.model import Task


def _task(**overrides: Any) -> Task:
    fields: dict[str, Any] = {
        "id": 1,
        "subject": "写文档",
        "description": "补充 README",
        "status": "pending",
        "blocked_by": [2],
        "created_at": "2026-12-08T10:00:00+00:00",
        "updated_at": "2026-12-08T10:01:00+00:00",
    }
    fields.update(overrides)
    return Task(**fields)


# to_dict 的键就是 tasks.json 里的键，值都是 JSON 原生类型
def test_to_dict_uses_the_json_field_names() -> None:
    assert _task().to_dict() == {
        "id": 1,
        "subject": "写文档",
        "description": "补充 README",
        "status": "pending",
        "blocked_by": [2],
        "created_at": "2026-12-08T10:00:00+00:00",
        "updated_at": "2026-12-08T10:01:00+00:00",
    }


# to_dict 返回的是副本：改它不会影响 Task 本身
def test_to_dict_copies_blocked_by() -> None:
    task = _task()
    task.to_dict()["blocked_by"].append(3)
    assert task.blocked_by == [2]


# to_dict → from_dict 往返后完全相等
def test_round_trip() -> None:
    task = _task(status="in_progress")
    assert Task.from_dict(task.to_dict()) == task


# 可选字段缺失时给默认值
def test_from_dict_fills_in_optional_fields() -> None:
    task = Task.from_dict({"id": 7, "subject": "s"})
    assert task == Task(
        id=7,
        subject="s",
        description="",
        status="pending",
        blocked_by=[],
        created_at="",
        updated_at="",
    )


# JSON 里数字可能是字符串（模型传参、别的工具写进来的），统一转成 int
def test_from_dict_coerces_ids_to_int() -> None:
    task = Task.from_dict({"id": "3", "subject": "s", "blocked_by": ["1", 2]})
    assert task.id == 3
    assert task.blocked_by == [1, 2]


# 必填字段缺失
def test_from_dict_requires_id_and_subject() -> None:
    with pytest.raises(KeyError):
        Task.from_dict({"subject": "s"})
    with pytest.raises(KeyError):
        Task.from_dict({"id": 1})


# 非法状态直接拒绝，不让它混进任务列表
def test_from_dict_rejects_invalid_status() -> None:
    with pytest.raises(ValueError, match="invalid status: 'done'"):
        Task.from_dict({"id": 1, "subject": "s", "status": "done"})

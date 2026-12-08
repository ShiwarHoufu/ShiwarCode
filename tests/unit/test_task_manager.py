import json
import logging
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.task.manager import TaskManager

_FILE = "tasks.json"


def _manager(tmp_path: Path) -> TaskManager:
    return TaskManager(tmp_path / _FILE)


def _raw(tmp_path: Path) -> Any:
    return json.loads((tmp_path / _FILE).read_text(encoding="utf-8"))


# 创建：ID 从 1 开始，状态 pending，时间戳已填
def test_create_returns_a_pending_task(tmp_path: Path) -> None:
    task = _manager(tmp_path).create("写文档")
    assert task.id == 1
    assert task.subject == "写文档"
    assert task.description == ""
    assert task.status == "pending"
    assert task.blocked_by == []
    assert task.created_at and task.updated_at


# 可选的 description / blocked_by
def test_create_with_description_and_dependency(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    first = manager.create("先做这个")
    second = manager.create("再做这个", "详细说明", [first.id])
    assert second.description == "详细说明"
    assert second.blocked_by == [1]


# ID 递增
def test_ids_increment(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    assert [manager.create(f"t{i}").id for i in range(3)] == [1, 2, 3]


# 任务落盘成一个 JSON 数组；换一个 TaskManager 读同一个文件能接着往下编号
def test_tasks_persist_across_instances(tmp_path: Path) -> None:
    _manager(tmp_path).create("t1")
    _manager(tmp_path).create("t2")

    assert [t["subject"] for t in _raw(tmp_path)] == ["t1", "t2"]
    assert _manager(tmp_path).create("t3").id == 3


# blocked_by 指向不存在的任务：拒绝，且什么都不写
def test_create_rejects_unknown_dependency(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    with pytest.raises(ValueError, match="blocked_by task 9 not found"):
        manager.create("t", blocked_by=[9])
    assert not (tmp_path / _FILE).exists()


# blocked_by 里的重复 ID 去重，顺序不变
def test_create_deduplicates_dependencies(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("dep")
    assert manager.create("t", blocked_by=[1, 1, 1]).blocked_by == [1]


# 读取
def test_get_returns_the_task(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    created = manager.create("t", "desc")
    assert manager.get(created.id) == created


def test_get_unknown_id_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="task 5 not found"):
        _manager(tmp_path).get(5)


# 更新状态
def test_update_status(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    task = manager.create("t")
    updated = manager.update(task.id, status="in_progress")
    assert updated.status == "in_progress"
    assert updated.updated_at >= updated.created_at
    assert manager.get(task.id).status == "in_progress"  # 真的写进文件了


# 三种状态都接受
@pytest.mark.parametrize("status", ["pending", "in_progress", "completed"])
def test_update_accepts_every_valid_status(tmp_path: Path, status: str) -> None:
    manager = _manager(tmp_path)
    task = manager.create("t")
    assert manager.update(task.id, status=status).status == status  # type: ignore[arg-type]


# 非法状态：拒绝，且不写文件
def test_update_rejects_invalid_status(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    task = manager.create("t")
    before = _raw(tmp_path)
    with pytest.raises(ValueError, match="invalid status: 'done'"):
        manager.update(task.id, status="done")  # type: ignore[arg-type]
    assert _raw(tmp_path) == before


def test_update_unknown_id_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="task 5 not found"):
        _manager(tmp_path).update(5, status="completed")


# 完成一个任务：自动把它从其它任务的 blocked_by 里清掉
def test_completing_a_task_clears_the_dependency(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    dep = manager.create("dep")
    blocked = manager.create("blocked", blocked_by=[dep.id])

    manager.update(dep.id, status="completed")

    assert manager.get(blocked.id).blocked_by == []
    assert manager.get(dep.id).status == "completed"


# 依赖被清掉的任务，updated_at 也跟着刷新
def test_clearing_a_dependency_touches_the_other_task(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    dep = manager.create("dep")
    blocked = manager.create("blocked", blocked_by=[dep.id])
    # 直接把文件里的时间改成明显更早的值，避免依赖时钟精度（同一微秒内两次操作会相等）
    old = "2000-01-01T00:00:00+00:00"
    raw = _raw(tmp_path)
    raw[1]["updated_at"] = old
    (tmp_path / _FILE).write_text(json.dumps(raw), encoding="utf-8")

    manager.update(dep.id, status="completed")
    assert manager.get(blocked.id).updated_at != old


# 多个任务都依赖同一个任务：一次全部清掉
def test_completing_clears_every_dependent(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    dep = manager.create("dep")
    a = manager.create("a", blocked_by=[dep.id])
    b = manager.create("b", blocked_by=[dep.id, a.id])

    manager.update(dep.id, status="completed")
    assert manager.get(a.id).blocked_by == []
    assert manager.get(b.id).blocked_by == [a.id]  # 别的依赖不动


# 只有 completed 会清依赖，in_progress / pending 不会
def test_other_statuses_do_not_clear_dependencies(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    dep = manager.create("dep")
    blocked = manager.create("blocked", blocked_by=[dep.id])

    manager.update(dep.id, status="in_progress")
    assert manager.get(blocked.id).blocked_by == [dep.id]


# add_blocked_by：追加、去重、保持顺序
def test_add_blocked_by_appends_without_duplicates(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    a = manager.create("a")
    b = manager.create("b")
    c = manager.create("c", blocked_by=[a.id])

    updated = manager.update(c.id, add_blocked_by=[b.id, a.id])
    assert updated.blocked_by == [a.id, b.id]


def test_add_blocked_by_rejects_unknown_task(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    task = manager.create("t")
    with pytest.raises(ValueError, match="blocked_by task 9 not found"):
        manager.update(task.id, add_blocked_by=[9])


def test_add_blocked_by_rejects_self(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    task = manager.create("t")
    with pytest.raises(ValueError, match="task 1 cannot block itself"):
        manager.update(task.id, add_blocked_by=[task.id])


# 校验失败时不写文件：状态改了也不会落盘
def test_failed_update_writes_nothing(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    task = manager.create("t")
    before = _raw(tmp_path)
    with pytest.raises(ValueError):
        manager.update(task.id, status="in_progress", add_blocked_by=[9])
    assert _raw(tmp_path) == before


# remove_blocked_by：移除指定的依赖
def test_remove_blocked_by(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    a = manager.create("a")
    b = manager.create("b")
    c = manager.create("c", blocked_by=[a.id, b.id])

    updated = manager.update(c.id, remove_blocked_by=[a.id])
    assert updated.blocked_by == [b.id]


# 列表按 ID 升序
def test_list_all_is_sorted_by_id(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    for name in ("a", "b", "c"):
        manager.create(name)
    assert [t.id for t in manager.list_all()] == [1, 2, 3]


# 格式化摘要：三种状态标记 + 依赖提示
def test_format_list(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("待办")
    manager.create("进行中")
    manager.create("已完成")
    manager.update(2, status="in_progress")
    manager.update(3, status="completed")
    manager.create("被挡住", blocked_by=[1, 2])

    assert manager.format_list() == "\n".join(
        [
            "[ ] #1: 待办",
            "[>] #2: 进行中",
            "[x] #3: 已完成",
            "[ ] #4: 被挡住 (blocked by: [1, 2])",
        ]
    )


def test_format_list_without_tasks(tmp_path: Path) -> None:
    assert _manager(tmp_path).format_list() == "No tasks."


# 文件不存在：空列表，不创建文件
def test_missing_file_is_an_empty_task_list(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    assert manager.list_all() == []
    assert manager.format_list() == "No tasks."
    assert not (tmp_path / _FILE).exists()


# 空文件：当空列表
def test_empty_file_is_an_empty_task_list(tmp_path: Path) -> None:
    (tmp_path / _FILE).write_text("  \n", encoding="utf-8")
    assert _manager(tmp_path).list_all() == []


# 坏文件（不是 JSON / 不是数组）：记日志并当空列表，后续写入会覆盖它
@pytest.mark.parametrize("content", ["not json at all", '{"id": 1}', "42"])
def test_corrupt_file_is_treated_as_empty(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str
) -> None:
    (tmp_path / _FILE).write_text(content, encoding="utf-8")
    manager = _manager(tmp_path)
    with caplog.at_level(logging.WARNING):
        assert manager.list_all() == []
    assert any("tasks file" in r.message for r in caplog.records)


# 数组里混进坏条目：只跳过坏的那条，好的照常读出来
def test_malformed_entries_are_skipped(tmp_path: Path) -> None:
    (tmp_path / _FILE).write_text(
        json.dumps(
            [
                {"id": 1, "subject": "good"},
                {"subject": "no id"},
                "not an object",
                {"id": 2, "subject": "bad status", "status": "done"},
            ]
        ),
        encoding="utf-8",
    )
    manager = _manager(tmp_path)
    assert [t.subject for t in manager.list_all()] == ["good"]
    assert manager.create("new").id == 2  # 编号接着最大的已知 ID 往下走


# 原子写入：不留临时文件
def test_save_leaves_no_temporary_file(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("t1")
    manager.update(1, status="completed")
    assert sorted(p.name for p in tmp_path.iterdir()) == [_FILE]


# 文件的父目录不存在时自动创建
def test_save_creates_missing_directories(tmp_path: Path) -> None:
    manager = TaskManager(tmp_path / "run" / "nested" / _FILE)
    manager.create("t")
    assert (tmp_path / "run" / "nested" / _FILE).is_file()

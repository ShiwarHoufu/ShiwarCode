import json
from pathlib import Path
from typing import Any

from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.base import ToolResult
from shiwarcode.core.tools.builtin import (
    TaskCreateTool,
    TaskGetTool,
    TaskListTool,
    TaskUpdateTool,
)


def _manager(tmp_path: Path) -> TaskManager:
    return TaskManager(tmp_path / "tasks.json")


def _task(result_content: str) -> dict[str, Any]:
    task: dict[str, Any] = json.loads(result_content)
    return task


# ---- task_create ----


# 创建任务，返回任务的 JSON
async def test_create_returns_the_task_as_json(tmp_path: Path) -> None:
    result = await TaskCreateTool(_manager(tmp_path)).invoke({"subject": "写文档"})
    assert _task(result.content) == {
        "id": 1,
        "subject": "写文档",
        "description": "",
        "status": "pending",
        "blocked_by": [],
        "created_at": _task(result.content)["created_at"],
        "updated_at": _task(result.content)["updated_at"],
    }


# description / blocked_by 都可传；模型给的 ID 可能是字符串，统一转成整数
async def test_create_with_description_and_string_dependency_ids(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    await TaskCreateTool(manager).invoke({"subject": "先做这个"})
    result = await TaskCreateTool(manager).invoke(
        {"subject": "再做这个", "description": "详细说明", "blocked_by": ["1"]}
    )
    task = _task(result.content)
    assert task["id"] == 2
    assert task["description"] == "详细说明"
    assert task["blocked_by"] == [1]


# 依赖不存在：错误结果，不抛异常
async def test_create_with_unknown_dependency_is_an_error(tmp_path: Path) -> None:
    result = await TaskCreateTool(_manager(tmp_path)).invoke(
        {"subject": "t", "blocked_by": [9]}
    )
    assert result == ToolResult(
        content="blocked_by task 9 not found", is_error=True, error_type="runtime_error"
    )


# blocked_by 不是整数：错误结果
async def test_create_with_non_integer_dependency_is_an_error(tmp_path: Path) -> None:
    result = await TaskCreateTool(_manager(tmp_path)).invoke(
        {"subject": "t", "blocked_by": ["abc"]}
    )
    assert result.is_error
    assert result.error_type == "runtime_error"


# 缺必填参数（invoke_tool 会先拦下来，这里兜底）：错误结果
async def test_create_without_subject_is_an_error(tmp_path: Path) -> None:
    result = await TaskCreateTool(_manager(tmp_path)).invoke({})
    assert result.is_error
    assert result.error_type == "runtime_error"


def test_create_schema() -> None:
    schema = TaskCreateTool(_manager(Path("."))).input_schema
    assert TaskCreateTool.name == "task_create"
    assert schema["required"] == ["subject"]
    assert schema["properties"]["blocked_by"]["items"] == {"type": "integer"}


# ---- task_update ----


# 改状态，返回更新后的任务 JSON
async def test_update_status_returns_the_updated_task(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("t")
    result = await TaskUpdateTool(manager).invoke({"task_id": 1, "status": "in_progress"})
    assert _task(result.content)["status"] == "in_progress"
    assert manager.get(1).status == "in_progress"


# 非法状态：错误结果
async def test_update_with_invalid_status_is_an_error(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("t")
    result = await TaskUpdateTool(manager).invoke({"task_id": 1, "status": "done"})
    assert result == ToolResult(
        content="invalid status: 'done'", is_error=True, error_type="runtime_error"
    )
    assert manager.get(1).status == "pending"


# 任务不存在：错误结果
async def test_update_unknown_task_is_an_error(tmp_path: Path) -> None:
    result = await TaskUpdateTool(_manager(tmp_path)).invoke({"task_id": 9, "status": "completed"})
    assert result == ToolResult(
        content="task 9 not found", is_error=True, error_type="runtime_error"
    )


# task_id 不是整数：错误结果
async def test_update_with_non_integer_task_id_is_an_error(tmp_path: Path) -> None:
    result = await TaskUpdateTool(_manager(tmp_path)).invoke({"task_id": "abc"})
    assert result.is_error


# 标记完成：其它任务对它的依赖被清掉
async def test_update_completed_clears_dependencies(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("dep")
    manager.create("blocked", blocked_by=[1])
    await TaskUpdateTool(manager).invoke({"task_id": "1", "status": "completed"})
    assert manager.get(2).blocked_by == []


# 增删依赖；ID 是字符串也能用
async def test_update_adds_and_removes_dependencies(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    for name in ("a", "b", "c"):
        manager.create(name)

    added = await TaskUpdateTool(manager).invoke({"task_id": 3, "add_blocked_by": ["1", 2]})
    assert _task(added.content)["blocked_by"] == [1, 2]

    removed = await TaskUpdateTool(manager).invoke({"task_id": 3, "remove_blocked_by": [1]})
    assert _task(removed.content)["blocked_by"] == [2]


# 只传 task_id：什么都不改，但也不算错
async def test_update_without_changes_is_a_no_op(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("t")
    result = await TaskUpdateTool(manager).invoke({"task_id": 1})
    assert _task(result.content)["status"] == "pending"


def test_update_schema() -> None:
    schema = TaskUpdateTool(_manager(Path("."))).input_schema
    assert TaskUpdateTool.name == "task_update"
    assert schema["required"] == ["task_id"]
    assert schema["properties"]["status"]["enum"] == ["pending", "in_progress", "completed"]


# ---- task_get ----


# 按 ID 取任务详情
async def test_get_returns_the_task_as_json(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("t", "详细说明")
    result = await TaskGetTool(manager).invoke({"task_id": "1"})
    task = _task(result.content)
    assert task["id"] == 1
    assert task["description"] == "详细说明"


# 任务不存在：错误结果
async def test_get_unknown_task_is_an_error(tmp_path: Path) -> None:
    result = await TaskGetTool(_manager(tmp_path)).invoke({"task_id": 9})
    assert result == ToolResult(
        content="task 9 not found", is_error=True, error_type="runtime_error"
    )


def test_get_schema() -> None:
    schema = TaskGetTool(_manager(Path("."))).input_schema
    assert TaskGetTool.name == "task_get"
    assert schema["required"] == ["task_id"]


# ---- task_list ----


# 没有任务
async def test_list_without_tasks(tmp_path: Path) -> None:
    assert await TaskListTool(_manager(tmp_path)).invoke({}) == ToolResult(content="No tasks.")


# 带状态标记和依赖提示的摘要
async def test_list_returns_the_formatted_summary(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.create("待办")
    manager.create("被挡住", blocked_by=[1])
    manager.update(1, status="in_progress")

    result = await TaskListTool(manager).invoke({})
    assert result.content == "[>] #1: 待办\n[ ] #2: 被挡住 (blocked by: [1])"


def test_list_schema() -> None:
    schema = TaskListTool(_manager(Path("."))).input_schema
    assert TaskListTool.name == "task_list"
    assert schema["required"] == []


# ---- 四个工具共享同一个 TaskManager ----


# 一个工具创建的任务，另一个工具立刻看得到
async def test_tools_share_the_same_manager(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    await TaskCreateTool(manager).invoke({"subject": "t"})
    listed = await TaskListTool(manager).invoke({})
    fetched = await TaskGetTool(manager).invoke({"task_id": 1})
    assert listed.content == "[ ] #1: t"
    assert _task(fetched.content)["subject"] == "t"

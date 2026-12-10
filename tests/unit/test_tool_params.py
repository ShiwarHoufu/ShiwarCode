from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import ToolCallFailedEvent
from shiwarcode.core.llm.types import ToolCallBlock
from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.builtin import (
    BashTool,
    ListDirTool,
    NoteSaveTool,
    ReadFileTool,
    TaskCreateTool,
    TaskGetTool,
    TaskListTool,
    TaskUpdateTool,
    WriteFileTool,
)
from shiwarcode.core.tools.builtin.bash import BashParams
from shiwarcode.core.tools.builtin.list_dir import ListDirParams
from shiwarcode.core.tools.builtin.read_file import ReadFileParams
from shiwarcode.core.tools.builtin.task_create import TaskCreateParams
from shiwarcode.core.tools.builtin.task_get import TaskGetParams
from shiwarcode.core.tools.builtin.task_update import TaskUpdateParams
from shiwarcode.core.tools.invocation import invoke_tool
from shiwarcode.core.tools.registry import ToolRegistry


class _SpyParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    x: int


class _SpyTool(BaseTool):
    name = "spy"
    description = "Records whether invoke was called"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
    }
    params_model = _SpyParams

    def __init__(self) -> None:
        self.calls = 0

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.calls += 1
        return ToolResult(content="ok")


def _call(name: str, params: dict[str, Any]) -> ToolCallBlock:
    return ToolCallBlock(id="t1", name=name, input=params)


def _registry(*tools: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


# 功能：参数模型校验失败时，工具本体不会被执行
# 设计：spy 工具记录调用次数；缺必填字段直接走 schema_error
async def test_invalid_params_are_rejected_before_invoke() -> None:
    tool = _SpyTool()
    bus = EventBus()
    events: list[Any] = []

    async def handle(event: Any) -> None:
        events.append(event)

    bus.subscribe(handle)

    result = await invoke_tool(_registry(tool), _call("spy", {}), bus, "r1")

    assert result.is_error
    assert result.error_type == "schema_error"
    assert tool.calls == 0
    failed = [event for event in events if isinstance(event, ToolCallFailedEvent)]
    assert len(failed) == 1
    assert failed[0].error_type == "schema_error"


# 合法参数照常进入工具执行
async def test_valid_params_reach_invoke() -> None:
    tool = _SpyTool()
    result = await invoke_tool(_registry(tool), _call("spy", {"x": 1}), EventBus(), "r1")
    assert result == ToolResult(content="ok")
    assert tool.calls == 1


# 每个内置工具的必填字段缺失都变成 schema_error
_BUILTIN_CASES: list[tuple[str, Callable[[Path], BaseTool], dict[str, Any]]] = [
    ("bash", lambda p: BashTool(p), {}),
    ("read_file", lambda p: ReadFileTool(p), {}),
    ("write_file", lambda p: WriteFileTool(p), {"path": "a.txt"}),
    ("note_save", lambda p: NoteSaveTool(SessionStore(p), "s1", "r1"), {}),
    ("task_create", lambda p: TaskCreateTool(TaskManager(p / "tasks.json")), {}),
    ("task_update", lambda p: TaskUpdateTool(TaskManager(p / "tasks.json")), {}),
    ("task_get", lambda p: TaskGetTool(TaskManager(p / "tasks.json")), {}),
]


@pytest.mark.parametrize(("tool_name", "build", "params"), _BUILTIN_CASES)
async def test_missing_required_parameter_is_schema_error(
    tool_name: str,
    build: Callable[[Path], BaseTool],
    params: dict[str, Any],
    tmp_path: Path,
) -> None:
    tool = build(tmp_path)
    assert tool.name == tool_name

    result = await invoke_tool(_registry(tool), _call(tool_name, params), EventBus(), "r1")

    assert result.is_error
    assert result.error_type == "schema_error"


# 模型层的边界约束：超范围的值、非法枚举、错误类型都抛 ValidationError
@pytest.mark.parametrize(
    ("model", "params"),
    [
        (BashParams, {"command": "echo hi", "timeout": 0}),
        (BashParams, {"command": "echo hi", "timeout": 121}),
        (ListDirParams, {"max_depth": 0}),
        (ListDirParams, {"max_depth": 5}),
        (TaskUpdateParams, {"task_id": 1, "status": "done"}),
        (TaskUpdateParams, {"task_id": "abc"}),
        (TaskCreateParams, {"subject": "x", "blocked_by": ["abc"]}),
        (TaskGetParams, {}),
        (ReadFileParams, {}),
    ],
)
def test_params_model_rejects_invalid_values(
    model: type[BaseModel], params: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(params)


# pydantic 的 lax 模式继续接受字符串数字，和原来的 int(str(x)) 行为一致
def test_string_numbers_are_coerced() -> None:
    assert BashParams.model_validate({"command": "echo", "timeout": "3"}).timeout == 3
    assert TaskGetParams.model_validate({"task_id": "5"}).task_id == 5
    created = TaskCreateParams.model_validate({"subject": "x", "blocked_by": ["1", 2]})
    assert created.blocked_by == [1, 2]


# 多余参数被忽略，不因为模型多给字段就失败
def test_extra_params_are_ignored() -> None:
    params = ReadFileParams.model_validate({"path": "a.txt", "surprise": 1})
    assert params.path == "a.txt"


# 没有必填字段的工具接受空参数
async def test_empty_params_are_valid_for_optional_tools(tmp_path: Path) -> None:
    list_result = await invoke_tool(
        _registry(ListDirTool(tmp_path)), _call("list_dir", {}), EventBus(), "r1"
    )
    assert not list_result.is_error

    task_result = await invoke_tool(
        _registry(TaskListTool(TaskManager(tmp_path / "tasks.json"))),
        _call("task_list", {}),
        EventBus(),
        "r1",
    )
    assert not task_result.is_error

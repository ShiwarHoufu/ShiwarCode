from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.llm.types import LlmResponse
from shiwarcode.core.session.model import Session
from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.subagent.registry import BackgroundTaskRegistry
from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.factory import RegistryOptions, build_registry


class _Provider:
    async def chat(self, *args: Any, **kwargs: Any) -> LlmResponse:
        return LlmResponse(stop_reason="end_turn")


class _NamedTool(BaseTool):
    def __init__(self, name: str) -> None:
        self.name = name
        self.description = name
        self.input_schema: dict[str, Any] = {"type": "object", "properties": {}}

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        return ToolResult(content="ok")


def _session() -> Session:
    return Session(
        id="sess-1",
        mode="chat",
        status="active",
        title="",
        created_at="2026-12-11T10:00:00+00:00",
        updated_at="2026-12-11T10:00:00+00:00",
    )


def _options(tmp_path: Path, **overrides: Any) -> RegistryOptions:
    values: dict[str, Any] = {
        "root": tmp_path,
        "task_manager": TaskManager(tmp_path / "tasks.json"),
        "provider": _Provider(),
        "bus": EventBus(),
        "run_id": "parent-1",
        "task_registry": BackgroundTaskRegistry(),
        "runs_dir": tmp_path / "runs",
    }
    values.update(overrides)
    return RegistryOptions(**values)


def _names(options: RegistryOptions) -> list[str]:
    return [schema["name"] for schema in build_registry(options).tool_schemas()]


# 没有 provider / bus / run_id 时不注册 subagent 工具：保持 S6 的 8 个工具
def test_root_without_run_context_has_eight_tools(tmp_path: Path) -> None:
    options = _options(tmp_path, provider=None, bus=None, run_id="")
    assert _names(options) == [
        "read_file",
        "write_file",
        "list_dir",
        "bash",
        "task_create",
        "task_update",
        "task_list",
        "task_get",
    ]


# 根 Agent 有 run 上下文时追加 spawn_agent / agent_result
def test_root_adds_subagent_tools(tmp_path: Path) -> None:
    names = _names(_options(tmp_path))
    assert names[-2:] == ["spawn_agent", "agent_result"]
    assert len(names) == 10


# 会话 run 在 subagent 工具之前插入 note_save
def test_session_adds_note_save_before_subagent_tools(tmp_path: Path) -> None:
    options = _options(
        tmp_path,
        session=_session(),
        store=SessionStore(tmp_path / "sessions"),
    )
    names = _names(options)
    assert names.index("note_save") == 8
    assert names[-2:] == ["spawn_agent", "agent_result"]


# 显式白名单是精确裁剪
def test_whitelist_filters_tools(tmp_path: Path) -> None:
    names = _names(_options(tmp_path, tool_whitelist=["read_file", "task_list"]))
    assert names == ["read_file", "task_list"]


# 子 Agent 的默认候选集与对标一致：不自动包含 note_save / MCP
def test_subagent_default_excludes_note_save_and_mcp(tmp_path: Path) -> None:
    mcp_tool = _NamedTool("fake__echo")
    options = _options(
        tmp_path,
        scope="subagent",
        session=_session(),
        store=SessionStore(tmp_path / "sessions"),
        mcp_tools=[mcp_tool],
    )
    names = _names(options)
    assert "note_save" not in names
    assert "fake__echo" not in names
    assert names[-2:] == ["spawn_agent", "agent_result"]


# profile 显式列出后，子 Agent 才拿到 note_save / MCP
def test_subagent_whitelist_can_include_note_save_and_mcp(tmp_path: Path) -> None:
    mcp_tool = _NamedTool("fake__echo")
    options = _options(
        tmp_path,
        scope="subagent",
        session=_session(),
        store=SessionStore(tmp_path / "sessions"),
        mcp_tools=[mcp_tool],
        tool_whitelist=["read_file", "note_save", "fake__echo"],
    )
    assert _names(options) == ["read_file", "note_save", "fake__echo"]


# 空白名单在子 Agent 上等于使用默认候选集
def test_empty_whitelist_uses_scope_defaults(tmp_path: Path) -> None:
    names = _names(_options(tmp_path, scope="subagent", tool_whitelist=[]))
    assert names == [
        "read_file",
        "write_file",
        "list_dir",
        "bash",
        "task_create",
        "task_update",
        "task_list",
        "task_get",
        "spawn_agent",
        "agent_result",
    ]


# 达到最大嵌套深度后不再注册 subagent 工具
def test_depth_limit_removes_subagent_tools(tmp_path: Path) -> None:
    names = _names(_options(tmp_path, scope="subagent", depth=2))
    assert "spawn_agent" not in names
    assert "agent_result" not in names


# 根 Agent 默认能看到 MCP 工具，且排在最后
def test_root_includes_mcp_tools_last(tmp_path: Path) -> None:
    mcp_tool = _NamedTool("fake__echo")
    names = _names(_options(tmp_path, mcp_tools=[mcp_tool]))
    assert names[-1] == "fake__echo"


# registry 的 root 就是文件工具的边界：能读 A 内，读不到 A 外
async def test_root_scopes_file_tools(tmp_path: Path) -> None:
    root = tmp_path / "A"
    outside = tmp_path / "B"
    root.mkdir()
    outside.mkdir()
    (root / "a.txt").write_text("inside A", encoding="utf-8")
    (outside / "b.txt").write_text("inside B", encoding="utf-8")

    registry = build_registry(_options(root))
    read_file = registry.get("read_file")
    assert read_file is not None
    assert (await read_file.invoke({"path": "a.txt"})).content == "inside A"
    with pytest.raises(PermissionError):
        await read_file.invoke({"path": str(outside / "b.txt")})

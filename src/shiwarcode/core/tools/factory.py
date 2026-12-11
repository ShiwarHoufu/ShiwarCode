from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from shiwarcode.core.agents.loader import AgentProfileLoader
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.llm.base import LLMProvider
from shiwarcode.core.permissions.manager import PermissionManager
from shiwarcode.core.session.model import Session
from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.subagent.registry import BackgroundTaskRegistry
from shiwarcode.core.subagent.tool import MAX_SUBAGENT_DEPTH, AgentResultTool, SpawnAgentTool
from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.base import BaseTool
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
from shiwarcode.core.tools.registry import ToolRegistry

RegistryScope = Literal["root", "subagent"]

# 子 Agent 的默认候选集：对标那套执行 + 任务 + 嵌套 spawn。
# note_save 与 MCP 工具不在这里，必须由 profile 的 allowed_tools 显式列出。
_SUBAGENT_DEFAULT_TOOLS = frozenset(
    {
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
    }
)


@dataclass(frozen=True)
class RegistryOptions:
    root: Path
    task_manager: TaskManager
    scope: RegistryScope = "root"
    depth: int = 0
    tool_whitelist: Sequence[str] | None = None
    session: Session | None = None
    store: SessionStore | None = None
    run_id: str = ""
    session_id: str = ""
    provider: LLMProvider | None = None
    bus: EventBus | None = None
    permission_manager: PermissionManager | None = None
    mcp_tools: Sequence[BaseTool] = ()
    task_registry: BackgroundTaskRegistry | None = None
    runs_dir: Path | None = None
    max_steps: int = 20
    provider_factory: Callable[[str], LLMProvider] | None = None
    profile_loader: AgentProfileLoader | None = None


RegistryFactory = Callable[[RegistryOptions], ToolRegistry]


# 按注册顺序构建工具表；根 Agent 与子 Agent 共用这一份逻辑，差别只在 scope 与白名单
def build_registry(options: RegistryOptions) -> ToolRegistry:
    registry = ToolRegistry()
    root = options.root

    # 前八个工具的顺序固定，模型侧的缓存前缀才稳定
    for tool in (ReadFileTool(root), WriteFileTool(root), ListDirTool(root), BashTool(root)):
        if _allowed(options, tool.name):
            registry.register(tool)
    for task_tool in (
        TaskCreateTool(options.task_manager),
        TaskUpdateTool(options.task_manager),
        TaskListTool(options.task_manager),
        TaskGetTool(options.task_manager),
    ):
        if _allowed(options, task_tool.name):
            registry.register(task_tool)

    if options.session is not None and options.store is not None and options.run_id:
        note_tool = NoteSaveTool(options.store, options.session.id, options.run_id)
        if _allowed(options, note_tool.name):
            registry.register(note_tool)

    if (
        options.provider is not None
        and options.bus is not None
        and options.run_id
        and options.depth < MAX_SUBAGENT_DEPTH
    ):
        task_registry = options.task_registry or BackgroundTaskRegistry()
        if options.task_registry is None:
            # 保证 SpawnAgentTool 与 AgentResultTool 共用同一个注册表
            options = replace(options, task_registry=task_registry)
        if _allowed(options, "spawn_agent"):
            registry.register(
                SpawnAgentTool(
                    options,
                    build_registry,
                    profile_loader=options.profile_loader,
                )
            )
        if _allowed(options, "agent_result"):
            registry.register(AgentResultTool(task_registry))

    for mcp_tool in options.mcp_tools:
        if _allowed(options, mcp_tool.name):
            registry.register(mcp_tool)

    return registry


# 白名单为空时按 scope 的默认候选集放行；子 Agent 不会自动继承 MCP / note_save
def _allowed(options: RegistryOptions, name: str) -> bool:
    if options.tool_whitelist:
        return name in options.tool_whitelist
    if options.scope == "root":
        return True
    return name in _SUBAGENT_DEFAULT_TOOLS

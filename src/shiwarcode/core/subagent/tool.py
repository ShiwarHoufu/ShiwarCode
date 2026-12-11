from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from shiwarcode.core.agents.loader import AgentProfile, AgentProfileLoader, ProfileError
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import (
    LlmModelSelectedEvent,
    LlmTokenEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
)
from shiwarcode.core.bus.writer import EventWriter
from shiwarcode.core.context import ExecutionContext
from shiwarcode.core.loop import AgentLoop
from shiwarcode.core.runs import RUNS_DIR, ensure_run_dir, new_run_id
from shiwarcode.core.subagent.registry import BackgroundTaskRegistry
from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.base import BaseTool, ToolResult

if TYPE_CHECKING:
    from shiwarcode.core.llm.base import LLMProvider
    from shiwarcode.core.tools.factory import RegistryFactory, RegistryOptions

logger = logging.getLogger(__name__)

MAX_SUBAGENT_DEPTH = 2


class SpawnAgentParams(BaseModel):
    model_config = ConfigDict(extra="ignore")

    description: str
    prompt: str
    run_in_background: bool = False
    subagent_type: str = ""


# 在隔离的冷启动上下文中派生子 agent；子 agent 看不到父对话
class SpawnAgentTool(BaseTool):
    name = "spawn_agent"
    description = (
        "Spawn an isolated sub-agent to handle a self-contained sub-task. "
        "The sub-agent starts with a clean context containing only the provided prompt — "
        "it does not inherit the current conversation history, so include every detail it needs."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "3-5 word task description shown in progress display",
            },
            "prompt": {
                "type": "string",
                "description": (
                    "Complete task description including all context the sub-agent needs. "
                    "The sub-agent cannot see the parent conversation, so be explicit."
                ),
            },
            "run_in_background": {
                "type": "boolean",
                "description": "Not implemented yet; leave false.",
            },
            "subagent_type": {
                "type": "string",
                "description": (
                    "Agent role profile (planner/executor/reviewer). "
                    "Leave empty for the default role."
                ),
            },
        },
        "required": ["description", "prompt"],
    }
    params_model = SpawnAgentParams

    # 构造子 agent 工具；provider / bus / registry 工厂都由父 registry 的 options 传入
    def __init__(
        self,
        options: RegistryOptions,
        registry_factory: RegistryFactory,
        *,
        provider_factory: Callable[[str], LLMProvider] | None = None,
        profile_loader: AgentProfileLoader | None = None,
    ) -> None:
        assert options.provider is not None and options.bus is not None
        self._options = options
        self._registry_factory = registry_factory
        self._provider = options.provider
        self._parent_bus = options.bus
        self._parent_run_id = options.run_id
        self._permission_manager = options.permission_manager
        self._max_steps = options.max_steps
        self._task_registry = options.task_registry or BackgroundTaskRegistry()
        self._runs_dir = options.runs_dir or RUNS_DIR
        self._session_id = options.session_id
        self._depth = options.depth
        self._provider_factory = provider_factory or options.provider_factory
        self._profile_loader = profile_loader or options.profile_loader or AgentProfileLoader()

    # 派生子 agent：前台阻塞直到完成并返回结果；后台模式暂未实现
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        p = SpawnAgentParams.model_validate(params)

        if self._depth >= MAX_SUBAGENT_DEPTH:
            return self._error(
                f"Subagent nesting limit ({MAX_SUBAGENT_DEPTH}) reached; "
                "cannot spawn further subagents."
            )

        profile: AgentProfile | None = None
        if p.subagent_type:
            try:
                profile = self._profile_loader.load(p.subagent_type)
            except ProfileError as exc:
                return self._error(f"Invalid subagent_type {p.subagent_type!r}: {exc}")
            if profile is None:
                return self._error(f"Unknown subagent_type: {p.subagent_type}")

        provider: LLMProvider = self._provider
        if profile is not None and profile.model and self._provider_factory is not None:
            provider = self._provider_factory(profile.model)

        child_run_id = new_run_id()
        child_run_path = ensure_run_dir(child_run_id, self._runs_dir)
        child_bus = EventBus()

        # 子事件桥接到父 bus，TUI 据此渲染嵌套进度；token 不桥接，避免混进父流式块
        async def _bridge(event: BaseModel) -> None:
            if isinstance(event, (LlmTokenEvent, LlmModelSelectedEvent)):
                return
            await self._parent_bus.publish(event)

        child_bus.subscribe(_bridge)

        child_context = ExecutionContext(
            run_id=child_run_id,
            goal=p.prompt,
            max_steps=self._max_steps,
            system_prompt_override=profile.system_prompt if profile is not None else None,
        )

        whitelist = (
            list(profile.allowed_tools)
            if profile is not None and profile.allowed_tools
            else None
        )
        child_options = replace(
            self._options,
            task_manager=TaskManager(child_run_path / "tasks.json"),
            run_id=child_run_id,
            bus=child_bus,
            provider=provider,
            scope="subagent",
            depth=self._depth + 1,
            tool_whitelist=whitelist,
        )
        child_registry = self._registry_factory(child_options)
        child_loop = AgentLoop(
            provider,
            child_registry,
            child_bus,
            permission_manager=self._permission_manager,
            session_id=self._session_id,
        )

        await self._parent_bus.publish(
            SubagentStartedEvent(
                run_id=child_run_id,
                parent_run_id=self._parent_run_id,
                session_id=self._session_id,
                description=p.description,
                subagent_type=p.subagent_type,
            )
        )

        started = time.monotonic()
        if p.run_in_background:
            task = asyncio.create_task(
                self._run_background(
                    child_loop,
                    child_context,
                    child_bus,
                    child_run_path,
                    started,
                )
            )
            self._task_registry.register(child_run_id, task, child_context)
            return ToolResult(
                content=(
                    f"Subagent started in background. run_id={child_run_id}. "
                    f"Use agent_result(run_id='{child_run_id}') to retrieve the result."
                )
            )

        await self._run_loop(child_loop, child_context, child_bus, child_run_path)
        await self._publish_finished(child_context, started)
        return self._result(child_context)

    # 跑子 loop 并把事件写进子 run 的 events.jsonl；意外异常降级成 failed
    async def _run_loop(
        self,
        loop: AgentLoop,
        context: ExecutionContext,
        bus: EventBus,
        run_path: Path,
    ) -> None:
        try:
            async with EventWriter(run_path / "events.jsonl") as writer:
                writer.subscribe(bus)
                await loop.run(context)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("subagent %s crashed", context.run_id)
            context.mark_failed("internal_error")

    # 后台任务入口：跑完 loop 后发 subagent.finished；被取消时不发
    async def _run_background(
        self,
        loop: AgentLoop,
        context: ExecutionContext,
        bus: EventBus,
        run_path: Path,
        started: float,
    ) -> None:
        try:
            await self._run_loop(loop, context, bus, run_path)
        except asyncio.CancelledError:
            raise
        await self._publish_finished(context, started)

    # 发布 subagent.finished，带上状态、失败原因和耗时
    async def _publish_finished(self, context: ExecutionContext, started: float) -> None:
        elapsed_ms = int((time.monotonic() - started) * 1000)
        await self._parent_bus.publish(
            SubagentFinishedEvent(
                run_id=context.run_id,
                parent_run_id=self._parent_run_id,
                status="success" if context.status == "success" else "failed",
                reason=context.reason,
                elapsed_ms=elapsed_ms,
            )
        )

    # 把子上下文转成工具结果
    @staticmethod
    def _result(context: ExecutionContext) -> ToolResult:
        if context.status == "success":
            return ToolResult(
                content=context.result or "Subagent completed with no text output."
            )
        return ToolResult(
            content=(
                context.result
                or f"Subagent failed (status={context.status}, reason={context.reason})"
            ),
            is_error=True,
            error_type="runtime_error",
        )

    # 构造统一的错误结果
    @staticmethod
    def _error(message: str) -> ToolResult:
        return ToolResult(content=message, is_error=True, error_type="runtime_error")


class AgentResultParams(BaseModel):
    run_id: str


# 查询后台 subagent 的执行状态和最终结果
class AgentResultTool(BaseTool):
    name = "agent_result"
    description = (
        "Retrieve the result of a background sub-agent previously started with spawn_agent. "
        "Returns 'still running' if the sub-agent has not yet completed."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "run_id": {
                "type": "string",
                "description": "The run_id returned by spawn_agent(run_in_background=true)",
            },
        },
        "required": ["run_id"],
    }
    params_model = AgentResultParams

    def __init__(self, task_registry: BackgroundTaskRegistry) -> None:
        self._task_registry = task_registry

    # 查询指定 run_id 的后台任务状态
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        p = AgentResultParams.model_validate(params)
        entry = self._task_registry.get(p.run_id)
        if entry is None:
            return ToolResult(
                content=f"Unknown run_id: {p.run_id}. Only background subagents can be queried.",
                is_error=True,
                error_type="runtime_error",
            )

        task, context = entry
        if not task.done():
            return ToolResult(content="still running")
        if task.cancelled():
            return ToolResult(
                content="Subagent was cancelled.", is_error=True, error_type="runtime_error"
            )
        exc = task.exception()
        if exc is not None:
            return ToolResult(
                content=f"Subagent raised an exception: {exc}",
                is_error=True,
                error_type="runtime_error",
            )
        if context.status != "success":
            return ToolResult(
                content=(
                    context.result
                    or f"Subagent failed (status={context.status}, reason={context.reason})"
                ),
                is_error=True,
                error_type="runtime_error",
            )
        return ToolResult(content=context.result or "Subagent completed with no text result.")

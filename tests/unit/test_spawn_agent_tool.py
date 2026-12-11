import asyncio
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from shiwarcode.core.agents.loader import AgentProfileLoader
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import (
    LlmTokenEvent,
    LlmUsageEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
)
from shiwarcode.core.context import ExecutionContext
from shiwarcode.core.llm.types import LlmResponse
from shiwarcode.core.subagent.registry import BackgroundTaskRegistry
from shiwarcode.core.subagent.tool import AgentResultTool, SpawnAgentTool
from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.factory import RegistryOptions, build_registry


# 返回固定文本的假 provider；可选在 chat 里发 token / usage 事件
class _Provider:
    def __init__(self, text: str = "child done", publish_events: bool = False) -> None:
        self.text = text
        self.publish_events = publish_events
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "system": system,
                "run_id": run_id,
            }
        )
        if self.publish_events:
            await bus.publish(LlmTokenEvent(run_id=run_id, token="HIDDEN"))
            await bus.publish(
                LlmUsageEvent(
                    run_id=run_id,
                    input_tokens=1,
                    output_tokens=1,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                )
            )
        return LlmResponse(
            stop_reason="end_turn",
            text=self.text,
            content=[{"type": "text", "text": self.text}],
        )


# 等到 release 被置位后再返回文本；用于观察 "still running" 状态
class _BlockingProvider(_Provider):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        self.started.set()
        await self.release.wait()
        return await super().chat(
            messages, tool_schemas, bus, run_id, step=step, system=system
        )


def _make_tool(
    tmp_path: Path,
    *,
    provider: _Provider | None = None,
    depth: int = 0,
    provider_factory: Any = None,
    profile_loader: AgentProfileLoader | None = None,
    registry_factory: Any = None,
) -> tuple[SpawnAgentTool, EventBus, _Provider]:
    bus = EventBus()
    real_provider = provider or _Provider()
    options = RegistryOptions(
        root=tmp_path,
        task_manager=TaskManager(tmp_path / "tasks.json"),
        provider=real_provider,
        bus=bus,
        run_id="parent-1",
        session_id="sess-1",
        task_registry=BackgroundTaskRegistry(),
        runs_dir=tmp_path / "runs",
        max_steps=3,
        depth=depth,
        provider_factory=provider_factory,
        profile_loader=profile_loader,
    )
    tool = SpawnAgentTool(options, registry_factory or build_registry)
    return tool, bus, real_provider


# 订阅 bus 并返回收到的事件列表
def _collect(bus: EventBus) -> list[BaseModel]:
    events: list[BaseModel] = []

    async def handle(event: BaseModel) -> None:
        events.append(event)

    bus.subscribe(handle)
    return events


async def test_foreground_returns_child_result(tmp_path: Path) -> None:
    tool, _, _ = _make_tool(tmp_path)

    result = await tool.invoke({"description": "分析代码", "prompt": "分析 src/ 目录"})

    assert not result.is_error
    assert result.content == "child done"


async def test_foreground_publishes_started_and_finished(tmp_path: Path) -> None:
    tool, bus, _ = _make_tool(tmp_path)
    events = _collect(bus)

    await tool.invoke({"description": "test task", "prompt": "test prompt"})

    started = [e for e in events if isinstance(e, SubagentStartedEvent)]
    finished = [e for e in events if isinstance(e, SubagentFinishedEvent)]
    assert len(started) == 1
    assert len(finished) == 1
    assert started[0].parent_run_id == "parent-1"
    assert started[0].session_id == "sess-1"
    assert started[0].description == "test task"
    assert finished[0].parent_run_id == "parent-1"
    assert finished[0].run_id == started[0].run_id
    assert finished[0].status == "success"
    assert finished[0].elapsed_ms >= 0


# 子 Agent 是冷启动：messages 只有 prompt，system prompt 用角色配置
async def test_child_is_cold_start_and_uses_profile_prompt(tmp_path: Path) -> None:
    tool, _, provider = _make_tool(tmp_path)

    await tool.invoke(
        {"description": "规划", "prompt": "把任务拆开", "subagent_type": "planner"}
    )

    system = str(provider.calls[0]["system"])
    assert "规划专家" in system
    assert "You are a helpful AI assistant" not in system
    assert provider.calls[0]["messages"] == [{"role": "user", "content": "把任务拆开"}]


# 子 registry 使用 profile 的 allowed_tools，不走根 Agent 的候选集
async def test_child_registry_uses_profile_whitelist(tmp_path: Path) -> None:
    captured: list[RegistryOptions] = []

    def factory(options: RegistryOptions) -> Any:
        captured.append(options)
        return build_registry(options)

    tool, _, _ = _make_tool(tmp_path, registry_factory=factory)

    await tool.invoke({"description": "规划", "prompt": "p", "subagent_type": "planner"})

    child_options = captured[0]
    assert child_options.scope == "subagent"
    assert child_options.depth == 1
    assert child_options.tool_whitelist == ["read_file", "list_dir", "task_create", "task_update"]
    names = [schema["name"] for schema in build_registry(child_options).tool_schemas()]
    assert names == ["read_file", "list_dir", "task_create", "task_update"]


# 达到嵌套上限直接报错，不调用 provider
async def test_nesting_limit(tmp_path: Path) -> None:
    tool, _, provider = _make_tool(tmp_path, depth=2)

    result = await tool.invoke({"description": "nested", "prompt": "do nested work"})

    assert result.is_error
    assert "nesting limit" in result.content
    assert provider.calls == []


# 未注册的角色名返回错误
async def test_unknown_subagent_type(tmp_path: Path) -> None:
    loader = AgentProfileLoader(
        project_dir=tmp_path / "agents",
        global_dir=tmp_path / "no-global",
        builtin_dir=tmp_path / "no-builtin",
    )
    tool, _, _ = _make_tool(tmp_path, profile_loader=loader)

    result = await tool.invoke(
        {"description": "x", "prompt": "p", "subagent_type": "missing"}
    )

    assert result.is_error
    assert "Unknown subagent_type" in result.content


# 角色文件损坏时返回可读错误，而不是继续运行
async def test_invalid_profile_returns_error(tmp_path: Path) -> None:
    project = tmp_path / "agents"
    project.mkdir()
    (project / "broken.toml").write_text("not = toml =", encoding="utf-8")
    loader = AgentProfileLoader(
        project_dir=project,
        global_dir=tmp_path / "no-global",
        builtin_dir=tmp_path / "no-builtin",
    )
    tool, _, _ = _make_tool(tmp_path, profile_loader=loader)

    result = await tool.invoke(
        {"description": "x", "prompt": "p", "subagent_type": "broken"}
    )

    assert result.is_error
    assert "Invalid subagent_type" in result.content


# 后台模式立即返回 run_id，完成后可通过 agent_result 取回结果
async def test_background_returns_run_id_and_can_be_polled(tmp_path: Path) -> None:
    provider = _BlockingProvider("bg done")
    tool, bus, _ = _make_tool(tmp_path, provider=provider)
    events = _collect(bus)

    result = await tool.invoke(
        {"description": "bg task", "prompt": "do it", "run_in_background": True}
    )

    assert not result.is_error
    run_id = result.content.split("run_id=")[1].split(".")[0].strip()
    entry = tool._task_registry.get(run_id)
    assert entry is not None
    task, _ = entry
    await provider.started.wait()

    result_tool = AgentResultTool(tool._task_registry)
    pending = await result_tool.invoke({"run_id": run_id})
    assert pending.content == "still running"

    provider.release.set()
    await task

    done = await result_tool.invoke({"run_id": run_id})
    assert not done.is_error
    assert done.content == "bg done"
    assert any(isinstance(e, SubagentStartedEvent) for e in events)
    assert any(
        isinstance(e, SubagentFinishedEvent) and e.status == "success" for e in events
    )


# token 不桥接到父 bus，避免混进父 Agent 的流式块；usage 仍然桥接
async def test_child_token_is_not_bridged_but_usage_is(tmp_path: Path) -> None:
    provider = _Provider(publish_events=True)
    tool, bus, _ = _make_tool(tmp_path, provider=provider)
    events = _collect(bus)

    await tool.invoke({"description": "d", "prompt": "p"})

    assert not any(isinstance(e, LlmTokenEvent) for e in events)
    usage = [e for e in events if isinstance(e, LlmUsageEvent)]
    assert len(usage) == 1
    assert usage[0].run_id != "parent-1"


# 子 run 的事件文件独立落盘
async def test_child_events_file_is_written(tmp_path: Path) -> None:
    tool, _, _ = _make_tool(tmp_path)

    await tool.invoke({"description": "d", "prompt": "p"})

    files = list((tmp_path / "runs").glob("*/events.jsonl"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    assert '"type":"step.started"' in text


# profile.model 非空时通过 provider_factory 新建 provider
async def test_profile_model_uses_provider_factory(tmp_path: Path) -> None:
    project = tmp_path / "agents"
    project.mkdir()
    (project / "custom.toml").write_text(
        '[agent]\nsystem_prompt = "custom role"\nallowed_tools = ["read_file"]\n'
        'model = "other-model"\n',
        encoding="utf-8",
    )
    loader = AgentProfileLoader(
        project_dir=project,
        global_dir=tmp_path / "no-global",
        builtin_dir=tmp_path / "no-builtin",
    )
    seen_models: list[str] = []
    factory_provider = _Provider("from factory")

    def provider_factory(model: str) -> _Provider:
        seen_models.append(model)
        return factory_provider

    tool, _, _ = _make_tool(
        tmp_path,
        provider_factory=provider_factory,
        profile_loader=loader,
    )

    result = await tool.invoke(
        {"description": "x", "prompt": "p", "subagent_type": "custom"}
    )

    assert seen_models == ["other-model"]
    assert result.content == "from factory"


def _context(run_id: str = "c1") -> ExecutionContext:
    return ExecutionContext(run_id=run_id, goal="g", max_steps=1)


async def test_agent_result_unknown_run_id() -> None:
    result = await AgentResultTool(BackgroundTaskRegistry()).invoke({"run_id": "missing"})
    assert result.is_error
    assert "Unknown" in result.content


async def test_agent_result_still_running() -> None:
    registry = BackgroundTaskRegistry()
    started = asyncio.Event()
    release = asyncio.Event()

    async def work() -> None:
        started.set()
        await release.wait()

    task = asyncio.create_task(work())
    await started.wait()
    registry.register("c1", task, _context())

    result = await AgentResultTool(registry).invoke({"run_id": "c1"})
    assert result.content == "still running"
    assert not result.is_error

    release.set()
    await task


async def test_agent_result_done() -> None:
    registry = BackgroundTaskRegistry()
    context = _context()
    context.result = "final answer"
    context.mark_success()

    async def work() -> None:
        return None

    task = asyncio.create_task(work())
    await task
    registry.register("c1", task, context)

    result = await AgentResultTool(registry).invoke({"run_id": "c1"})
    assert not result.is_error
    assert result.content == "final answer"


async def test_agent_result_cancelled() -> None:
    registry = BackgroundTaskRegistry()
    task = asyncio.create_task(asyncio.sleep(10))
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    registry.register("c1", task, _context())

    result = await AgentResultTool(registry).invoke({"run_id": "c1"})
    assert result.is_error
    assert "cancelled" in result.content


async def test_agent_result_exception() -> None:
    registry = BackgroundTaskRegistry()

    async def boom() -> None:
        raise RuntimeError("boom")

    task = asyncio.create_task(boom())
    await asyncio.gather(task, return_exceptions=True)
    registry.register("c1", task, _context())

    result = await AgentResultTool(registry).invoke({"run_id": "c1"})
    assert result.is_error
    assert "boom" in result.content


# 子 Agent 失败（但没抛异常）时，agent_result 返回错误而不是空成功
async def test_agent_result_failed_status_is_error() -> None:
    registry = BackgroundTaskRegistry()
    context = _context()
    context.mark_failed("llm_error")

    async def work() -> None:
        return None

    task = asyncio.create_task(work())
    await task
    registry.register("c1", task, context)

    result = await AgentResultTool(registry).invoke({"run_id": "c1"})
    assert result.is_error
    assert "llm_error" in result.content

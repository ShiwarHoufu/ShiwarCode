import asyncio
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.context import ExecutionContext
from shiwarcode.core.llm.base import DEFAULT_SYSTEM_PROMPT
from shiwarcode.core.llm.types import LlmResponse, ToolCallBlock, UsageStats
from shiwarcode.core.loop import AgentLoop
from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.registry import ToolRegistry


# 按顺序返回预设响应；exc 不为 None 时每次调用都抛它
class _MockProvider:
    def __init__(self, responses: list[LlmResponse], exc: BaseException | None = None) -> None:
        self._responses = iter(responses)
        self._exc = exc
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
                "messages": list(messages),
                "tool_schemas": tool_schemas,
                "step": step,
                "system": system,
            }
        )
        if self._exc is not None:
            raise self._exc
        return next(self._responses)


# 一直阻塞到被取消为止
class _BlockingProvider:
    def __init__(self) -> None:
        self.started = asyncio.Event()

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
        await asyncio.sleep(10)
        return LlmResponse(stop_reason="end_turn")


class _EchoTool(BaseTool):
    name = "echo"
    description = "Echoes msg"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"msg": {"type": "string"}},
        "required": ["msg"],
    }

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        return ToolResult(content=str(params["msg"]))


class _FailTool(BaseTool):
    name = "fail"
    description = "Always raises"
    input_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        raise RuntimeError("tool error")


def _ctx(max_steps: int = 5) -> ExecutionContext:
    return ExecutionContext(run_id="r1", goal="test goal", max_steps=max_steps)


def _tc(name: str = "echo", params: dict[str, Any] | None = None, uid: str = "t1") -> ToolCallBlock:
    return ToolCallBlock(id=uid, name=name, input=params or {"msg": "hi"})


def _registry(*tools: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


def _make_loop(
    provider: Any, registry: ToolRegistry | None = None, bus: EventBus | None = None
) -> tuple[AgentLoop, EventBus]:
    b = bus or EventBus()
    return AgentLoop(provider, registry or ToolRegistry(), b), b


# 订阅 bus 并返回收到的事件列表
def _events(bus: EventBus) -> list[BaseModel]:
    received: list[BaseModel] = []

    async def handle(event: BaseModel) -> None:
        received.append(event)

    bus.subscribe(handle)
    return received


def _names(events: list[BaseModel]) -> list[str]:
    return [type(e).__name__ for e in events]


def _tool_use(*tool_calls: ToolCallBlock) -> LlmResponse:
    return LlmResponse(stop_reason="tool_use", tool_calls=list(tool_calls))


# 带上下文占用率的 tool_use 响应，用于触发自动压缩
def _tool_use_with_pct(pct: float = 0.9) -> LlmResponse:
    return LlmResponse(
        stop_reason="tool_use",
        tool_calls=[_tc()],
        usage=UsageStats(input_tokens=900, output_tokens=10, context_pct=pct),
    )


# 记录调用并把 messages 换成摘要对的假压缩器
class _RecordingCompactor:
    def __init__(self, fail: bool = False) -> None:
        self.contexts: list[ExecutionContext] = []
        self.fail = fail

    async def compact(self, context: ExecutionContext, provider: Any) -> None:
        self.contexts.append(context)
        if self.fail:
            raise RuntimeError("compact failed")
        context.messages = [
            {"role": "user", "content": "SUMMARY"},
            {"role": "assistant", "content": "ack"},
        ]


def _end_turn(text: str = "done") -> LlmResponse:
    return LlmResponse(stop_reason="end_turn", text=text, content=[{"type": "text", "text": text}])


async def test_end_turn_marks_success() -> None:
    loop, _ = _make_loop(_MockProvider([_end_turn()]))
    ctx = _ctx()
    await loop.run(ctx)
    assert ctx.status == "success"
    assert ctx.step == 1
    assert ctx.result == "done"


async def test_tool_use_then_end_turn_marks_success() -> None:
    provider = _MockProvider([_tool_use(_tc()), _end_turn("summary")])
    loop, _ = _make_loop(provider, _registry(_EchoTool()))
    ctx = _ctx()
    await loop.run(ctx)
    assert ctx.status == "success"
    assert ctx.step == 2
    assert ctx.result == "summary"
    assert ctx.messages == [
        {"role": "user", "content": "test goal"},
        {"role": "assistant", "content": []},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "hi"}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "summary"}]},
    ]


async def test_max_steps_marks_failed() -> None:
    provider = _MockProvider([_tool_use(_tc())] * 10)
    loop, _ = _make_loop(provider, _registry(_EchoTool()))
    ctx = _ctx(max_steps=2)
    await loop.run(ctx)
    assert ctx.status == "failed"
    assert ctx.reason == "exceeded_max_steps"
    assert ctx.step == 2
    assert len(provider.calls) == 2


async def test_end_turn_wins_over_max_steps() -> None:
    loop, _ = _make_loop(_MockProvider([_end_turn()]))
    ctx = _ctx(max_steps=1)
    await loop.run(ctx)
    assert ctx.status == "success"


async def test_llm_error_marks_failed_and_still_finishes_the_step() -> None:
    loop, bus = _make_loop(_MockProvider([], exc=RuntimeError("api down")))
    events = _events(bus)
    ctx = _ctx()
    await loop.run(ctx)
    assert ctx.status == "failed"
    assert ctx.reason == "llm_error"
    assert _names(events) == ["StepStartedEvent", "StepFinishedEvent"]


async def test_max_tokens_adds_error_results_for_truncated_tool_calls() -> None:
    # 模型被 max_tokens 截断：工具参数可能不完整，不能执行；
    # 但 assistant 的 tool_use 必须有对应 tool_result，避免下一轮出现孤儿块
    content = [
        {"type": "tool_use", "id": "t1", "name": "echo", "input": {"msg": "hi"}},
        {"type": "tool_use", "id": "t2", "name": "echo", "input": {"msg": "ho"}},
    ]
    response = LlmResponse(
        stop_reason="max_tokens",
        content=content,
        tool_calls=[_tc(uid="t1"), _tc(uid="t2")],
    )
    provider = _MockProvider([response])
    loop, bus = _make_loop(provider, _registry(_EchoTool()))
    events = _events(bus)
    ctx = _ctx()
    await loop.run(ctx)

    assert ctx.status == "failed"
    assert ctx.reason == "unexpected_stop_reason"
    assert len(provider.calls) == 1  # 截断后不再继续调用 LLM
    assert _names(events) == ["StepStartedEvent", "StepFinishedEvent"]  # 工具没有执行

    assert ctx.messages[1] == {"role": "assistant", "content": content}
    results = ctx.messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert all(r["is_error"] is True for r in results)
    assert all("output token limit" in r["content"] for r in results)


async def test_tool_failure_does_not_stop_the_loop() -> None:
    provider = _MockProvider([_tool_use(_tc("fail")), _end_turn()])
    loop, bus = _make_loop(provider, _registry(_FailTool()))
    events = _events(bus)
    ctx = _ctx()
    await loop.run(ctx)
    assert ctx.status == "success"
    assert ctx.step == 2
    assert _names(events) == [
        "StepStartedEvent",
        "ToolCallStartedEvent",
        "ToolCallFailedEvent",
        "StepFinishedEvent",
        "StepStartedEvent",
        "StepFinishedEvent",
    ]
    tool_result = ctx.messages[2]["content"][0]
    assert tool_result["is_error"] is True
    assert tool_result["content"] == "tool error"


async def test_cancellation_marks_cancelled_and_propagates() -> None:
    provider = _BlockingProvider()
    loop, bus = _make_loop(provider)
    events = _events(bus)
    ctx = _ctx()
    task = asyncio.create_task(loop.run(ctx))
    await provider.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ctx.status == "failed"
    assert ctx.reason == "cancelled"
    assert _names(events) == ["StepStartedEvent", "StepFinishedEvent"]


async def test_step_events_are_published_in_order() -> None:
    provider = _MockProvider([_tool_use(_tc()), _end_turn()])
    loop, bus = _make_loop(provider, _registry(_EchoTool()))
    events = _events(bus)
    await loop.run(_ctx())
    assert [(type(e).__name__, e.step) for e in events if hasattr(e, "step")] == [
        ("StepStartedEvent", 1),
        ("StepFinishedEvent", 1),
        ("StepStartedEvent", 2),
        ("StepFinishedEvent", 2),
    ]
    assert _names(events)[1:3] == ["ToolCallStartedEvent", "ToolCallFinishedEvent"]


async def test_assistant_content_is_appended_verbatim() -> None:
    content = [
        {"type": "text", "text": "looking"},
        {"type": "tool_use", "id": "t1", "name": "echo", "input": {"msg": "hi"}},
    ]
    provider = _MockProvider([LlmResponse(stop_reason="end_turn", content=content)])
    loop, _ = _make_loop(provider)
    ctx = _ctx()
    await loop.run(ctx)
    assert ctx.messages[1] == {"role": "assistant", "content": content}


async def test_provider_receives_messages_and_tool_schemas() -> None:
    provider = _MockProvider([_end_turn()])
    registry = _registry(_EchoTool())
    loop, _ = _make_loop(provider, registry)
    ctx = _ctx()
    await loop.run(ctx)
    assert provider.calls[0]["tool_schemas"] == registry.tool_schemas()
    assert provider.calls[0]["messages"] == [{"role": "user", "content": "test goal"}]
    assert provider.calls[0]["step"] == 1  # 第一步就传 1，供 trace 定位
    assert provider.calls[0]["system"] == DEFAULT_SYSTEM_PROMPT


# 会话笔记通过 context 注入 system prompt 后传给 provider
async def test_provider_receives_session_notes_in_system_prompt() -> None:
    provider = _MockProvider([_end_turn()])
    loop, _ = _make_loop(provider)
    ctx = _ctx()
    ctx.session_notes = "Python 3.12"

    await loop.run(ctx)

    system = provider.calls[0]["system"]
    assert system.startswith(DEFAULT_SYSTEM_PROMPT)
    assert "## Session Notes" in system
    assert "Python 3.12" in system


# 工具结果之后、run 继续时，达到阈值触发压缩；下一次调用看到摘要对
async def test_auto_compaction_runs_after_tool_results() -> None:
    provider = _MockProvider([_tool_use_with_pct(0.9), _end_turn()])
    compactor = _RecordingCompactor()
    loop = AgentLoop(
        provider,
        _registry(_EchoTool()),
        EventBus(),
        compactor=compactor,
        compact_threshold=0.8,
    )
    ctx = _ctx()
    await loop.run(ctx)

    assert len(compactor.contexts) == 1
    assert ctx.status == "success"
    assert ctx.step == 2
    assert provider.calls[1]["messages"] == [
        {"role": "user", "content": "SUMMARY"},
        {"role": "assistant", "content": "ack"},
    ]


# 阈值关闭或占用率不够时不触发
@pytest.mark.parametrize(("pct", "threshold"), [(0.5, 0.8), (0.9, 0.0)])
async def test_auto_compaction_not_triggered(pct: float, threshold: float) -> None:
    provider = _MockProvider([_tool_use_with_pct(pct), _end_turn()])
    compactor = _RecordingCompactor()
    loop = AgentLoop(
        provider,
        _registry(_EchoTool()),
        EventBus(),
        compactor=compactor,
        compact_threshold=threshold,
    )
    await loop.run(_ctx())
    assert compactor.contexts == []


# 没有 usage 信息时不触发
async def test_auto_compaction_requires_usage() -> None:
    provider = _MockProvider([_tool_use(_tc()), _end_turn()])
    compactor = _RecordingCompactor()
    loop = AgentLoop(
        provider,
        _registry(_EchoTool()),
        EventBus(),
        compactor=compactor,
        compact_threshold=0.8,
    )
    await loop.run(_ctx())
    assert compactor.contexts == []


# 压缩器抛异常不打断 run
async def test_compactor_exception_does_not_break_run() -> None:
    provider = _MockProvider([_tool_use_with_pct(0.9), _end_turn()])
    compactor = _RecordingCompactor(fail=True)
    loop = AgentLoop(
        provider,
        _registry(_EchoTool()),
        EventBus(),
        compactor=compactor,
        compact_threshold=0.8,
    )
    ctx = _ctx()
    await loop.run(ctx)

    assert len(compactor.contexts) == 1
    assert ctx.status == "success"
    assert ctx.step == 2


# 每一步调用都带上当前步号
async def test_provider_receives_the_current_step() -> None:
    echo = ToolCallBlock(id="t1", name="echo", input={"msg": "hi"})
    provider = _MockProvider([_tool_use(echo), _tool_use(echo), _end_turn()])
    loop, _ = _make_loop(provider)
    await loop.run(_ctx(max_steps=5))
    assert [call["step"] for call in provider.calls] == [1, 2, 3]

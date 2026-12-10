import asyncio
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.llm.types import ToolCallBlock
from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.invocation import _MAX_EVENT_OUTPUT, invoke_tool
from shiwarcode.core.tools.registry import ToolRegistry

_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}, "required": []}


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


class _FailingTool(BaseTool):
    name = "failing"
    description = "Returns an error result"
    input_schema = _EMPTY_SCHEMA

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        return ToolResult(content="bad path", is_error=True, error_type="schema_error")


class _RaisingTool(BaseTool):
    name = "raising"
    description = "Raises"
    input_schema = _EMPTY_SCHEMA

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        raise self._exc


class _MutatingTool(BaseTool):
    name = "mutating"
    description = "Mutates the params it receives"
    input_schema = _EMPTY_SCHEMA

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        params["extra"] = 1
        return ToolResult(content="ok")


class _SlowTool(BaseTool):
    name = "slow"
    description = "Sleeps until cancelled"
    input_schema = _EMPTY_SCHEMA

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return ToolResult(content="never")


class _SleepTool(BaseTool):
    name = "sleep"
    description = "Sleeps for a fixed delay"
    input_schema = _EMPTY_SCHEMA

    def __init__(self, delay: float, timeout: float = 10.0) -> None:
        self._delay = delay
        self.timeout = timeout

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        await asyncio.sleep(self._delay)
        return ToolResult(content="slept")


def _tc(name: str, params: dict[str, Any] | None = None, uid: str = "t1") -> ToolCallBlock:
    return ToolCallBlock(id=uid, name=name, input=params or {})


# 订阅 bus 并返回收到的事件列表
def _events(bus: EventBus) -> list[BaseModel]:
    received: list[BaseModel] = []

    async def handle(event: BaseModel) -> None:
        received.append(event)

    bus.subscribe(handle)
    return received


def _registry(*tools: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


def _names(events: list[BaseModel]) -> list[str]:
    return [type(e).__name__ for e in events]


async def test_successful_call_publishes_started_then_finished() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(_EchoTool()), _tc("echo", {"msg": "hi"}), bus, "r1")
    assert result == ToolResult(content="hi")
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFinishedEvent"]
    assert events[0].params == {"msg": "hi"}
    assert events[0].tool_use_id == "t1"
    assert events[1].elapsed_ms >= 0


# 成功调用的 tool.call_finished 带上工具输出
async def test_finished_event_carries_the_tool_output() -> None:
    bus = EventBus()
    events = _events(bus)
    await invoke_tool(_registry(_EchoTool()), _tc("echo", {"msg": "hi"}), bus, "r1")
    assert events[1].output == "hi"


# 超长输出在事件里被截断，喂给模型的 ToolResult 仍是完整内容
async def test_finished_event_output_is_truncated_but_the_result_is_not() -> None:
    bus = EventBus()
    events = _events(bus)
    long = "a" * (_MAX_EVENT_OUTPUT + 10)
    result = await invoke_tool(_registry(_EchoTool()), _tc("echo", {"msg": long}), bus, "r1")
    assert events[1].output == "a" * _MAX_EVENT_OUTPUT + "\n[truncated]"
    assert result.content == long


# 刚好到上限的输出不截断
async def test_finished_event_output_at_the_limit_is_not_truncated() -> None:
    bus = EventBus()
    events = _events(bus)
    exact = "a" * _MAX_EVENT_OUTPUT
    await invoke_tool(_registry(_EchoTool()), _tc("echo", {"msg": exact}), bus, "r1")
    assert events[1].output == exact


# 失败的调用走 tool.call_failed，没有 output 字段
async def test_failed_event_has_no_output() -> None:
    bus = EventBus()
    events = _events(bus)
    await invoke_tool(_registry(_FailingTool()), _tc("failing"), bus, "r1")
    assert not hasattr(events[1], "output")


async def test_unknown_tool_fails_with_runtime_error() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(), _tc("nope"), bus, "r1")
    assert result == ToolResult(
        content="unknown tool: nope", is_error=True, error_type="runtime_error"
    )
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]
    assert events[1].error_type == "runtime_error"
    assert events[1].attempt == 1


async def test_missing_required_parameter_fails_with_schema_error() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(_EchoTool()), _tc("echo", {}), bus, "r1")
    assert result.is_error
    assert result.error_type == "schema_error"
    assert result.content == "missing required parameters: msg"
    assert events[1].error_type == "schema_error"


async def test_tool_exception_fails_with_runtime_error() -> None:
    bus = EventBus()
    events = _events(bus)
    registry = _registry(_RaisingTool(RuntimeError("tool error")))
    result = await invoke_tool(registry, _tc("raising"), bus, "r1")
    assert result == ToolResult(content="tool error", is_error=True, error_type="runtime_error")
    assert events[1].error_message == "tool error"


async def test_tool_exception_without_message_uses_the_type_name() -> None:
    result = await invoke_tool(
        _registry(_RaisingTool(RuntimeError())), _tc("raising"), EventBus(), "r1"
    )
    assert result.content == "RuntimeError"


async def test_error_result_from_tool_becomes_a_failed_event() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(_FailingTool()), _tc("failing"), bus, "r1")
    assert result == ToolResult(content="bad path", is_error=True, error_type="schema_error")
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]
    assert events[1].error_type == "schema_error"


async def test_timeout_fails_and_cancels_the_tool() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _SlowTool()
    result = await invoke_tool(_registry(tool), _tc("slow"), bus, "r1", timeout=0.01)
    assert result.is_error
    assert result.error_type == "timeout"
    assert result.content == "tool timed out after 0.01s"
    assert tool.cancelled
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]


async def test_tools_have_a_default_timeout() -> None:
    assert _EchoTool().timeout == 10.0


# 不传 timeout 时用工具自己声明的 timeout，而不是某个全局默认值
async def test_tool_own_timeout_is_used_by_default() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(_SleepTool(10, timeout=0.01)), _tc("sleep"), bus, "r1")
    assert result.is_error
    assert result.error_type == "timeout"
    assert result.content == "tool timed out after 0.01s"
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]


# 显式传入的 timeout 覆盖工具自己的（工具的 timeout 太短也照常成功）
async def test_explicit_timeout_overrides_the_tool_timeout() -> None:
    tool = _SleepTool(0.05, timeout=0.01)
    result = await invoke_tool(_registry(tool), _tc("sleep"), EventBus(), "r1", timeout=1.0)
    assert result == ToolResult(content="slept")


async def test_cancellation_propagates() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _SlowTool()
    task = asyncio.create_task(invoke_tool(_registry(tool), _tc("slow"), bus, "r1"))
    await tool.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tool.cancelled
    assert _names(events) == ["ToolCallStartedEvent"]  # 没有 failed / finished


async def test_tool_receives_a_copy_of_the_params() -> None:
    tool_call = _tc("mutating", {"msg": "hi"})
    await invoke_tool(_registry(_MutatingTool()), tool_call, EventBus(), "r1")
    assert tool_call.input == {"msg": "hi"}

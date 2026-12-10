import asyncio
from typing import Any

import pytest

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import ToolCallFailedEvent
from shiwarcode.core.llm.types import ToolCallBlock
from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.errors import RateLimitedError
from shiwarcode.core.tools.invocation import invoke_tool
from shiwarcode.core.tools.registry import ToolRegistry

_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}, "required": []}


class _RateLimitedNTimes(BaseTool):
    name = "rate_limited"
    description = "Raises RateLimitedError for the first n calls"
    input_schema = _EMPTY_SCHEMA

    def __init__(self, times: int) -> None:
        self._remaining = times
        self.calls = 0

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.calls += 1
        if self._remaining > 0:
            self._remaining -= 1
            raise RateLimitedError("429 Too Many Requests")
        return ToolResult(content="ok")


class _ReturnRateLimitedNTimes(BaseTool):
    name = "rate_limited_result"
    description = "Returns a rate_limited ToolResult for the first n calls"
    input_schema = _EMPTY_SCHEMA

    def __init__(self, times: int) -> None:
        self._remaining = times
        self.calls = 0

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.calls += 1
        if self._remaining > 0:
            self._remaining -= 1
            return ToolResult(
                content="429 Too Many Requests", is_error=True, error_type="rate_limited"
            )
        return ToolResult(content="ok")


class _SlowTool(BaseTool):
    name = "slow"
    description = "Sleeps until cancelled"
    input_schema = _EMPTY_SCHEMA

    def __init__(self) -> None:
        self.calls = 0

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.calls += 1
        await asyncio.sleep(10)
        return ToolResult(content="never")


class _RaisingTool(BaseTool):
    name = "raising"
    description = "Raises RuntimeError"
    input_schema = _EMPTY_SCHEMA

    def __init__(self) -> None:
        self.calls = 0

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.calls += 1
        raise RuntimeError("boom")


class _SchemaErrorTool(BaseTool):
    name = "schema_error"
    description = "Returns a schema_error ToolResult"
    input_schema = _EMPTY_SCHEMA

    def __init__(self) -> None:
        self.calls = 0

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.calls += 1
        return ToolResult(content="bad params", is_error=True, error_type="schema_error")


# 测试里不真的睡 2s/4s；重试逻辑本身不依赖具体延迟
@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shiwarcode.core.tools.invocation._RETRY_BASE_S", 0.0)


def _tc(name: str) -> ToolCallBlock:
    return ToolCallBlock(id="t1", name=name, input={})


def _registry(*tools: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


def _events(bus: EventBus) -> list[Any]:
    received: list[Any] = []

    async def handle(event: Any) -> None:
        received.append(event)

    bus.subscribe(handle)
    return received


def _names(events: list[Any]) -> list[str]:
    return [type(event).__name__ for event in events]


# 抛出 RateLimitedError 后自动重试，第二次成功：只产生 started + finished
async def test_rate_limited_exception_is_retried_then_succeeds() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _RateLimitedNTimes(1)

    result = await invoke_tool(_registry(tool), _tc("rate_limited"), bus, "r1")

    assert result == ToolResult(content="ok")
    assert tool.calls == 2
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFinishedEvent"]


# 工具返回 error_type="rate_limited" 的结果也同样重试
async def test_rate_limited_result_is_retried_then_succeeds() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _ReturnRateLimitedNTimes(1)

    result = await invoke_tool(_registry(tool), _tc("rate_limited_result"), bus, "r1")

    assert result == ToolResult(content="ok")
    assert tool.calls == 2
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFinishedEvent"]


# 正好用满重试次数：第 3 次成功
async def test_succeeds_on_the_last_allowed_attempt() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _RateLimitedNTimes(2)

    result = await invoke_tool(_registry(tool), _tc("rate_limited"), bus, "r1")

    assert result == ToolResult(content="ok")
    assert tool.calls == 3
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFinishedEvent"]


# 连续失败只发一条 failed，attempt 记录实际尝试次数
async def test_retries_are_bounded_and_report_the_final_attempt() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _RateLimitedNTimes(10)

    result = await invoke_tool(_registry(tool), _tc("rate_limited"), bus, "r1")

    assert tool.calls == 3
    assert result.is_error
    assert result.error_type == "rate_limited"
    assert result.content == "429 Too Many Requests"
    failed = [event for event in events if isinstance(event, ToolCallFailedEvent)]
    assert len(failed) == 1
    assert failed[0].error_type == "rate_limited"
    assert failed[0].attempt == 3
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]


# 超时不重试
async def test_timeout_is_not_retried() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _SlowTool()

    result = await invoke_tool(_registry(tool), _tc("slow"), bus, "r1", timeout=0.01)

    assert tool.calls == 1
    assert result.is_error
    assert result.error_type == "timeout"
    failed = [event for event in events if isinstance(event, ToolCallFailedEvent)]
    assert len(failed) == 1
    assert failed[0].attempt == 1


# 普通运行时异常不重试：bash / write_file 有副作用，重试可能重复执行
async def test_runtime_error_is_not_retried() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _RaisingTool()

    result = await invoke_tool(_registry(tool), _tc("raising"), bus, "r1")

    assert tool.calls == 1
    assert result == ToolResult(content="boom", is_error=True, error_type="runtime_error")
    failed = [event for event in events if isinstance(event, ToolCallFailedEvent)]
    assert len(failed) == 1
    assert failed[0].attempt == 1


# schema_error 不重试
async def test_schema_error_result_is_not_retried() -> None:
    bus = EventBus()
    tool = _SchemaErrorTool()

    result = await invoke_tool(_registry(tool), _tc("schema_error"), bus, "r1")

    assert tool.calls == 1
    assert result.error_type == "schema_error"

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from anthropic.types import TextBlock, ToolUseBlock, Usage
from pydantic import BaseModel

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import LlmUsageEvent
from shiwarcode.core.llm.base import DEFAULT_SYSTEM_PROMPT
from shiwarcode.core.llm.provider import DeepSeekProvider
from shiwarcode.core.llm.types import ToolCallBlock, UsageStats


# 假的流式响应：text_stream 逐块吐文本，get_final_message 返回完整消息
class _FakeStream:
    def __init__(self, chunks: list[str], final: Any) -> None:
        self._chunks = chunks
        self._final = final

    async def __aenter__(self) -> _FakeStream:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    @property
    def text_stream(self) -> AsyncIterator[str]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[str]:
        for chunk in self._chunks:
            yield chunk

    async def get_final_message(self) -> Any:
        return self._final


class _FakeMessages:
    def __init__(self, stream: _FakeStream) -> None:
        self._stream = stream
        self.kwargs: dict[str, Any] = {}

    def stream(self, **kwargs: Any) -> _FakeStream:
        self.kwargs = kwargs
        return self._stream


class _FakeClient:
    def __init__(self, stream: _FakeStream) -> None:
        self.messages = _FakeMessages(stream)


# 构造一个只带 content / usage / stop_reason 的假最终消息
def _final(
    blocks: list[Any], stop_reason: str | None = "end_turn", usage: Usage | None = None
) -> Any:
    return SimpleNamespace(
        content=blocks,
        usage=usage or Usage(input_tokens=10, output_tokens=5),
        stop_reason=stop_reason,
    )


def _text(text: str) -> TextBlock:
    return TextBlock(text=text, type="text")


def _tool_use(id: str, name: str, input: dict[str, Any]) -> ToolUseBlock:
    return ToolUseBlock(id=id, name=name, input=input, type="tool_use")


# 订阅 bus 并返回收到的事件列表
def _events(bus: EventBus) -> list[BaseModel]:
    received: list[BaseModel] = []

    async def handle(event: BaseModel) -> None:
        received.append(event)

    bus.subscribe(handle)
    return received


async def test_chat_publishes_model_tokens_and_usage() -> None:
    client = _FakeClient(_FakeStream(["hi", " there"], _final([_text("hi there")])))
    bus = EventBus()
    events = _events(bus)
    await DeepSeekProvider("deepseek-flash", client=client).chat(
        messages=[{"role": "user", "content": "g"}], tool_schemas=[], bus=bus, run_id="r1"
    )
    assert [type(e).__name__ for e in events] == [
        "LlmModelSelectedEvent",
        "LlmTokenEvent",
        "LlmTokenEvent",
        "LlmUsageEvent",
    ]
    assert events[0].model == "deepseek-flash"  # type: ignore[attr-defined]
    assert [e.token for e in events[1:3]] == ["hi", " there"]  # type: ignore[attr-defined]
    assert events[3].input_tokens == 10  # type: ignore[attr-defined]
    assert events[3].output_tokens == 5  # type: ignore[attr-defined]
    assert events[3].context_pct == pytest.approx(10 / 128_000)  # type: ignore[attr-defined]


async def test_chat_returns_text_tool_calls_and_full_content() -> None:
    final = _final(
        [_text("I'll read it."), _tool_use("t1", "read_file", {"path": "a.txt"})],
        stop_reason="tool_use",
    )
    client = _FakeClient(_FakeStream(["I'll ", "read it."], final))
    response = await DeepSeekProvider("deepseek-flash", client=client).chat(
        messages=[], tool_schemas=[], bus=EventBus(), run_id="r1"
    )
    assert response.stop_reason == "tool_use"
    assert response.text == "I'll read it."
    assert response.tool_calls == [
        ToolCallBlock(id="t1", name="read_file", input={"path": "a.txt"})
    ]
    assert response.content == [
        {"type": "text", "text": "I'll read it."},
        {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a.txt"}},
    ]
    assert response.usage == UsageStats(
        input_tokens=10,
        output_tokens=5,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        context_pct=10 / 128_000,
    )


async def test_chat_sends_expected_request() -> None:
    client = _FakeClient(_FakeStream([], _final([])))
    messages = [{"role": "user", "content": "g"}]
    tools = [{"name": "read_file", "description": "d", "input_schema": {}}]
    await DeepSeekProvider("deepseek-v4-pro", client=client).chat(
        messages=messages, tool_schemas=tools, bus=EventBus(), run_id="r1"
    )
    kwargs = client.messages.kwargs
    assert kwargs["model"] == "deepseek-v4-pro"
    assert kwargs["max_tokens"] == 8192
    assert kwargs["thinking"] == {"type": "disabled"}
    assert kwargs["messages"] is messages
    assert kwargs["tools"] is tools
    assert kwargs["system"] == DEFAULT_SYSTEM_PROMPT
    # DeepSeek 的缓存是自动的，tool_choice 保持默认的 auto
    assert "cache_control" not in kwargs
    assert "tool_choice" not in kwargs


# 调用方传入的 system 原样使用，不再固定写死
async def test_chat_uses_custom_system_prompt() -> None:
    client = _FakeClient(_FakeStream([], _final([])))
    await DeepSeekProvider("deepseek-flash", client=client).chat(
        messages=[], tool_schemas=[], bus=EventBus(), run_id="r1", system="CUSTOM"
    )
    assert client.messages.kwargs["system"] == "CUSTOM"


async def test_chat_omits_tools_when_there_are_none() -> None:
    client = _FakeClient(_FakeStream([], _final([])))
    await DeepSeekProvider("deepseek-flash", client=client).chat(
        messages=[], tool_schemas=[], bus=EventBus(), run_id="r1"
    )
    assert "tools" not in client.messages.kwargs


async def test_chat_reports_cache_hits() -> None:
    usage = Usage(
        input_tokens=228,
        output_tokens=43,
        cache_read_input_tokens=128,
        cache_creation_input_tokens=0,
    )
    client = _FakeClient(_FakeStream([], _final([], usage=usage)))
    response = await DeepSeekProvider("deepseek-flash", client=client).chat(
        messages=[], tool_schemas=[], bus=EventBus(), run_id="r1"
    )
    assert response.usage == UsageStats(
        input_tokens=228,
        output_tokens=43,
        cache_read_input_tokens=128,
        cache_creation_input_tokens=0,
        context_pct=356 / 128_000,
    )


# 上下文占用率 = (input + cache_read + cache_create) / context_window
async def test_chat_computes_context_pct_with_cache() -> None:
    usage = Usage(
        input_tokens=500,
        output_tokens=10,
        cache_read_input_tokens=100,
        cache_creation_input_tokens=50,
    )
    client = _FakeClient(_FakeStream([], _final([], usage=usage)))
    bus = EventBus()
    events = _events(bus)
    response = await DeepSeekProvider(
        "deepseek-flash", client=client, context_window=1000
    ).chat(messages=[], tool_schemas=[], bus=bus, run_id="r1")
    assert response.usage is not None
    assert response.usage.context_pct == pytest.approx(0.65)
    usage_event = events[-1]
    assert isinstance(usage_event, LlmUsageEvent)
    assert usage_event.context_pct == pytest.approx(0.65)


# 不传 window 时按默认 128000 计算
async def test_chat_uses_default_context_window_for_pct() -> None:
    usage = Usage(input_tokens=64_000, output_tokens=1)
    client = _FakeClient(_FakeStream([], _final([], usage=usage)))
    response = await DeepSeekProvider("deepseek-flash", client=client).chat(
        messages=[], tool_schemas=[], bus=EventBus(), run_id="r1"
    )
    assert response.usage is not None
    assert response.usage.context_pct == pytest.approx(0.5)


# 非法窗口直接报错，避免除零
def test_non_positive_context_window_raises() -> None:
    with pytest.raises(ValueError, match="context_window"):
        DeepSeekProvider("deepseek-flash", client=object(), context_window=0)


async def test_chat_treats_missing_cache_fields_as_zero() -> None:
    usage = Usage(input_tokens=1, output_tokens=2)  # cache 字段都是 None
    client = _FakeClient(_FakeStream([], _final([], usage=usage)))
    response = await DeepSeekProvider("deepseek-flash", client=client).chat(
        messages=[], tool_schemas=[], bus=EventBus(), run_id="r1"
    )
    assert response.usage == UsageStats(
        input_tokens=1,
        output_tokens=2,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        context_pct=1 / 128_000,
    )


async def test_chat_does_not_treat_missing_stop_reason_as_end_turn() -> None:
    client = _FakeClient(_FakeStream([], _final([], stop_reason=None)))
    response = await DeepSeekProvider("deepseek-flash", client=client).chat(
        messages=[], tool_schemas=[], bus=EventBus(), run_id="r1"
    )
    assert response.stop_reason == "unknown"


def test_missing_api_key_raises() -> None:
    with pytest.raises(RuntimeError, match="SHIWAR_DEEPSEEK_API_KEY"):
        DeepSeekProvider("deepseek-flash")


def test_empty_api_key_raises() -> None:
    with pytest.raises(RuntimeError, match="SHIWAR_DEEPSEEK_API_KEY"):
        DeepSeekProvider("deepseek-flash", api_key="")

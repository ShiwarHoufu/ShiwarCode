from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import ContextCompactedEvent
from shiwarcode.core.compact.compactor import Compactor
from shiwarcode.core.context import ExecutionContext
from shiwarcode.core.llm.types import LlmResponse, UsageStats
from shiwarcode.core.session.store import SessionStore


# 记录每次 chat 入参并返回固定摘要的假 provider
class _RecordingProvider:
    def __init__(
        self,
        text: str = "## 1. Original Goal\nDo X",
        output_tokens: int = 30,
        exc: BaseException | None = None,
    ) -> None:
        self.text = text
        self.output_tokens = output_tokens
        self.exc = exc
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
                "messages": messages,
                "tool_schemas": tool_schemas,
                "bus": bus,
                "run_id": run_id,
                "step": step,
                "system": system,
            }
        )
        if self.exc is not None:
            raise self.exc
        return LlmResponse(
            stop_reason="end_turn",
            text=self.text,
            usage=UsageStats(input_tokens=100, output_tokens=self.output_tokens),
        )


def _event_collector(bus: EventBus) -> list[Any]:
    received: list[Any] = []

    async def handle(event: Any) -> None:
        received.append(event)

    bus.subscribe(handle)
    return received


# 压缩调用不带 tools，使用独立的 silent bus，并透传 run_id / step
async def test_compact_messages_calls_provider_without_tools(tmp_path: Path) -> None:
    bus = EventBus()
    provider = _RecordingProvider()
    compactor = Compactor(bus, summary_dir=tmp_path, session_id="sess-1")

    result = await compactor.compact_messages(
        [{"role": "user", "content": "hello"}],
        provider,
        run_id="r1",
        step=2,
    )

    assert result is not None
    call = provider.calls[0]
    assert call["tool_schemas"] == []
    assert call["bus"] is not bus
    assert call["run_id"] == "r1"
    assert call["step"] == 2
    assert call["system"] == "You are a helpful assistant that summarizes conversations."
    assert "hello" in call["messages"][0]["content"]
    assert "## 1. Original Goal" in call["messages"][0]["content"]


# 摘要文本和 token 数来自 provider 响应
async def test_compact_messages_returns_summary_and_tokens(tmp_path: Path) -> None:
    provider = _RecordingProvider(text="summary here", output_tokens=42)
    compactor = Compactor(EventBus(), summary_dir=tmp_path, session_id="sess-1")

    result = await compactor.compact_messages(
        [{"role": "user", "content": "x" * 400}], provider
    )

    assert result is not None
    assert result.summary_text == "summary here"
    assert result.summary_tokens == 42
    assert result.original_token_estimate == 100  # 400 字符 / 4


# 空摘要视为失败
async def test_compact_messages_rejects_empty_summary(tmp_path: Path) -> None:
    provider = _RecordingProvider(text="   \n")
    compactor = Compactor(EventBus(), summary_dir=tmp_path, session_id="sess-1")
    result = await compactor.compact_messages(
        [{"role": "user", "content": "x"}], provider
    )
    assert result is None


# LLM 调用异常时返回 None，不抛出
async def test_compact_messages_returns_none_on_provider_error(tmp_path: Path) -> None:
    provider = _RecordingProvider(exc=RuntimeError("boom"))
    compactor = Compactor(EventBus(), summary_dir=tmp_path, session_id="sess-1")
    result = await compactor.compact_messages(
        [{"role": "user", "content": "x"}], provider
    )
    assert result is None


# 压缩输入里的超长 tool_result 会先被截断，且不修改原消息
async def test_compact_input_truncates_long_tool_results(tmp_path: Path) -> None:
    long = "x" * 10_000
    messages = [
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": long}],
        }
    ]
    provider = _RecordingProvider()
    compactor = Compactor(EventBus(), summary_dir=tmp_path, session_id="sess-1")

    await compactor.compact_messages(messages, provider)

    request_text = provider.calls[0]["messages"][0]["content"]
    assert "chars omitted" in request_text
    assert long not in request_text
    assert messages[0]["content"][0]["content"] == long


# 各类 content block 都渲染成可读文本
async def test_messages_to_text_covers_all_block_types(tmp_path: Path) -> None:
    messages = [
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "pondering"},
                {"type": "text", "text": "let me look"},
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "bash",
                    "input": {"command": "ls"},
                },
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "file.txt"}],
        },
    ]
    provider = _RecordingProvider()
    compactor = Compactor(EventBus(), summary_dir=tmp_path, session_id="sess-1")

    await compactor.compact_messages(messages, provider)

    text = provider.calls[0]["messages"][0]["content"]
    assert "[USER]\nhello" in text
    assert "[ASSISTANT]" in text
    assert "[thinking]\npondering" in text
    assert "let me look" in text
    assert "<tool_call name=bash id=t1>" in text
    assert '"command": "ls"' in text
    assert "<tool_result id=t1>" in text
    assert "file.txt" in text


# compact() 替换 context.messages 为摘要对、写 summary 文件并发布事件
async def test_compact_replaces_context_writes_summary_and_publishes_event(
    tmp_path: Path,
) -> None:
    bus = EventBus()
    received = _event_collector(bus)
    provider = _RecordingProvider(text="final summary")
    summary_dir = tmp_path / "summaries"
    baselines: list[int] = []
    compactor = Compactor(
        bus,
        summary_dir=summary_dir,
        session_id="sess-1",
        on_persisted=baselines.append,
    )
    ctx = ExecutionContext(run_id="r1", goal="test", max_steps=5)
    ctx.messages = [{"role": "user", "content": "old history"}]

    result = await compactor.compact(ctx, provider)

    assert result is not None
    assert baselines == [2]  # 没有 store 时只换内存，但仍通知基线
    assert ctx.messages == [
        {"role": "user", "content": "final summary"},
        {
            "role": "assistant",
            "content": "Understood, I'll continue from this summary.",
        },
    ]

    files = list(summary_dir.glob("summary_*.md"))
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8") == "final summary"

    assert len(received) == 1
    event = received[0]
    assert isinstance(event, ContextCompactedEvent)
    assert event.session_id == "sess-1"
    assert event.run_id == "r1"
    assert event.trigger == "auto"
    assert event.summary_tokens == 30


# 压缩失败时 context 不变，也不发事件
async def test_compact_failure_preserves_context(tmp_path: Path) -> None:
    bus = EventBus()
    received = _event_collector(bus)
    provider = _RecordingProvider(exc=RuntimeError("boom"))
    compactor = Compactor(bus, summary_dir=tmp_path, session_id="sess-1")
    ctx = ExecutionContext(run_id="r1", goal="test", max_steps=5)
    original = [{"role": "user", "content": "old history"}]
    ctx.messages = list(original)

    assert await compactor.compact(ctx, provider) is None
    assert ctx.messages == original
    assert received == []


# 传入 store 时：落盘成功后才换内存，并回调新基线长度
async def test_compact_persists_thread_and_notifies_baseline(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    store.append_message("sess-1", "user", "old", run_id="run-old")
    bus = EventBus()
    received = _event_collector(bus)
    baselines: list[int] = []
    compactor = Compactor(
        bus,
        store=store,
        session_id="sess-1",
        summary_dir=store.session_dir("sess-1"),
        on_persisted=baselines.append,
    )
    provider = _RecordingProvider(text="SUMMARY")
    ctx = ExecutionContext(run_id="r1", goal="test", max_steps=5)
    ctx.messages = [{"role": "user", "content": "old"}]

    result = await compactor.compact(ctx, provider)

    assert result is not None
    assert baselines == [2]
    assert store.read_messages("sess-1") == [
        {"role": "user", "content": "SUMMARY"},
        {
            "role": "assistant",
            "content": "Understood, I'll continue from this summary.",
        },
    ]
    backups = list(store.session_dir("sess-1").glob("thread_*.jsonl.bak"))
    assert len(backups) == 1
    assert len(received) == 1


# 落盘失败：context 不变、回调不调用、不发事件
async def test_compact_persist_failure_preserves_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path / "sessions")
    store.append_message("sess-1", "user", "old", run_id="run-old")

    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store, "write_compacted", boom)

    bus = EventBus()
    received = _event_collector(bus)
    baselines: list[int] = []
    compactor = Compactor(
        bus,
        store=store,
        session_id="sess-1",
        summary_dir=tmp_path,
        on_persisted=baselines.append,
    )
    provider = _RecordingProvider(text="SUMMARY")
    ctx = ExecutionContext(run_id="r1", goal="test", max_steps=5)
    original = [{"role": "user", "content": "old"}]
    ctx.messages = list(original)

    assert await compactor.compact(ctx, provider) is None
    assert ctx.messages == original
    assert baselines == []
    assert received == []
    assert store.read_messages("sess-1") == [{"role": "user", "content": "old"}]

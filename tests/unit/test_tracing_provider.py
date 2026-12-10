import json
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.llm.types import LlmResponse, ToolCallBlock, UsageStats
from shiwarcode.core.trace.provider import TracingProvider
from shiwarcode.core.trace.writer import TraceWriter


# 记录收到的参数并返回固定响应的假 provider
class _FakeProvider:
    def __init__(self, response: LlmResponse | Exception | None = None) -> None:
        self._response = response or _response()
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
                "run_id": run_id,
                "step": step,
                "system": system,
            }
        )
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _response() -> LlmResponse:
    return LlmResponse(
        stop_reason="tool_use",
        text="let me look",
        content=[],
        tool_calls=[ToolCallBlock(id="t1", name="read_file", input={"path": "a.txt"})],
        usage=UsageStats(input_tokens=10, output_tokens=5),
    )


# 读 trace 文件里的所有记录
def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# 一个已启动的 TraceWriter；用例结束时由调用方 stop
async def _writer(tmp_path: Path) -> tuple[TraceWriter, Path]:
    path = tmp_path / "trace.jsonl"
    writer = TraceWriter(path)
    await writer.start()
    return writer, path


# 一次 chat：先 CORE→LLM，再 LLM→CORE，都带 run_id / step
async def test_records_the_call_and_the_response(tmp_path: Path) -> None:
    writer, path = await _writer(tmp_path)
    provider = TracingProvider(_FakeProvider(), writer)

    await provider.chat([{"role": "user", "content": "hi"}], [], EventBus(), "r1", step=2)
    await writer.stop()

    records = _records(path)
    assert [(r["direction"], r["kind"], r["run_id"], r["step"]) for r in records] == [
        ("CORE→LLM", "api_call", "r1", 2),
        ("LLM→CORE", "api_response", "r1", 2),
    ]
    assert all(r["layer"] == "llm" for r in records)


# 带 payload：请求里是完整 messages / tool_schemas，响应里是 text / tool_calls / usage
async def test_payload_includes_the_full_content(tmp_path: Path) -> None:
    writer, path = await _writer(tmp_path)
    provider = TracingProvider(_FakeProvider(), writer)
    messages = [{"role": "user", "content": "hi"}]
    schemas = [{"name": "read_file", "description": "d", "input_schema": {}}]

    await provider.chat(messages, schemas, EventBus(), "r1")
    await writer.stop()

    call, response = _records(path)
    assert call["data"] == {"messages": messages, "tool_schemas": schemas, "system": None}
    assert response["data"]["stop_reason"] == "tool_use"
    assert response["data"]["text"] == "let me look"
    assert response["data"]["tool_calls"] == [
        {"id": "t1", "name": "read_file", "input": {"path": "a.txt"}}
    ]
    assert response["data"]["usage"] == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "context_pct": 0.0,
    }
    assert isinstance(response["data"]["latency_ms"], int)
    assert response["data"]["latency_ms"] >= 0


# include_payload=False：只记条数 / stop_reason / usage / 延迟，不记 prompt 和工具结果
async def test_without_payload_only_summaries_are_recorded(tmp_path: Path) -> None:
    writer, path = await _writer(tmp_path)
    provider = TracingProvider(_FakeProvider(), writer, include_payload=False)

    await provider.chat(
        [{"role": "user", "content": "secret"}], [{"name": "t"}], EventBus(), "r1"
    )
    await writer.stop()

    call, response = _records(path)
    assert call["data"] == {"message_count": 1, "tool_count": 1, "system_chars": 0}
    assert response["data"] == {
        "stop_reason": "tool_use",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "context_pct": 0.0,
        },
        "latency_ms": response["data"]["latency_ms"],
    }
    assert "secret" not in path.read_text(encoding="utf-8")


# 记录是调用时的快照：调用方之后改 messages，trace 里仍是当时的内容
async def test_recorded_messages_are_a_snapshot(tmp_path: Path) -> None:
    writer, path = await _writer(tmp_path)
    provider = TracingProvider(_FakeProvider(), writer)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]

    await provider.chat(messages, [], EventBus(), "r1")
    messages.append({"role": "assistant", "content": [{"type": "text", "text": "done"}]})
    await writer.stop()

    call = _records(path)[0]
    assert call["data"]["messages"] == [{"role": "user", "content": "hi"}]


# 参数原样转给真实 provider（包括 step）
async def test_delegates_to_the_inner_provider(tmp_path: Path) -> None:
    writer, _path = await _writer(tmp_path)
    inner = _FakeProvider()
    provider = TracingProvider(inner, writer)
    messages = [{"role": "user", "content": "hi"}]
    schemas = [{"name": "t"}]

    result = await provider.chat(messages, schemas, EventBus(), "r1", step=3)
    await writer.stop()

    assert result == _response()
    assert inner.calls == [
        {
            "messages": messages,
            "tool_schemas": schemas,
            "run_id": "r1",
            "step": 3,
            "system": None,
        }
    ]


# system prompt 原样透传给真实 provider，并记进 payload
async def test_system_prompt_is_recorded_and_forwarded(tmp_path: Path) -> None:
    writer, path = await _writer(tmp_path)
    inner = _FakeProvider()
    provider = TracingProvider(inner, writer)

    await provider.chat([], [], EventBus(), "r1", system="CUSTOM SYSTEM")
    await writer.stop()

    assert inner.calls[0]["system"] == "CUSTOM SYSTEM"
    assert _records(path)[0]["data"]["system"] == "CUSTOM SYSTEM"


# include_payload=False 时只记 system 长度，不落 prompt 原文
async def test_system_prompt_without_payload_records_length_only(tmp_path: Path) -> None:
    writer, path = await _writer(tmp_path)
    provider = TracingProvider(_FakeProvider(), writer, include_payload=False)

    await provider.chat([], [], EventBus(), "r1", system="CUSTOM SYSTEM")
    await writer.stop()

    call = _records(path)[0]
    assert call["data"]["system_chars"] == len("CUSTOM SYSTEM")
    assert "CUSTOM SYSTEM" not in path.read_text(encoding="utf-8")


# 不传 step 时默认 0
async def test_step_defaults_to_zero(tmp_path: Path) -> None:
    writer, path = await _writer(tmp_path)
    provider = TracingProvider(_FakeProvider(), writer)

    await provider.chat([], [], EventBus(), "r1")
    await writer.stop()

    assert [r["step"] for r in _records(path)] == [0, 0]


# 真实 provider 抛错：异常原样抛出，只留请求记录，没有响应记录
async def test_inner_failure_records_only_the_call(tmp_path: Path) -> None:
    writer, path = await _writer(tmp_path)
    provider = TracingProvider(_FakeProvider(RuntimeError("api down")), writer)

    with pytest.raises(RuntimeError, match="api down"):
        await provider.chat([], [], EventBus(), "r1")
    await writer.stop()

    records = _records(path)
    assert [(r["direction"], r["kind"]) for r in records] == [("CORE→LLM", "api_call")]

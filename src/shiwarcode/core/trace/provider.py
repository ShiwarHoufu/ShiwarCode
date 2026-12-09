import copy
import dataclasses
import time
from datetime import UTC, datetime
from typing import Any

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.llm.base import LLMProvider
from shiwarcode.core.llm.types import LlmResponse
from shiwarcode.core.trace.record import TraceRecord
from shiwarcode.core.trace.writer import TraceWriter


def _now() -> datetime:
    return datetime.now(UTC)


# 包裹真实 LLMProvider，在每次 chat() 前后各写一条 trace（请求 / 响应 + 延迟）
class TracingProvider:
    def __init__(
        self,
        inner: LLMProvider,
        trace: TraceWriter,
        *,
        include_payload: bool = True,
    ) -> None:
        self._inner = inner
        self._trace = trace
        self._include_payload = include_payload

    # 记录请求、调用真实 provider、记录响应；真实调用抛错时不写响应记录，异常原样抛出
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
        call_data: dict[str, Any]
        if self._include_payload:
            # 深拷贝：messages 是 agent 循环里那条会一直被追加的列表，
            # 而记录是稍后由后台 task 序列化的，不拷贝就会记下调用之后的状态
            call_data = {
                "messages": copy.deepcopy(messages),
                "tool_schemas": copy.deepcopy(tool_schemas),
                "system": system,
            }
        else:
            call_data = {
                "message_count": len(messages),
                "tool_count": len(tool_schemas),
                "system_chars": len(system or ""),
            }

        self._trace.emit(
            TraceRecord(
                ts=_now(),
                direction="CORE→LLM",
                layer="llm",
                kind="api_call",
                run_id=run_id,
                step=step,
                data=call_data,
            )
        )

        t0 = time.monotonic()
        result = await self._inner.chat(
            messages, tool_schemas, bus, run_id, step=step, system=system
        )
        latency_ms = int((time.monotonic() - t0) * 1000)

        usage = dataclasses.asdict(result.usage) if result.usage else {}
        resp_data: dict[str, Any]
        if self._include_payload:
            resp_data = {
                "stop_reason": result.stop_reason,
                "text": result.text,
                "tool_calls": [dataclasses.asdict(call) for call in result.tool_calls],
                "usage": usage,
                "latency_ms": latency_ms,
            }
        else:
            resp_data = {
                "stop_reason": result.stop_reason,
                "usage": usage,
                "latency_ms": latency_ms,
            }

        self._trace.emit(
            TraceRecord(
                ts=_now(),
                direction="LLM→CORE",
                layer="llm",
                kind="api_response",
                run_id=run_id,
                step=step,
                data=resp_data,
            )
        )
        return result

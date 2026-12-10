import asyncio
import logging
from typing import Any

import anthropic

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import LlmModelSelectedEvent, LlmTokenEvent, LlmUsageEvent
from shiwarcode.core.llm.base import DEFAULT_SYSTEM_PROMPT
from shiwarcode.core.llm.types import LlmResponse, ToolCallBlock, UsageStats

_DEEPSEEK_BASE_URL = "https://api.deepseek.com/anthropic"
_MAX_TOKENS = 8192  # DeepSeek 非思考模式的默认值
_MAX_STREAM_RETRIES = 3
_RETRY_BACKOFF_S = (1.0, 2.0, 4.0)

log = logging.getLogger(__name__)


class DeepSeekProvider:
    # 初始化 DeepSeek 客户端；client 可在测试时注入以跳过 API key 检查
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        *,
        client: Any = None,
        context_window: int = 128_000,
    ) -> None:
        if client is None:
            if not api_key:
                raise RuntimeError(
                    "SHIWAR_DEEPSEEK_API_KEY is not set "
                    "(apply for a key at https://platform.deepseek.com)"
                )
            self._client: Any = anthropic.AsyncAnthropic(
                api_key=api_key, base_url=_DEEPSEEK_BASE_URL
            )
        else:
            self._client = client
        if context_window <= 0:
            raise ValueError("context_window must be positive")
        self._model = model
        self._context_window = context_window

    # 流式调用 DeepSeek，逐 token 发布事件并返回完整响应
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
        await bus.publish(LlmModelSelectedEvent(run_id=run_id, model=self._model))

        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": _MAX_TOKENS,
            "system": system or DEFAULT_SYSTEM_PROMPT,
            "messages": messages,
            # S1 不启用思考模式；S7 打开后 content 里的 thinking 块同样要原样回放
            "thinking": {"type": "disabled"},
        }
        if tool_schemas:
            kwargs["tools"] = tool_schemas

        text_parts: list[str] = []
        final: Any = None
        for attempt in range(1, _MAX_STREAM_RETRIES + 1):
            # 每次尝试重置 text_parts，最终响应取成功那一次的完整文本
            text_parts = []
            try:
                async with self._client.messages.stream(**kwargs) as stream:
                    async for text in stream.text_stream:
                        # 只在第一次尝试发 token
                        if attempt == 1:
                            await bus.publish(LlmTokenEvent(run_id=run_id, token=text))
                        text_parts.append(text)
                    final = await stream.get_final_message()
                break
            except anthropic.APIConnectionError as exc:
                # SDK 会把传输层的断连 / 读错误 / 超时统一包成 APIConnectionError
                if attempt == _MAX_STREAM_RETRIES:
                    log.error(
                        "stream failed after %d attempts run_id=%s step=%d: %s",
                        _MAX_STREAM_RETRIES,
                        run_id,
                        step,
                        exc,
                    )
                    raise
                delay = _RETRY_BACKOFF_S[attempt - 1]
                log.warning(
                    "stream dropped (attempt %d/%d) run_id=%s step=%d: %s — retrying in %.0fs",
                    attempt,
                    _MAX_STREAM_RETRIES,
                    run_id,
                    step,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)

        assert final is not None

        usage = final.usage
        cache_read: int = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_create: int = getattr(usage, "cache_creation_input_tokens", 0) or 0
        # 总输入 = 常规输入 + 缓存读 + 缓存写；含缓存是保守估计，宁可早一点触发压缩
        total_input = usage.input_tokens + cache_read + cache_create
        context_pct = total_input / self._context_window
        await bus.publish(
            LlmUsageEvent(
                run_id=run_id,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=cache_read,
                cache_creation_input_tokens=cache_create,
                context_pct=context_pct,
            )
        )

        content: list[dict[str, Any]] = [
            block.model_dump(exclude_none=True) for block in final.content
        ]
        tool_calls = [
            ToolCallBlock(id=block["id"], name=block["name"], input=dict(block["input"]))
            for block in content
            if block.get("type") == "tool_use"
        ]

        return LlmResponse(
            # 流没正常结束时 stop_reason 可能是 None；不能当成 end_turn，交给 loop 判失败
            stop_reason=final.stop_reason or "unknown",
            content=content,
            tool_calls=tool_calls,
            text="".join(text_parts),
            usage=UsageStats(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=cache_read,
                cache_creation_input_tokens=cache_create,
                context_pct=context_pct,
            ),
        )

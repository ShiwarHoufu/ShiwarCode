from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import ContextCompactedEvent
from shiwarcode.core.compact.budget import (
    TOOL_RESULT_KEEP,
    TOOL_RESULT_LIMIT,
    truncate_tool_results,
)

if TYPE_CHECKING:
    from shiwarcode.core.context import ExecutionContext
    from shiwarcode.core.llm.base import LLMProvider
    from shiwarcode.core.session.store import SessionStore

logger = logging.getLogger(__name__)

_COMPACT_SYSTEM = "You are a helpful assistant that summarizes conversations."

_COMPACT_PROMPT = """\
You are compressing an agent conversation into a handoff summary.
Another LLM instance will continue this task from your summary alone — make it complete.
Write the summary in the same language as the conversation.

Structure your response with exactly these six sections:

## 1. Original Goal
One sentence describing what the user asked the agent to accomplish.

## 2. Completed Steps
Bullet list of what has been done. Be specific (file paths, commands run, decisions made).

## 3. Key Constraints & Discoveries
Facts learned during the run that affect future decisions \
(e.g., API limitations, file formats, user preferences stated mid-conversation).

## 4. Current File State
For each file that was created or modified: path, a one-line description of its current state.

## 5. Remaining TODOs
Ordered list of what still needs to be done to complete the original goal.

## 6. Critical Data
Any values the next LLM needs verbatim: IDs, tokens, exact error messages, config values \
discovered during the run.

Be concise. Omit reasoning steps and intermediate attempts. Keep conclusions.\
"""

_SUMMARY_ACK = "Understood, I'll continue from this summary."


# 返回带微秒的时间戳，避免同一秒内多次压缩写同名文件
def _ts() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")


@dataclass
class CompactionResult:
    summary_text: str
    original_token_estimate: int
    summary_tokens: int


class Compactor:
    # 绑定事件总线、摘要输出目录和 session ID；截断参数用于压缩输入
    # 传入 store 时会把压缩结果落盘；on_persisted(len) 通知调用方新的已持久化基线
    def __init__(
        self,
        bus: EventBus,
        *,
        store: SessionStore | None = None,
        summary_dir: Path | None = None,
        session_id: str = "",
        on_persisted: Callable[[int], None] | None = None,
        tool_result_limit: int = TOOL_RESULT_LIMIT,
        tool_result_keep: int = TOOL_RESULT_KEEP,
    ) -> None:
        self._bus = bus
        self._store = store
        self._summary_dir = summary_dir
        self._session_id = session_id
        self._on_persisted = on_persisted
        self._tool_result_limit = tool_result_limit
        self._tool_result_keep = tool_result_keep

    # 纯函数式压缩：接收消息列表，返回 CompactionResult；失败时返回 None
    async def compact_messages(
        self,
        messages: list[dict[str, Any]],
        provider: LLMProvider,
        *,
        focus: str = "",
        run_id: str = "",
        step: int = 0,
    ) -> CompactionResult | None:
        # 单次 run 里的工具结果是完整原文，先截断再拼 prompt，避免摘要请求自己溢出
        budgeted = truncate_tool_results(
            messages,
            limit=self._tool_result_limit,
            keep=self._tool_result_keep,
        )
        original_estimate = sum(len(str(m.get("content", ""))) for m in budgeted) // 4

        prompt = _COMPACT_PROMPT
        if focus.strip():
            prompt += f"\n\nIMPORTANT: Pay special attention to: {focus.strip()}"

        request = [
            {
                "role": "user",
                "content": f"{prompt}\n\n---\n\n{_messages_to_text(budgeted)}",
            }
        ]

        try:
            # 用独立的 silent bus：压缩调用产生的 token / usage 不进入正常事件流
            response = await provider.chat(
                messages=request,
                tool_schemas=[],
                bus=EventBus(),
                run_id=run_id or "compact",
                step=step,
                system=_COMPACT_SYSTEM,
            )
        except Exception:  # CancelledError 是 BaseException，不会被这里吞掉
            logger.exception("compactor: LLM call failed, skipping compaction")
            return None

        summary_text = response.text.strip()
        if not summary_text:
            logger.warning("compactor: LLM returned empty summary, skipping compaction")
            return None

        summary_tokens = (
            response.usage.output_tokens if response.usage else len(summary_text) // 4
        )
        return CompactionResult(
            summary_text=summary_text,
            original_token_estimate=original_estimate,
            summary_tokens=summary_tokens,
        )

    # 压缩 ExecutionContext.messages，就地替换为摘要对，并发布 context.compacted
    async def compact(
        self,
        context: ExecutionContext,
        provider: LLMProvider,
    ) -> CompactionResult | None:
        result = await self.compact_messages(
            context.messages,
            provider,
            run_id=context.run_id,
            step=context.step,
        )
        if result is None:
            return None

        new_messages = [
            {"role": "user", "content": result.summary_text},
            {"role": "assistant", "content": _SUMMARY_ACK},
        ]

        # 先落盘，成功后才换内存：写盘失败时 thread 仍是旧完整历史，语义一致
        if self._store is not None and self._session_id:
            try:
                self._store.write_compacted(
                    self._session_id, new_messages, run_id=context.run_id
                )
            except OSError:
                logger.exception(
                    "compactor: failed to persist compacted thread; keeping context unchanged"
                )
                return None

        context.messages = new_messages
        if self._on_persisted is not None:
            self._on_persisted(len(new_messages))

        self._write_summary(result.summary_text)
        await self._bus.publish(
            ContextCompactedEvent(
                session_id=self._session_id,
                run_id=context.run_id,
                original_tokens=result.original_token_estimate,
                summary_tokens=result.summary_tokens,
                trigger="auto",
            )
        )
        logger.info(
            "context compacted session=%s run=%s original≈%d summary=%d tokens",
            self._session_id,
            context.run_id,
            result.original_token_estimate,
            result.summary_tokens,
        )
        return result

    # 把摘要原文写到 summary_<ts>.md；写失败只记日志，不影响 run
    def _write_summary(self, text: str) -> None:
        if self._summary_dir is None:
            return
        try:
            self._summary_dir.mkdir(parents=True, exist_ok=True)
            path = self._summary_dir / f"summary_{_ts()}.md"
            path.write_text(text, encoding="utf-8")
        except OSError:
            logger.exception("compactor: failed to write summary file")


# 把 Anthropic 消息列表渲染成摘要模型可读的纯文本
def _messages_to_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "unknown")).upper()
        content = msg.get("content", "")

        if isinstance(content, str):
            parts.append(f"[{role}]\n{content}")
            continue
        if not isinstance(content, list):
            continue

        blocks: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                blocks.append(str(block.get("text", "")))
            elif block_type == "thinking":
                blocks.append("[thinking]\n" + str(block.get("thinking", "")))
            elif block_type == "tool_use":
                params = json.dumps(block.get("input", {}), ensure_ascii=False)
                blocks.append(
                    f"<tool_call name={block.get('name')} id={block.get('id')}>\n"
                    f"{params}\n</tool_call>"
                )
            elif block_type == "tool_result":
                result_content = block.get("content", "")
                if not isinstance(result_content, str):
                    result_content = json.dumps(result_content, ensure_ascii=False)
                blocks.append(
                    f"<tool_result id={block.get('tool_use_id')}>\n"
                    f"{result_content}\n</tool_result>"
                )

        parts.append(f"[{role}]\n" + "\n".join(blocks))

    return "\n\n".join(parts)

import asyncio
import time
from typing import cast

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import (
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
    ToolErrorType,
)
from shiwarcode.core.llm.types import ToolCallBlock
from shiwarcode.core.tools.base import ToolResult
from shiwarcode.core.tools.registry import ToolRegistry

_MAX_EVENT_OUTPUT = 8 * 1024  # 事件里最多带 8K 字符的工具输出


# 截断工具输出，只用于事件和显示；喂给模型的 ToolResult.content 始终是完整的
def _preview(content: str) -> str:
    if len(content) <= _MAX_EVENT_OUTPUT:
        return content
    return content[:_MAX_EVENT_OUTPUT] + "\n[truncated]"


# 校验参数、限时调用工具、发布进度事件，返回 ToolResult（不抛异常）
# timeout 不传时用工具自己声明的 BaseTool.timeout
async def invoke_tool(
    registry: ToolRegistry,
    tool_call: ToolCallBlock,
    bus: EventBus,
    run_id: str,
    timeout: float | None = None,
) -> ToolResult:
    t0 = time.monotonic()

    await bus.publish(
        ToolCallStartedEvent(
            run_id=run_id,
            tool_use_id=tool_call.id,
            tool_name=tool_call.name,
            params=dict(tool_call.input),
        )
    )

    def elapsed() -> int:
        return int((time.monotonic() - t0) * 1000)

    tool = registry.get(tool_call.name)
    if tool is None:
        return await _fail(
            bus, run_id, tool_call, "runtime_error", f"unknown tool: {tool_call.name}", elapsed()
        )

    required = cast(list[str], tool.input_schema.get("required", []))
    missing = [p for p in required if p not in tool_call.input]
    if missing:
        return await _fail(
            bus,
            run_id,
            tool_call,
            "schema_error",
            f"missing required parameters: {', '.join(missing)}",
            elapsed(),
        )

    limit = tool.timeout if timeout is None else timeout
    try:
        result = await asyncio.wait_for(tool.invoke(dict(tool_call.input)), timeout=limit)
    except TimeoutError:
        return await _fail(
            bus, run_id, tool_call, "timeout", f"tool timed out after {limit}s", elapsed()
        )
    except Exception as exc:  # CancelledError 是 BaseException，不会被这里吞掉
        return await _fail(
            bus, run_id, tool_call, "runtime_error", str(exc) or type(exc).__name__, elapsed()
        )

    ms = elapsed()
    if result.is_error:
        return await _fail(
            bus, run_id, tool_call, result.error_type or "runtime_error", result.content, ms
        )

    await bus.publish(
        ToolCallFinishedEvent(
            run_id=run_id,
            tool_use_id=tool_call.id,
            tool_name=tool_call.name,
            elapsed_ms=ms,
            output=_preview(result.content),
        )
    )
    return result


# 发布 tool.call_failed 并返回失败的 ToolResult
async def _fail(
    bus: EventBus,
    run_id: str,
    tool_call: ToolCallBlock,
    error_type: ToolErrorType,
    error_message: str,
    elapsed_ms: int,
) -> ToolResult:
    await bus.publish(
        ToolCallFailedEvent(
            run_id=run_id,
            tool_use_id=tool_call.id,
            tool_name=tool_call.name,
            error_type=error_type,
            error_message=error_message,
            elapsed_ms=elapsed_ms,
        )
    )
    return ToolResult(content=error_message, is_error=True, error_type=error_type)
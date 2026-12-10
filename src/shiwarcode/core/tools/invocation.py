import asyncio
import logging
import time
from typing import Any, cast

from pydantic import ValidationError

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import (
    PermissionDeniedEvent,
    PermissionGrantedEvent,
    PermissionRequestedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
    ToolErrorType,
)
from shiwarcode.core.llm.types import ToolCallBlock
from shiwarcode.core.permissions.manager import PermissionManager
from shiwarcode.core.permissions.policy import param_preview
from shiwarcode.core.tools.base import ToolResult
from shiwarcode.core.tools.errors import RateLimitedError
from shiwarcode.core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_MAX_EVENT_OUTPUT = 8 * 1024  # 事件里最多带 8K 字符的工具输出
_MAX_RETRIES = 2  # 最多重试两次，总尝试次数 3
_RETRY_BASE_S = 2.0  # 指数退避基数；测试里 monkeypatch 成 0
_RETRYABLE: frozenset[str] = frozenset({"rate_limited"})
_PERMISSION_DENIED_MESSAGE = (
    "Permission denied by user. You may not execute this command. "
    "Try an alternative approach or ask the user what to do."
)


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
    *,
    permission_manager: PermissionManager | None = None,
    session_id: str = "",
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

    # 参数校验：
    # 放在权限检查和执行之前：坏参数不弹审批
    if tool.params_model is not None:
        try:
            tool.params_model.model_validate(dict(tool_call.input))
        except ValidationError as exc:
            return await _fail(bus, run_id, tool_call, "schema_error", str(exc), elapsed())
    else:
        # 没有 params_model 的第三方 / 测试工具退回 required 字段检查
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

    # 权限检查：
    # 放在参数校验之后、执行之前；只做一次，重试不会重新弹审批
    if permission_manager is not None:
        params = dict(tool_call.input)

        async def emit_request(
            tool_use_id: str, tool_name: str, raw_params: dict[str, Any], sid: str
        ) -> None:
            await bus.publish(
                PermissionRequestedEvent(
                    run_id=run_id,
                    tool_use_id=tool_use_id,
                    tool_name=tool_name,
                    params=raw_params,
                    param_preview=param_preview(tool_name, raw_params),
                    session_id=sid,
                )
            )

        allowed, decision = await permission_manager.check_and_wait(
            tool_use_id=tool_call.id,
            tool_name=tool_call.name,
            params=params,
            session_id=session_id,
            event_emitter=emit_request,
        )
        if allowed:
            # 静态策略直接放行不产生事件，避免每次只读工具都刷一条 granted
            if decision != "auto_allow":
                await bus.publish(
                    PermissionGrantedEvent(
                        run_id=run_id,
                        tool_use_id=tool_call.id,
                        decision=decision,
                    )
                )
        else:
            if decision != "auto_deny":
                await bus.publish(
                    PermissionDeniedEvent(
                        run_id=run_id,
                        tool_use_id=tool_call.id,
                        decision=decision,
                    )
                )
            return await _fail(
                bus,
                run_id,
                tool_call,
                "permission_denied",
                _PERMISSION_DENIED_MESSAGE,
                elapsed(),
            )

    limit = tool.timeout if timeout is None else timeout
    error_type: ToolErrorType = "runtime_error"
    error_message = ""

    # 执行。（重试循环）
    for attempt in range(1, _MAX_RETRIES + 2):
        try:
            result = await asyncio.wait_for(
                tool.invoke(dict(tool_call.input)), timeout=limit
            )
        except TimeoutError:
            # 超时不是瞬时错误，直接失败，不重试
            return await _fail(
                bus, run_id, tool_call, "timeout", f"tool timed out after {limit}s",
                elapsed(), attempt=attempt,
            )
        except RateLimitedError as exc:
            error_type = "rate_limited"
            error_message = str(exc) or type(exc).__name__
        except Exception as exc:  # CancelledError 是 BaseException，不会被这里吞掉
            error_type = "runtime_error"
            error_message = str(exc) or type(exc).__name__
        else:
            if not result.is_error:
                await bus.publish(
                    ToolCallFinishedEvent(
                        run_id=run_id,
                        tool_use_id=tool_call.id,
                        tool_name=tool_call.name,
                        elapsed_ms=elapsed(),
                        output=_preview(result.content),
                    )
                )
                return result
            error_type = result.error_type or "runtime_error"
            error_message = result.content

        # 只有显式限流才重试；中间失败不发事件，避免客户端把工具块提前摘掉
        if error_type in _RETRYABLE and attempt <= _MAX_RETRIES:
            delay = _RETRY_BASE_S * (2 ** (attempt - 1))
            logger.warning(
                "tool %s attempt %d/%d failed with %s, retrying in %.1fs",
                tool_call.name,
                attempt,
                _MAX_RETRIES + 1,
                error_type,
                delay,
            )
            await asyncio.sleep(delay)
            continue

        return await _fail(
            bus, run_id, tool_call, error_type, error_message, elapsed(), attempt=attempt
        )

    # 循环内部一定会 return；这行只为满足类型检查
    return ToolResult(content="internal error", is_error=True, error_type="runtime_error")


# 发布 tool.call_failed 并返回失败的 ToolResult
async def _fail(
    bus: EventBus,
    run_id: str,
    tool_call: ToolCallBlock,
    error_type: ToolErrorType,
    error_message: str,
    elapsed_ms: int,
    *,
    attempt: int = 1,
) -> ToolResult:
    await bus.publish(
        ToolCallFailedEvent(
            run_id=run_id,
            tool_use_id=tool_call.id,
            tool_name=tool_call.name,
            error_type=error_type,
            error_message=error_message,
            elapsed_ms=elapsed_ms,
            attempt=attempt,
        )
    )
    return ToolResult(content=error_message, is_error=True, error_type=error_type)

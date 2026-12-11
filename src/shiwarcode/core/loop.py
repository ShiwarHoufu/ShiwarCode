import asyncio
import logging

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import StepFinishedEvent, StepStartedEvent
from shiwarcode.core.compact.compactor import Compactor
from shiwarcode.core.context import ExecutionContext
from shiwarcode.core.llm.base import DEFAULT_SYSTEM_PROMPT, LLMProvider
from shiwarcode.core.permissions.manager import PermissionManager
from shiwarcode.core.tools.invocation import invoke_tool
from shiwarcode.core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class AgentLoop:
    # 初始化循环依赖：LLM provider、工具注册表、事件总线，以及可选的权限管理器和 session ID
    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        bus: EventBus,
        *,
        permission_manager: PermissionManager | None = None,
        compactor: Compactor | None = None,
        compact_threshold: float = 0.85,
        session_id: str = "",
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._bus = bus
        self._permission_manager = permission_manager
        self._compactor = compactor
        self._compact_threshold = compact_threshold
        self._session_id = session_id

    # 驱动 plan→act→observe 循环直到上下文终止；CancelledError 向上传播
    async def run(self, context: ExecutionContext) -> None:
        while not context.is_done():
            context.step += 1
            await self._bus.publish(
                StepStartedEvent(run_id=context.run_id, step=context.step)
            )
            try:
                await self._step(context)
            finally:  # step.finished 与 step.started 永远成对
                await self._bus.publish(
                    StepFinishedEvent(run_id=context.run_id, step=context.step)
                )

    # 执行一步：调用 LLM、记录响应、执行工具、判断是否终止
    async def _step(self, context: ExecutionContext) -> None:
        # [plan] 调用 LLM；API 错误终止整个 run
        try:
            response = await self._provider.chat(
                messages=context.messages,
                tool_schemas=self._registry.tool_schemas(),
                bus=self._bus,
                run_id=context.run_id,
                step=context.step,
                system=context.system_prompt(DEFAULT_SYSTEM_PROMPT),
            )
        except asyncio.CancelledError:
            context.mark_failed("cancelled")
            raise
        except Exception:
            logger.exception("LLM call failed at step %d", context.step)
            context.mark_failed("llm_error")
            return

        # [observe] 把 assistant 的完整 content 原样追加进上下文
        context.add_assistant_message(response.content)

        # [act] 依次执行工具；失败也变成 tool_result 喂回模型，循环继续
        if response.stop_reason == "tool_use":
            for tool_call in response.tool_calls:
                result = await invoke_tool(
                    self._registry,
                    tool_call,
                    self._bus,
                    context.run_id,
                    permission_manager=self._permission_manager,
                    session_id=self._session_id,
                )
                context.add_tool_result(tool_call.id, result.content, is_error=result.is_error)
        elif response.stop_reason == "max_tokens" and response.tool_calls:
            # 输出被 token 上限截断：工具参数可能不完整，不能执行。
            # 但 assistant 消息里已经带了 tool_use，必须补 tool_result 保持配对。
            for tool_call in response.tool_calls:
                context.add_tool_result(
                    tool_call.id,
                    "Error: output token limit reached before this tool call could be "
                    "completed. Please break the task into smaller steps and try again.",
                    is_error=True,
                )

        # 终止判断：end_turn 优先于 max_steps
        if response.stop_reason == "end_turn":
            context.result = response.text or ""
            context.mark_success()
        elif response.stop_reason != "tool_use":
            # max_tokens / refusal / stop_sequence 等：工具调用可能被截断，不执行
            logger.warning(
                "unexpected stop_reason %r at step %d", response.stop_reason, context.step
            )
            context.mark_failed("unexpected_stop_reason")
        elif context.step >= context.max_steps:
            context.mark_failed("exceeded_max_steps")

        # 工具结果追加完毕（messages 末尾为 user）且 run 继续时，检查是否需要压缩。
        if (
            not context.is_done()
            and response.stop_reason == "tool_use"
            and self._compactor is not None
            and self._compact_threshold > 0
            and response.usage is not None
            and response.usage.context_pct >= self._compact_threshold
        ):
            try:
                await self._compactor.compact(context, self._provider)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "auto compaction failed at step %d; continuing", context.step
                )

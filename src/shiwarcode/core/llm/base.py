from typing import Any, Protocol

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.llm.types import LlmResponse

# 没有会话笔记时的默认 system prompt；provider 和 loop 共用同一份
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Use the available tools to complete the user's goal. "
    "When the goal is fully achieved, respond with a final answer and do not call any more tools."
)


# LLM 后端的抽象接口；S4 的路由层会换掉具体实现
class LLMProvider(Protocol):
    # 流式调用 LLM 并发布进度事件，返回完整响应
    # step 是当前在 agent 循环里的第几步，只为 trace 定位用；system 不传时用默认提示
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse: ...

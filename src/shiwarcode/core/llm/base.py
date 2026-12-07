from typing import Any, Protocol

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.llm.types import LlmResponse


# LLM 后端的抽象接口；S4 的路由层会换掉具体实现
class LLMProvider(Protocol):
    # 流式调用 LLM 并发布进度事件，返回完整响应
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
    ) -> LlmResponse: ...

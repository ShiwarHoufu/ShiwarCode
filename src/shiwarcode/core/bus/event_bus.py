import logging
from collections.abc import Awaitable, Callable

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# 事件处理函数：接收一个事件，不返回任何东西
type EventHandler = Callable[[BaseModel], Awaitable[None]]


class EventBus:
    def __init__(self) -> None:
        self._subscribers: list[EventHandler] = []

    # 注册一个事件处理函数
    def subscribe(self, handler: EventHandler) -> None:
        self._subscribers.append(handler)

    # 按注册顺序依次调用所有订阅者；某个订阅者出错只记日志，不影响其它订阅者
    async def publish(self, event: BaseModel) -> None:
        for handler in self._subscribers:
            try:
                await handler(event)
            except Exception:
                logger.exception("event handler failed for %s", type(event).__name__)

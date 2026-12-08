import asyncio
import fnmatch
import logging
import uuid
from dataclasses import dataclass

from pydantic import BaseModel

from shiwarcode.core.bus.envelope import EventPushEnvelope

logger = logging.getLogger(__name__)

_DRAIN_TIMEOUT = 5.0  # 客户端这么久都读不走数据，就当作死连接摘掉


# 事件类型是否命中订阅的 topic 列表（fnmatch 模式，如 "run.*"、"llm.token"）
def matches_topic(event_type: str, topics: list[str]) -> bool:
    return any(fnmatch.fnmatch(event_type, pattern) for pattern in topics)


@dataclass
class _Subscription:
    sub_id: str
    writer: asyncio.StreamWriter
    topics: list[str]


class IpcEventBroadcaster:
    def __init__(self) -> None:
        self._subscriptions: list[_Subscription] = []

    # 登记一个客户端连接，返回 subscription_id
    def subscribe(self, writer: asyncio.StreamWriter, topics: list[str]) -> str:
        sub_id = f"sub-{uuid.uuid4().hex[:8]}"
        self._subscriptions.append(_Subscription(sub_id=sub_id, writer=writer, topics=topics))
        return sub_id

    # 移除指定连接的所有订阅；连接断开时由 SocketServer 的 on_disconnect 调用
    def unsubscribe(self, writer: asyncio.StreamWriter) -> None:
        self._subscriptions = [s for s in self._subscriptions if s.writer is not writer]

    # 把事件推给所有 topic 命中的订阅者；写失败的连接先收集，最后统一移除
    async def handle(self, event: BaseModel) -> None:
        event_dict = event.model_dump(mode="json")
        event_type: str = event_dict.get("type", "")
        dead: list[asyncio.StreamWriter] = []

        for sub in list(self._subscriptions):
            if not matches_topic(event_type, sub.topics):
                continue
            try:
                envelope = EventPushEnvelope(event=event_dict)
                # drain() 在客户端不读 socket 时会一直等；不设超时的话，
                # 这里是在 EventBus.publish 里，整个 agent 循环都会被它卡住
                async with asyncio.timeout(_DRAIN_TIMEOUT):
                    sub.writer.write(envelope.model_dump_json().encode() + b"\n")
                    await sub.writer.drain()
            except (OSError, TimeoutError):
                logger.debug("dropping subscription %s: writer is not writable", sub.sub_id)
                dead.append(sub.writer)

        for writer in dead:
            self.unsubscribe(writer)

import logging

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.event_bus import EventBus, EventHandler


class _Ping(BaseModel):
    n: int


# 把收到的事件原样收集起来的订阅者
def _collector(sink: list[BaseModel]) -> EventHandler:
    async def handle(event: BaseModel) -> None:
        sink.append(event)

    return handle


# 用绑定方法做订阅者（EventWriter.handle 就是这种）
class _Recorder:
    def __init__(self) -> None:
        self.events: list[BaseModel] = []

    async def handle(self, event: BaseModel) -> None:
        self.events.append(event)


async def test_publish_without_subscribers_is_noop() -> None:
    await EventBus().publish(_Ping(n=1))


async def test_publish_calls_subscribers_in_registration_order() -> None:
    order: list[str] = []

    async def first(event: BaseModel) -> None:
        order.append("first")

    async def second(event: BaseModel) -> None:
        order.append("second")

    bus = EventBus()
    bus.subscribe(first)
    bus.subscribe(second)
    await bus.publish(_Ping(n=1))
    assert order == ["first", "second"]


async def test_publish_passes_the_event_to_every_subscriber() -> None:
    a: list[BaseModel] = []
    b: list[BaseModel] = []
    bus = EventBus()
    bus.subscribe(_collector(a))
    bus.subscribe(_collector(b))
    event = _Ping(n=1)
    await bus.publish(event)
    assert a == [event]
    assert b == [event]


async def test_failing_subscriber_does_not_break_the_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    received: list[BaseModel] = []

    async def failing(event: BaseModel) -> None:
        raise RuntimeError("boom")

    bus = EventBus()
    bus.subscribe(failing)
    bus.subscribe(_collector(received))
    with caplog.at_level(logging.ERROR, logger="shiwarcode.core.bus.event_bus"):
        await bus.publish(_Ping(n=1))
    assert len(received) == 1
    assert "boom" in caplog.text


async def test_unsubscribe_removes_only_that_handler() -> None:
    order: list[str] = []

    async def first(event: BaseModel) -> None:
        order.append("first")

    async def second(event: BaseModel) -> None:
        order.append("second")

    bus = EventBus()
    bus.subscribe(first)
    bus.subscribe(second)
    bus.unsubscribe(first)
    await bus.publish(_Ping(n=1))
    assert order == ["second"]


async def test_unsubscribe_unknown_or_already_removed_handler_is_silent() -> None:
    received: list[BaseModel] = []
    bus = EventBus()
    handler = _collector(received)

    bus.unsubscribe(handler)  # 从没注册过：不抛
    bus.subscribe(handler)
    bus.unsubscribe(handler)
    bus.unsubscribe(handler)  # 重复移除：不抛

    await bus.publish(_Ping(n=1))
    assert received == []


async def test_unsubscribe_works_with_bound_methods() -> None:
    # recorder.handle 每次取到的是新的绑定方法对象，移除要按相等而不是按同一对象来匹配
    recorder = _Recorder()
    bus = EventBus()
    bus.subscribe(recorder.handle)
    bus.unsubscribe(recorder.handle)
    await bus.publish(_Ping(n=1))
    assert recorder.events == []

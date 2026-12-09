import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.envelope import SESSION_BUSY, SESSION_CLOSED, SESSION_NOT_FOUND, RpcError
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.session.manager import SessionManager
from shiwarcode.core.session.model import Session
from shiwarcode.core.session.store import SessionStore


# 收集总线上发布的事件，便于断言顺序
class _Collector:
    def __init__(self) -> None:
        self.events: list[BaseModel] = []

    async def handle(self, event: BaseModel) -> None:
        self.events.append(event)

    # 返回事件 type 列表
    def types(self) -> list[str]:
        return [str(e.model_dump()["type"]) for e in self.events]


# 假 runner：把一轮 assistant 回复写回 thread，并记录拿到的参数
class _FakeRunner:
    def __init__(self, *, exc: BaseException | None = None) -> None:
        self._exc = exc
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False
        self.seen: dict[str, Any] = {}

    # 模拟一轮 run：可选阻塞，结束后追加 assistant 消息
    async def run(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        session: Session | None = None,
        store: SessionStore | None = None,
    ) -> None:
        self.seen = {"goal": goal, "run_id": run_id, "session": session, "store": store}
        self.started.set()
        if self.block:
            await self.release.wait()
        if self._exc is not None:
            raise self._exc
        assert session is not None and store is not None and run_id is not None
        store.append_messages(
            session.id,
            [{"role": "assistant", "content": [{"type": "text", "text": f"done {goal}"}]}],
            run_id,
        )


def _manager(
    tmp_path: Path, runner: _FakeRunner | None = None
) -> tuple[SessionManager, _Collector]:
    bus = EventBus()
    collector = _Collector()
    bus.subscribe(collector.handle)
    fake = runner or _FakeRunner()
    return SessionManager(SessionStore(tmp_path), lambda: fake, bus), collector


def _rpc_code(exc_info: pytest.ExceptionInfo[RpcError]) -> int:
    return exc_info.value.code


# create 写 meta、置 active 并发布 session.created
async def test_create_writes_meta_and_event(tmp_path: Path) -> None:
    manager, collector = _manager(tmp_path)

    session = await manager.create("chat", "标题")

    assert session.status == "active"
    assert session.id.startswith("sess-")
    assert manager._store.read_meta(session.id).title == "标题"
    assert collector.types() == ["session.created"]


# chat 一轮后进入 waiting_for_input，thread 里有本轮 user 和 assistant
async def test_chat_turn_writes_thread_and_waits(tmp_path: Path) -> None:
    runner = _FakeRunner()
    manager, collector = _manager(tmp_path, runner)

    session = await manager.create("chat")
    run_id = await manager.send_message(session.id, "hello")

    meta = manager._store.read_meta(session.id)
    assert meta.status == "waiting_for_input"
    assert meta.run_ids == [run_id]
    assert meta.title == "hello"
    assert manager._store.read_messages(session.id) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "done hello"}]},
    ]
    assert runner.seen["run_id"] == run_id
    assert runner.seen["session"] is session
    assert collector.types() == [
        "session.created",
        "session.message_received",
        "session.waiting_for_input",
    ]


# one_shot 单轮后自动 closed
async def test_one_shot_auto_closes(tmp_path: Path) -> None:
    manager, collector = _manager(tmp_path)

    session = await manager.create("one_shot")
    await manager.send_message(session.id, "hello")

    assert manager._store.read_meta(session.id).status == "closed"
    assert collector.types()[-1] == "session.closed"


# 从 waiting 状态发第二条消息会发布 session.resumed，并把两轮都留在 thread 里
async def test_second_turn_resumes_and_keeps_history(tmp_path: Path) -> None:
    manager, collector = _manager(tmp_path)
    session = await manager.create("chat")

    await manager.send_message(session.id, "first")
    await manager.send_message(session.id, "second")

    run_ids = manager._store.read_meta(session.id).run_ids
    assert len(run_ids) == 2
    assert run_ids[0] != run_ids[1]
    messages = manager._store.read_messages(session.id)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert collector.types().count("session.resumed") == 1
    assert collector.types()[-2:] == ["session.message_received", "session.waiting_for_input"]


# 标题只取首条消息前 40 字
async def test_title_is_truncated_to_40_chars(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    session = await manager.create("chat")

    await manager.send_message(session.id, "x" * 60)

    assert manager._store.read_meta(session.id).title == "x" * 40


# 不存在的 session_id 在 send / close / get_history 上都返回 SESSION_NOT_FOUND
async def test_missing_session_raises_not_found(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)

    with pytest.raises(RpcError) as send_exc:
        await manager.send_message("sess-missing", "hi")
    with pytest.raises(RpcError) as close_exc:
        await manager.close("sess-missing")
    with pytest.raises(RpcError) as history_exc:
        await manager.get_history("sess-missing")

    assert _rpc_code(send_exc) == SESSION_NOT_FOUND
    assert _rpc_code(close_exc) == SESSION_NOT_FOUND
    assert _rpc_code(history_exc) == SESSION_NOT_FOUND


# 已关闭的 session 拒绝新消息；重复 close 是幂等的，只发一次 session.closed
async def test_closed_session_rejects_message_and_close_is_idempotent(tmp_path: Path) -> None:
    manager, collector = _manager(tmp_path)
    session = await manager.create("chat")
    await manager.close(session.id)
    await manager.close(session.id)

    with pytest.raises(RpcError) as exc_info:
        await manager.send_message(session.id, "again")

    assert _rpc_code(exc_info) == SESSION_CLOSED
    assert collector.types().count("session.closed") == 1


# 同一 session 的 run 还没结束：第二个消息和 close 都返回 SESSION_BUSY
async def test_busy_session_rejects_concurrent_send_and_close(tmp_path: Path) -> None:
    runner = _FakeRunner()
    runner.block = True
    manager, _ = _manager(tmp_path, runner)
    session = await manager.create("chat")

    first = asyncio.create_task(manager.send_message(session.id, "first"))
    await asyncio.wait_for(runner.started.wait(), timeout=5.0)

    with pytest.raises(RpcError) as send_exc:
        await manager.send_message(session.id, "second")
    with pytest.raises(RpcError) as close_exc:
        await manager.close(session.id)

    runner.release.set()
    assert await first == manager._store.read_meta(session.id).run_ids[0]
    assert _rpc_code(send_exc) == SESSION_BUSY
    assert _rpc_code(close_exc) == SESSION_BUSY


# runner 抛异常时仍把 session 置回 waiting 并发结尾事件，异常本身继续向上抛
async def test_runner_error_still_ends_the_turn(tmp_path: Path) -> None:
    runner = _FakeRunner(exc=RuntimeError("boom"))
    manager, collector = _manager(tmp_path, runner)
    session = await manager.create("chat")

    with pytest.raises(RuntimeError, match="boom"):
        await manager.send_message(session.id, "hello")

    assert manager._store.read_meta(session.id).status == "waiting_for_input"
    assert collector.types()[-1] == "session.waiting_for_input"


# 显式传入的 run_id 会被沿用并写进 meta
async def test_explicit_run_id_is_used(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    session = await manager.create("chat")

    assert await manager.send_message(session.id, "hello", run_id="run-fixed") == "run-fixed"
    assert manager._store.read_meta(session.id).run_ids == ["run-fixed"]


# get_history 返回修复后的 Anthropic messages
async def test_get_history_returns_messages(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    session = await manager.create("chat")
    await manager.send_message(session.id, "hello")

    assert await manager.get_history(session.id) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "done hello"}]},
    ]

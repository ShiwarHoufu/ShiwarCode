import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol

from shiwarcode.core.bus.envelope import (
    SESSION_BUSY,
    SESSION_CLOSED,
    SESSION_NOT_FOUND,
    RpcError,
)
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import (
    SessionClosedEvent,
    SessionCreatedEvent,
    SessionMessageReceivedEvent,
    SessionResumedEvent,
    SessionWaitingForInputEvent,
)
from shiwarcode.core.runs import new_run_id
from shiwarcode.core.session.model import Session, SessionMode, new_session_id
from shiwarcode.core.session.store import SessionStore


# 一轮 run 的执行入口；AgentRunner 结构上满足它，单元测试注入更轻的假实现
class Runner(Protocol):
    # 执行一轮 run；会话模式下由 runner 读取历史并回写 thread
    async def run(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        session: Session | None = None,
        store: SessionStore | None = None,
    ) -> Any: ...


# 返回当前 UTC 时间的 ISO 8601 字符串，写进 meta.json
def _now() -> str:
    return datetime.now(UTC).isoformat()


class SessionManager:
    # 初始化会话管理器：文件存储、runner 工厂、事件总线
    def __init__(
        self,
        store: SessionStore,
        runner_factory: Callable[[], Runner],
        bus: EventBus,
    ) -> None:
        self._store = store
        self._runner_factory = runner_factory
        self._bus = bus
        self._sessions: dict[str, Session] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    # 创建新 session，写入 meta.json 并发布 session.created
    async def create(self, mode: SessionMode, title: str = "") -> Session:
        sid = new_session_id()
        ts = _now()
        session = Session(
            id=sid,
            mode=mode,
            status="active",
            title=title,
            created_at=ts,
            updated_at=ts,
            run_ids=[],
        )
        self._sessions[sid] = session
        self._locks[sid] = asyncio.Lock()
        self._store.write_meta(session)
        await self._bus.publish(SessionCreatedEvent(session_id=sid, mode=mode))
        return session

    # 处理一条用户消息：追加 thread、启动一轮 run、结束后迁移状态
    async def send_message(
        self, sid: str, content: str, *, run_id: str | None = None
    ) -> str:
        session = self._get_session(sid)
        lock = self._locks[sid]
        if lock.locked():
            raise RpcError(SESSION_BUSY, "session busy")

        async with lock:
            if session.status == "closed":
                raise RpcError(SESSION_CLOSED, "session already closed")

            if session.status == "waiting_for_input":
                await self._bus.publish(SessionResumedEvent(session_id=sid))

            session.status = "active"
            self._store.append_message(sid, "user", content)
            await self._bus.publish(
                SessionMessageReceivedEvent(session_id=sid, content=content)
            )

            if not session.title:
                session.title = content[:40]

            run_id = run_id or new_run_id()
            session.run_ids.append(run_id)
            session.updated_at = _now()
            self._store.write_meta(session)

            try:
                await self._runner_factory().run(
                    content,
                    run_id=run_id,
                    session=session,
                    store=self._store,
                )
            finally:
                # run 失败或取消也要给客户端一个结尾事件，否则 TUI 会一直停在 busy
                session.updated_at = _now()
                if session.mode == "one_shot":
                    session.status = "closed"
                    self._store.write_meta(session)
                    await self._bus.publish(SessionClosedEvent(session_id=sid))
                else:
                    session.status = "waiting_for_input"
                    self._store.write_meta(session)
                    await self._bus.publish(
                        SessionWaitingForInputEvent(session_id=sid, last_run_id=run_id)
                    )

            return run_id

    # 关闭 session；重复关闭是幂等的，不重复发事件
    async def close(self, sid: str) -> None:
        session = self._get_session(sid)
        lock = self._locks[sid]
        if lock.locked():
            raise RpcError(SESSION_BUSY, "session busy")

        async with lock:
            if session.status == "closed":
                return
            session.status = "closed"
            session.updated_at = _now()
            self._store.write_meta(session)
            await self._bus.publish(SessionClosedEvent(session_id=sid))

    # 读取指定 session 的完整对话历史（Anthropic messages 格式）
    async def get_history(self, sid: str) -> list[dict[str, Any]]:
        self._get_session(sid)
        return self._store.read_messages(sid)

    # 从内存索引取 session；不存在时抛结构化错误
    def _get_session(self, sid: str) -> Session:
        session = self._sessions.get(sid)
        if session is None:
            raise RpcError(SESSION_NOT_FOUND, "session not found")
        return session

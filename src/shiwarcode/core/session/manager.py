import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from shiwarcode.core.bus.envelope import (
    COMPACTION_FAILED,
    CONFIG_ERROR,
    SESSION_BUSY,
    SESSION_CLOSED,
    SESSION_NOT_FOUND,
    RpcError,
)
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import (
    ContextCompactedEvent,
    SessionClosedEvent,
    SessionCreatedEvent,
    SessionMessageReceivedEvent,
    SessionResumedEvent,
    SessionWaitingForInputEvent,
    SkillInvokedEvent,
)
from shiwarcode.core.compact.compactor import SUMMARY_ACK, Compactor
from shiwarcode.core.llm.base import LLMProvider
from shiwarcode.core.runs import new_run_id
from shiwarcode.core.session.model import Session, SessionMode, new_session_id
from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.skills.loader import SkillError, SkillLoader

if TYPE_CHECKING:
    from shiwarcode.core.bus.commands import SessionCompactResult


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
        system_prompt_override: str | None = None,
        tool_whitelist: list[str] | None = None,
        workspace_root: Path | None = None,
    ) -> Any: ...


# 返回当前 UTC 时间的 ISO 8601 字符串，写进 meta.json
def _now() -> str:
    return datetime.now(UTC).isoformat()


class SessionManager:
    # 初始化会话管理器：文件存储、runner 工厂、事件总线、手动压缩用的 provider 工厂
    def __init__(
        self,
        store: SessionStore,
        runner_factory: Callable[[], Runner],
        bus: EventBus,
        provider_factory: Callable[[], LLMProvider] | None = None,
        skill_loader: SkillLoader | None = None,
    ) -> None:
        self._store = store
        self._runner_factory = runner_factory
        self._bus = bus
        self._provider_factory = provider_factory
        # 测试注入优先；生产环境按每个 session 的 workspace_root 现造 loader
        self._skill_loader = skill_loader
        self._sessions: dict[str, Session] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    # 创建新 session，写入 meta.json 并发布 session.created
    async def create(
        self,
        mode: SessionMode,
        title: str = "",
        *,
        workspace_root: Path | None = None,
    ) -> Session:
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
            workspace_root=str(workspace_root) if workspace_root is not None else None,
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
            run_id = run_id or new_run_id()

            # 斜杠命令命中 skill 时，展开成 system prompt override + 工具白名单；
            # 原始 `/name args` 仍然写进 thread，便于人读和审计
            system_prompt_override: str | None = None
            tool_whitelist: list[str] | None = None
            skill_name: str | None = None
            arguments = ""
            if content.startswith("/"):
                name, _, rest = content[1:].partition(" ")
                arguments = rest.strip()
                try:
                    skill = self._skill_loader_for(session).resolve(name)
                except SkillError:
                    skill = None
                if skill is not None:
                    skill_name = skill.name
                    system_prompt_override = skill.render(arguments)
                    tool_whitelist = list(skill.allowed_tools) or None

            self._store.append_message(sid, "user", content)
            await self._bus.publish(
                SessionMessageReceivedEvent(session_id=sid, content=content)
            )

            if not session.title:
                session.title = content[:40]

            session.run_ids.append(run_id)
            session.updated_at = _now()
            self._store.write_meta(session)

            if skill_name is not None:
                await self._bus.publish(
                    SkillInvokedEvent(
                        session_id=sid,
                        run_id=run_id,
                        skill_name=skill_name,
                        arguments=arguments,
                    )
                )

            try:
                await self._runner_factory().run(
                    content,
                    run_id=run_id,
                    session=session,
                    store=self._store,
                    system_prompt_override=system_prompt_override,
                    tool_whitelist=tool_whitelist,
                    workspace_root=(
                        Path(session.workspace_root) if session.workspace_root else None
                    ),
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

    # 手动压缩：锁内读历史、调 LLM 生成摘要、原子重写 thread，并发布 context.compacted
    async def compact(self, sid: str, focus: str = "") -> "SessionCompactResult":
        # 局部导入：commands → session.model 会触发本包 __init__，模块级导入会形成循环
        from shiwarcode.core.bus.commands import SessionCompactResult

        session = self._get_session(sid)
        lock = self._locks[sid]
        if lock.locked():
            raise RpcError(SESSION_BUSY, "session busy")

        async with lock:
            if session.status == "closed":
                raise RpcError(SESSION_CLOSED, "session already closed")
            if self._provider_factory is None:
                raise RpcError(CONFIG_ERROR, "LLM provider is not configured for compaction")
            try:
                provider = self._provider_factory()
            except RuntimeError as exc:
                raise RpcError(CONFIG_ERROR, str(exc)) from exc

            messages = self._store.read_messages(sid)
            if not messages:
                raise RpcError(COMPACTION_FAILED, "session has no messages to compact")

            compactor = Compactor(
                self._bus,
                summary_dir=self._store.session_dir(sid),
                session_id=sid,
            )
            result = await compactor.compact_messages(
                messages, provider, focus=focus, run_id="compact"
            )
            if result is None:
                raise RpcError(
                    COMPACTION_FAILED, "compaction failed or returned an empty summary"
                )

            new_messages = [
                {"role": "user", "content": result.summary_text},
                {"role": "assistant", "content": SUMMARY_ACK},
            ]
            try:
                self._store.write_compacted(sid, new_messages)
            except OSError as exc:
                raise RpcError(
                    COMPACTION_FAILED, f"failed to write compacted thread: {exc}"
                ) from exc
            compactor.write_summary(result.summary_text)

            await self._bus.publish(
                ContextCompactedEvent(
                    session_id=sid,
                    run_id="",
                    original_tokens=result.original_token_estimate,
                    summary_tokens=result.summary_tokens,
                    trigger="manual",
                )
            )
            return SessionCompactResult(
                summary_tokens=result.summary_tokens,
                saved_tokens=max(
                    0, result.original_token_estimate - result.summary_tokens
                ),
            )

    # 读取指定 session 的完整对话历史（Anthropic messages 格式）
    async def get_history(self, sid: str) -> list[dict[str, Any]]:
        self._get_session(sid)
        return self._store.read_messages(sid)

    # 按 session 绑定的 workspace 取项目 skill 目录；没有绑定时回退到 cwd
    def _skill_loader_for(self, session: Session) -> SkillLoader:
        if self._skill_loader is not None:  # 测试注入优先
            return self._skill_loader
        root = Path(session.workspace_root) if session.workspace_root else Path.cwd()
        return SkillLoader(project_dir=root / ".shiwar" / "skills")

    # 从内存索引取 session；不存在时抛结构化错误
    def _get_session(self, sid: str) -> Session:
        session = self._sessions.get(sid)
        if session is None:
            raise RpcError(SESSION_NOT_FOUND, "session not found")
        return session

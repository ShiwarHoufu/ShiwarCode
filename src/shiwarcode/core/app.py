import asyncio
import json
import logging
import signal
import sys
import time
from collections.abc import Awaitable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

import shiwarcode
from shiwarcode.core.bus.commands import (
    AgentRunCommand,
    AgentRunResult,
    EventSubscribeCommand,
    EventSubscribeResult,
    PermissionRespondCommand,
    PermissionRespondResult,
    PingCommand,
    PongResult,
    SessionCloseCommand,
    SessionCloseResult,
    SessionCompactCommand,
    SessionCompactResult,
    SessionCreateCommand,
    SessionCreateResult,
    SessionGetHistoryCommand,
    SessionGetHistoryResult,
    SessionSendMessageCommand,
    SessionSendMessageResult,
    SkillInfo,
    SkillListCommand,
    SkillListResult,
)
from shiwarcode.core.bus.envelope import (
    CONFIG_ERROR,
    RUN_IN_PROGRESS,
    SESSION_BUSY,
    EventPushEnvelope,
    RpcError,
)
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import RunFinishedEvent
from shiwarcode.core.config import Settings, get_config
from shiwarcode.core.llm.base import LLMProvider
from shiwarcode.core.logging_setup import setup_logging
from shiwarcode.core.mcp.server import McpServerManager
from shiwarcode.core.permissions.manager import PermissionManager
from shiwarcode.core.runner import AgentRunner, build_provider
from shiwarcode.core.runs import events_file, new_run_id
from shiwarcode.core.session import SessionManager, SessionStore
from shiwarcode.core.skills.loader import SkillLoader
from shiwarcode.core.trace.provider import TracingProvider
from shiwarcode.core.trace.record import TraceRecord
from shiwarcode.core.trace.writer import TraceWriter
from shiwarcode.core.transport.ipc_broadcaster import IpcEventBroadcaster, matches_topic
from shiwarcode.core.transport.socket_server import SocketServer
from shiwarcode.core.workspace import resolve_workspace_root

logger = logging.getLogger(__name__)


# 取连接来源 IP；peername 正常是 (host, port) 或 IPv6 的 (host, port, flow, scope)
def _peer_ip(writer: asyncio.StreamWriter | None) -> str | None:
    if writer is None:  # 测试直接调用 handler 时没有连接，按本机处理
        return None
    peer = writer.get_extra_info("peername")
    if isinstance(peer, tuple) and peer:
        return str(peer[0])
    return None


class CoreApp:
    # config / provider 留空时用 get_config() 和 AgentRunner 自建的 provider；测试里注入
    def __init__(
        self,
        config: Settings | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        self._start_time = time.monotonic()
        self._config = config
        self._provider = provider
        # replay 走 handler，不启动服务器也会用到；run() 里按最终配置再校准一次
        self._runs_dir = (
            Path(config.runs_dir).expanduser()
            if config is not None
            else Path("~/.shiwar/runs").expanduser()
        )
        # 全局总线：run 的事件、事件落盘、IPC 广播都挂在这一条上
        self._bus = EventBus()
        self._broadcaster = IpcEventBroadcaster()
        self._bus.subscribe(self._broadcaster.handle)
        # trace 按配置创建，run() 里初始化；在那之前广播照常工作，只是不记时间线
        self._trace: TraceWriter | None = None
        # 会话管理器也只在 run() 里创建：它依赖 config / provider / trace
        self._sessions: SessionManager | None = None
        # 权限管理器同样在 run() 里创建：它依赖 config 里的超时和策略文件路径
        self._permissions: PermissionManager | None = None
        # MCP 连接在 run() 里建立，停机时统一关闭
        self._mcp_manager: McpServerManager | None = None
        # 全局单 run：事件还没有 run 级 scope，并发 run 会在客户端交错
        self._run_active = False
        self._running_tasks: set[asyncio.Task[Any]] = set()

    # EventBus 订阅者：把内部事件也写进 trace（layer=event）
    async def _trace_event_handler(self, event: BaseModel) -> None:
        assert self._trace is not None
        data = event.model_dump(mode="json")
        self._trace.emit(
            TraceRecord(
                ts=datetime.now(UTC),
                direction="CORE",
                layer="event",
                kind="event",
                run_id=data.get("run_id"),
                data=data,
            )
        )

    # 取配置；run() 启动服务器之前一定已经就绪
    def _require_config(self) -> Settings:
        if self._config is None:
            raise RuntimeError("CoreApp.run() has not started yet")
        return self._config

    # 构造手动压缩用的 provider：优先用注入的，否则按配置新建；trace 开启时包一层
    def _compact_provider(self) -> LLMProvider:
        config = self._require_config()
        provider: LLMProvider = self._provider or build_provider(config)
        if self._trace is not None:
            return TracingProvider(
                provider,
                self._trace,
                include_payload=config.trace_include_llm_payload,
            )
        return provider

    # 处理 core.ping 请求，返回服务版本、运行时长和接收时间
    async def _ping_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> PongResult:
        cmd = PingCommand.model_validate(params)
        logger.debug("ping from %s", cmd.client)
        return PongResult(
            server_version=shiwarcode.__version__,
            uptime_ms=int((time.monotonic() - self._start_time) * 1000),
            received_at=datetime.now(UTC),
        )

    # 会话管理器就绪后才能处理会话命令；没启动服务器时直接报错
    def _require_sessions(self) -> SessionManager:
        if self._sessions is None:
            raise RuntimeError("CoreApp.run() has not started yet")
        return self._sessions

    # 抢占全局唯一的 run 槽位；已有 run 时用调用方指定的错误码拒绝
    def _reserve_run(self, code: int, message: str) -> None:
        if self._run_active:
            raise RpcError(code, message)
        self._run_active = True

    # 启动任务之前就失败时把槽位还回去
    def _release_run(self) -> None:
        if not self._running_tasks:
            self._run_active = False

    # 把一次会话消息的执行丢进后台 task，并登记到 _running_tasks
    def _launch(self, run: Awaitable[Any], run_id: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(self._run_guarded(run, run_id))
        self._running_tasks.add(task)
        task.add_done_callback(self._on_run_done)
        return task

    # run 结束时释放槽位；后台 task 的异常取出来，避免 never retrieved 警告
    def _on_run_done(self, task: asyncio.Task[Any]) -> None:
        self._running_tasks.discard(task)
        if not self._running_tasks:
            self._run_active = False
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None and not isinstance(exc, RpcError):
            logger.warning("run task failed: %s", exc)

    # 启动一次 agent run：内部创建 one_shot 会话，立即返回 run_id
    async def _agent_run_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> AgentRunResult:
        cmd = AgentRunCommand.model_validate(params)
        config = self._require_config()
        # 先校验 root 再抢 run 槽位：校验失败不能占着全局唯一槽位
        root = resolve_workspace_root(
            cmd.workspace_root,
            default=Path.cwd(),
            peer_ip=_peer_ip(writer),
            allow_remote=config.allow_remote_workspace,
        )

        # 前置校验：AgentRunner 缺 key 会在任何事件之前抛错，放进后台 task 就没人知道了
        key = config.deepseek_api_key
        if key is None or not key.get_secret_value():
            raise RpcError(
                CONFIG_ERROR,
                "SHIWAR_DEEPSEEK_API_KEY is not set "
                "(apply for a key at https://platform.deepseek.com)",
            )

        self._reserve_run(RUN_IN_PROGRESS, "a run is already in progress")
        try:
            sessions = self._require_sessions()
            session = await sessions.create(
                mode="one_shot", title=cmd.goal[:40], workspace_root=root
            )
            run_id = new_run_id()
            self._launch(
                sessions.send_message(session.id, cmd.goal, run_id=run_id), run_id
            )
        except BaseException:
            self._release_run()
            raise
        return AgentRunResult(run_id=run_id)

    # 创建 chat / one_shot 会话，返回 session_id
    async def _session_create_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> SessionCreateResult:
        cmd = SessionCreateCommand.model_validate(params)
        root = resolve_workspace_root(
            cmd.workspace_root,
            default=Path.cwd(),
            peer_ip=_peer_ip(writer),
            allow_remote=self._require_config().allow_remote_workspace,
        )
        session = await self._require_sessions().create(
            mode=cmd.mode, title=cmd.title, workspace_root=root
        )
        return SessionCreateResult(session_id=session.id, status=session.status)

    # 向会话发消息；整轮 run 结束后才返回 run_id
    async def _session_send_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> SessionSendMessageResult:
        cmd = SessionSendMessageCommand.model_validate(params)
        self._reserve_run(SESSION_BUSY, "another run is in progress")
        run_id = new_run_id()
        try:
            sessions = self._require_sessions()
            task = self._launch(
                sessions.send_message(cmd.session_id, cmd.content, run_id=run_id), run_id
            )
        except BaseException:
            self._release_run()
            raise
        await task
        return SessionSendMessageResult(run_id=run_id)

    # 返回会话的完整 Anthropic messages 历史
    async def _session_history_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> SessionGetHistoryResult:
        cmd = SessionGetHistoryCommand.model_validate(params)
        messages = await self._require_sessions().get_history(cmd.session_id)
        return SessionGetHistoryResult(messages=messages)

    # 接收客户端权限审批响应，resolve 对应挂起的 Future
    async def _permission_respond_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> PermissionRespondResult:
        cmd = PermissionRespondCommand.model_validate(params)
        if self._permissions is None:
            logger.error("permission.respond: PermissionManager not initialized")
            return PermissionRespondResult(ok=False)
        logger.info(
            "permission.respond tool_use_id=%s decision=%s", cmd.tool_use_id, cmd.decision
        )
        self._permissions.respond(cmd.tool_use_id, cmd.decision)
        return PermissionRespondResult()

    # 手动压缩 session thread；会话锁保证不会和 run 并发读写
    async def _session_compact_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> SessionCompactResult:
        cmd = SessionCompactCommand.model_validate(params)
        return await self._require_sessions().compact(cmd.session_id, cmd.focus)

    # 返回 core 当前能看到的 skill 列表（项目 > 用户 > 内建，同名已去重）
    async def _skill_list_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> SkillListResult:
        cmd = SkillListCommand.model_validate(params)
        root = resolve_workspace_root(
            cmd.workspace_root,
            default=Path.cwd(),
            peer_ip=_peer_ip(writer),
            allow_remote=self._require_config().allow_remote_workspace,
        )
        loader = SkillLoader(project_dir=root / ".shiwar" / "skills")
        skills = [
            SkillInfo(
                name=skill.name,
                description=skill.description,
                allowed_tools=list(skill.allowed_tools),
                source=skill.source,
            )
            for skill in loader.list_all()
        ]
        return SkillListResult(skills=skills)

    # 关闭会话；先把该会话挂起的审批拒掉，避免 run 卡到超时
    async def _session_close_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> SessionCloseResult:
        cmd = SessionCloseCommand.model_validate(params)
        if self._permissions is not None:
            self._permissions.cancel_session(cmd.session_id)
        await self._require_sessions().close(cmd.session_id)
        return SessionCloseResult(status="closed")

    # 后台执行一次会话消息；崩溃时补发 run.finished，业务错误原样抛给调用方
    async def _run_guarded(self, run: Awaitable[Any], run_id: str) -> None:
        try:
            await run
        except (asyncio.CancelledError, RpcError):
            raise
        except Exception:
            logger.exception("run %s crashed before finishing", run_id)
            await self._bus.publish(
                RunFinishedEvent(run_id=run_id, status="failed", reason="internal_error", steps=0)
            )

    # 订阅事件：可选先回放某个 run 的历史事件，再接上实时流
    async def _subscribe_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> EventSubscribeResult:
        cmd = EventSubscribeCommand.model_validate(params)

        lines = self._read_replay_lines(cmd.replay_from_run, cmd.topics)
        # 读文件和注册订阅之间不能有 await：否则这期间产生的事件既不在回放里、也没进订阅
        sub_id = self._broadcaster.subscribe(writer, cmd.topics)
        for line in lines:
            writer.write(line.encode() + b"\n")
        if lines:
            await writer.drain()
        return EventSubscribeResult(subscription_id=sub_id, replayed_count=len(lines))

    # 同步读出某个 run 的 events.jsonl，按 topic 过滤，序列化成可以直接写出的行
    def _read_replay_lines(self, run_id: str | None, topics: list[str]) -> list[str]:
        if run_id is None:
            return []
        path = events_file(run_id, self._runs_dir)
        if not path.exists():
            return []

        lines: list[str] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("skipping malformed line in %s", path)
                continue
            if not isinstance(event, dict) or not matches_topic(event.get("type", ""), topics):
                continue
            lines.append(EventPushEnvelope(event=event).model_dump_json())
        return lines

    # 停机时取消所有在跑的 run：AgentRunner 会发 run.finished(cancelled) 并落盘
    async def _cancel_running(self) -> None:
        tasks = [task for task in self._running_tasks if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # 启动守护进程
    async def run(self) -> None:
        # 加载配置；初始化日志
        self._start_time = time.monotonic()
        config = self._config or get_config()
        self._config = config
        # 存储目录全局化：不随 daemon 启动目录变化
        self._runs_dir = Path(config.runs_dir).expanduser()
        setup_logging(config)

        # trace：按配置创建，写文件和订阅总线都要在服务器启动前完成
        if config.trace_enabled:
            self._trace = TraceWriter(Path(config.trace_file).expanduser())
            await self._trace.start()
            self._bus.subscribe(self._trace_event_handler)
            self._broadcaster.set_trace(self._trace)  # 广播时也记一条 push

        # 权限管理器：全局唯一，session 缓存按 session_id 区分，持久化策略启动时加载一次
        self._permissions = PermissionManager(
            policy_file=Path(config.permission_policy_file).expanduser(),
            timeout_s=config.permission_timeout_s,
        )
        logger.info(
            "permission: timeout_s=%.1f policy_file=%s",
            config.permission_timeout_s,
            config.permission_policy_file,
        )

        # MCP：启动时连接所有配置的 server；工具发现后由 runner 注入每次 run 的 registry
        self._mcp_manager = McpServerManager()
        if config.mcp_servers:
            logger.info("mcp: starting %d server(s)", len(config.mcp_servers))
            await self._mcp_manager.start_all(config.mcp_servers)

        # 会话管理器：每次 run 现造一个 AgentRunner，共享同一条总线、trace 和权限管理器
        self._sessions = SessionManager(
            SessionStore(
                Path(config.sessions_dir).expanduser(),
                tool_result_limit=config.compact_tool_result_limit,
                tool_result_keep=config.compact_tool_result_keep,
            ),
            runner_factory=lambda: AgentRunner(
                config,
                bus=self._bus,
                provider=self._provider,
                trace=self._trace,
                permission_manager=self._permissions,
                mcp_manager=self._mcp_manager,
                runs_dir=self._runs_dir,
            ),
            bus=self._bus,
            provider_factory=self._compact_provider,
        )

        # 创建TCP服务器并注册RPC方法
        server = SocketServer(
            config.host,
            config.port,
            on_disconnect=self._broadcaster.unsubscribe,
            trace=self._trace,
        )
        server.register("core.ping", self._ping_handler)
        server.register("agent.run", self._agent_run_handler)
        server.register("event.subscribe", self._subscribe_handler)
        server.register("session.create", self._session_create_handler)
        server.register("session.send_message", self._session_send_handler)
        server.register("session.get_history", self._session_history_handler)
        server.register("session.close", self._session_close_handler)
        server.register("session.compact", self._session_compact_handler)
        server.register("skill.list", self._skill_list_handler)
        server.register("permission.respond", self._permission_respond_handler)

        addr = await server.start()
        logger.info("shiwar-core %s listening addr=%s", shiwarcode.__version__, addr)
        logger.info("config: %s", config)

        # Ctrl+C 交给 asyncio.run（取消主任务）；这里只补平台各自能收到的退出信号
        shutdown = asyncio.Event()
        loop = asyncio.get_running_loop()
        if sys.platform != "win32":
            loop.add_signal_handler(signal.SIGTERM, shutdown.set)
        else:
            signal.signal(signal.SIGBREAK, lambda *_: loop.call_soon_threadsafe(shutdown.set))

        try:
            await shutdown.wait()
        except asyncio.CancelledError:
            pass  # Ctrl+C：主任务被 asyncio.run 取消（两个平台通用）
        finally:
            logger.info("shutting down")
            await self._cancel_running()
            if self._mcp_manager is not None:
                await self._mcp_manager.stop_all()
            await server.stop()
            if self._trace is not None:
                await self._trace.stop()  # 最后停：前面的收尾事件也记进去


# 同步入口：启动 CoreApp 事件循环
def run() -> None:
    asyncio.run(CoreApp().run())

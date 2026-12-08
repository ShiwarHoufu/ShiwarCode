import asyncio
import json
import logging
import signal
import sys
import time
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
    PingCommand,
    PongResult,
)
from shiwarcode.core.bus.envelope import (
    CONFIG_ERROR,
    RUN_IN_PROGRESS,
    EventPushEnvelope,
    RpcError,
)
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import RunFinishedEvent
from shiwarcode.core.config import Settings, get_config
from shiwarcode.core.llm.base import LLMProvider
from shiwarcode.core.logging_setup import setup_logging
from shiwarcode.core.runner import AgentRunner
from shiwarcode.core.runs import events_file, new_run_id
from shiwarcode.core.trace.record import TraceRecord
from shiwarcode.core.trace.writer import TraceWriter
from shiwarcode.core.transport.ipc_broadcaster import IpcEventBroadcaster, matches_topic
from shiwarcode.core.transport.socket_server import SocketServer

logger = logging.getLogger(__name__)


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
        # 全局总线：run 的事件、事件落盘、IPC 广播都挂在这一条上
        self._bus = EventBus()
        self._broadcaster = IpcEventBroadcaster()
        self._bus.subscribe(self._broadcaster.handle)
        # trace 按配置创建，run() 里初始化；在那之前广播照常工作，只是不记时间线
        self._trace: TraceWriter | None = None
        self._current_run_task: asyncio.Task[None] | None = None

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

    # 启动一次 agent run：立即返回 run_id，真正的执行丢给后台 task
    async def _agent_run_handler(
        self, params: dict[str, Any], writer: asyncio.StreamWriter
    ) -> AgentRunResult:
        cmd = AgentRunCommand.model_validate(params)
        config = self._require_config()

        # 前置校验：AgentRunner 缺 key 会在任何事件之前抛错，放进后台 task 就没人知道了
        key = config.deepseek_api_key
        if key is None or not key.get_secret_value():
            raise RpcError(
                CONFIG_ERROR,
                "SHIWAR_DEEPSEEK_API_KEY is not set "
                "(apply for a key at https://platform.deepseek.com)",
            )

        if self._current_run_task is not None and not self._current_run_task.done():
            raise RpcError(RUN_IN_PROGRESS, "a run is already in progress")

        run_id = new_run_id()
        runner = AgentRunner(
            config, bus=self._bus, provider=self._provider, trace=self._trace
        )
        self._current_run_task = asyncio.create_task(self._run_guarded(runner, cmd.goal, run_id))
        return AgentRunResult(run_id=run_id)

    # 后台执行一次 run；run 还没开始就崩了的话补发 run.finished，订阅的客户端不会挂死
    async def _run_guarded(self, runner: AgentRunner, goal: str, run_id: str) -> None:
        try:
            await runner.run(goal, run_id=run_id)
        except asyncio.CancelledError:
            raise  # AgentRunner 已经发过 run.finished(cancelled)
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
        path = events_file(run_id)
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

    # 停机时取消在跑的 run：AgentRunner 会发 run.finished(cancelled) 并落盘
    async def _cancel_current_run(self) -> None:
        task = self._current_run_task
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    # 启动守护进程
    async def run(self) -> None:
        # 加载配置；初始化日志
        self._start_time = time.monotonic()
        config = self._config or get_config()
        self._config = config
        setup_logging(config)

        # trace：按配置创建，写文件和订阅总线都要在服务器启动前完成
        if config.trace_enabled:
            self._trace = TraceWriter(Path(config.trace_file).expanduser())
            await self._trace.start()
            self._bus.subscribe(self._trace_event_handler)
            self._broadcaster.set_trace(self._trace)  # 广播时也记一条 push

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
            await self._cancel_current_run()
            await server.stop()
            if self._trace is not None:
                await self._trace.stop()  # 最后停：前面的收尾事件也记进去


# 同步入口：启动 CoreApp 事件循环
def run() -> None:
    asyncio.run(CoreApp().run())

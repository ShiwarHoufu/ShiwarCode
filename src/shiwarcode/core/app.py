import asyncio
import logging
import signal
import sys
import time
from datetime import UTC, datetime
from typing import Any

import shiwarcode
from shiwarcode.core.bus.commands import PingCommand, PongResult
from shiwarcode.core.config import get_config
from shiwarcode.core.logging_setup import setup_logging
from shiwarcode.core.transport.socket_server import SocketServer

logger = logging.getLogger(__name__)


class CoreApp:
    def __init__(self) -> None:
        self._start_time = time.monotonic()

    # 处理 core.ping 请求，返回服务版本、运行时长和接收时间
    async def _ping_handler(self, params: dict[str, Any]) -> PongResult:
        cmd = PingCommand.model_validate(params)
        logger.debug("ping from %s", cmd.client)
        return PongResult(
            server_version=shiwarcode.__version__,
            uptime_ms=int((time.monotonic() - self._start_time) * 1000),
            received_at=datetime.now(UTC),
        )

    # 启动守护进程：加载配置、初始化日志、启动 TCP 服务器，并等待退出信号
    async def run(self) -> None:
        self._start_time = time.monotonic()
        config = get_config()
        setup_logging(config)

        server = SocketServer(config.host, config.port)
        server.register("core.ping", self._ping_handler)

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
            await server.stop()


# 同步入口：启动 CoreApp 事件循环
def run() -> None:
    asyncio.run(CoreApp().run())

import asyncio
import errno
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ValidationError

from shiwarcode.core.bus.envelope import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    JsonRpcError,
    JsonRpcRequest,
    JsonRpcSuccess,
    RpcError,
    make_error,
)
from shiwarcode.core.trace.record import TraceRecord
from shiwarcode.core.trace.writer import TraceWriter
from shiwarcode.core.transport.peer import format_peer

logger = logging.getLogger(__name__)

# handler 除了 params 还拿到自己这条连接的 writer，方便它往回推消息
type CommandHandler = Callable[[dict[str, Any], asyncio.StreamWriter], Awaitable[Any]]

_MAX_LINE_BYTES = 1 * 1024 * 1024  # 单帧上限 1 MB


def _now() -> datetime:
    return datetime.now(UTC)


class SocketServer:
    def __init__(
        self,
        host: str,
        port: int,
        on_disconnect: Callable[[asyncio.StreamWriter], None] | None = None,
        trace: TraceWriter | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._on_disconnect = on_disconnect
        self._trace = trace
        self._handlers: dict[str, CommandHandler] = {}
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.StreamWriter] = set()
        # 每条命令一个 task：长 RPC 不能挡住同连接的后续命令
        self._handler_tasks: set[asyncio.Task[None]] = set()

    # 连接的标识，写进 trace 的 client_id；拿不到 peername 时给个占位
    @staticmethod
    def _client_id(writer: asyncio.StreamWriter) -> str:
        return format_peer(writer.get_extra_info("peername"))

    # 注册一个方法名对应的命令处理函数
    def register(self, method: str, handler: CommandHandler) -> None:
        self._handlers[method] = handler

    # 启动 TCP 服务器；端口已被占用时退出进程，返回实际监听地址
    async def start(self) -> str:
        try:
            self._server = await asyncio.start_server(
                self._handle_connection,
                host=self._host,
                port=self._port,
                limit=_MAX_LINE_BYTES,
            )
        except OSError as e:
            if e.errno != errno.EADDRINUSE and getattr(e, "winerror", None) != 10048:
                raise
            raise SystemExit(f"core already running at {self._host}:{self._port}") from e

        sockets = self._server.sockets or ()
        host, port = sockets[0].getsockname()[:2]
        return f"{host}:{port}"

    # 关闭服务器：停止接受新连接，关掉已有的连接，最多等待 2 秒
    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        # 不关的话，wait_closed()（3.12 起）会一直等这些连接的 handler 结束；
        # 客户端（比如 TUI）也收不到 EOF，不知道 core 已经停了
        for writer in list(self._connections):
            writer.close()
        # 还在跑的 handler 也要取消，否则它们会继续往已经关闭的连接写
        for task in list(self._handler_tasks):
            task.cancel()
        try:
            await asyncio.wait_for(self._server.wait_closed(), timeout=2.0)
        except TimeoutError:
            logger.warning("timed out waiting for the server to close")
        if self._handler_tasks:
            await asyncio.gather(*self._handler_tasks, return_exceptions=True)

    # 处理单个客户端连接，完成后关闭写流
    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        peer = writer.get_extra_info("peername", "<unknown>")
        logger.debug("client connected: %s", peer)
        self._connections.add(writer)
        try:
            await self._read_loop(reader, writer)
        except ConnectionError as e:
            logger.debug("client %s dropped the connection: %s", peer, e)
        finally:
            self._connections.discard(writer)
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
            except (TimeoutError, ConnectionError):
                pass
            logger.debug("client disconnected: %s", peer)
            if self._on_disconnect is not None:
                self._on_disconnect(writer)

    # 持续读取换行分隔的 JSON 行并逐行分发处理
    async def _read_loop(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while True:
            try:
                line = await reader.readline()
            except (asyncio.LimitOverrunError, ValueError):
                # readline() 超限时抛的是 ValueError（LimitOverrunError 只有 readuntil() 会抛）
                await self._send(writer, make_error(None, INVALID_REQUEST, "Request too large"))
                return

            if not line:
                return

            # 每条命令独立 task：session.send_message 这类长 RPC 返回值之前，
            # 同一连接上的 permission.respond 仍然要能被读进来
            task = asyncio.create_task(self._handle_line(line, writer))
            self._handler_tasks.add(task)
            task.add_done_callback(self._on_handler_done)

    # handler task 结束时清理并取走异常，避免 "Task exception was never retrieved"
    def _on_handler_done(self, task: asyncio.Task[None]) -> None:
        self._handler_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("command handler failed: %s", exc)

    # 解析单行 JSON-RPC 请求并调用对应 handler，将结果或错误写回客户端
    async def _handle_line(self, line: bytes, writer: asyncio.StreamWriter) -> None:
        try:
            raw: Any = json.loads(line)
        except ValueError as e:  # JSONDecodeError 和 UnicodeDecodeError 都是 ValueError
            await self._send(writer, make_error(None, PARSE_ERROR, f"Parse error: {e}"))
            return

        try:
            req = JsonRpcRequest.model_validate(raw)
        except ValidationError as e:
            await self._send(writer, make_error(None, INVALID_REQUEST, "Invalid Request", str(e)))
            return

        if self._trace is not None:
            self._trace.emit(
                TraceRecord(
                    ts=_now(),
                    direction="CLIENT→CORE",
                    layer="ipc",
                    kind="command",
                    client_id=self._client_id(writer),
                    data={"method": req.method, "id": req.id, "params": req.params},
                )
            )

        handler = self._handlers.get(req.method)
        if handler is None:
            await self._send(
                writer,
                make_error(req.id, METHOD_NOT_FOUND, f"Method not found: {req.method}"),
            )
            return

        try:
            result = await handler(req.params, writer)
        except RpcError as e:
            await self._send(writer, make_error(req.id, e.code, e.message))
            return
        except ValidationError as e:
            await self._send(writer, make_error(req.id, INVALID_PARAMS, "Invalid params", str(e)))
            return
        except Exception as e:
            logger.exception("handler %s raised: %s", req.method, e)
            await self._send(writer, make_error(req.id, INTERNAL_ERROR, "Internal error"))
            return

        result_data: Any = result.model_dump() if isinstance(result, BaseModel) else result
        await self._send(writer, JsonRpcSuccess(id=req.id, result=result_data))

    # 将 pydantic 消息序列化为 JSON 行并写入流，随后刷新缓冲区
    # 客户端可能已经断线：写失败只记 debug，不让 handler task 带着异常结束
    async def _send(self, writer: asyncio.StreamWriter, msg: BaseModel) -> None:
        try:
            writer.write(msg.model_dump_json().encode() + b"\n")
            await writer.drain()
        except OSError:
            logger.debug("client disconnected before response could be sent")
            return
        if self._trace is not None:
            self._trace.emit(
                TraceRecord(
                    ts=_now(),
                    direction="CORE→CLIENT",
                    layer="ipc",
                    kind="error" if isinstance(msg, JsonRpcError) else "response",
                    client_id=self._client_id(writer),
                    data=msg.model_dump(mode="json"),
                )
            )

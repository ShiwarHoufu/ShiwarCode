import asyncio
import json
import logging
import uuid
from typing import Any

from pydantic import TypeAdapter, ValidationError

from shiwarcode.core.bus.envelope import JsonRpcRequest
from shiwarcode.core.bus.event_bus import EventHandler
from shiwarcode.core.bus.events import Event

logger = logging.getLogger(__name__)

_MAX_LINE_BYTES = 1 * 1024 * 1024  # 单帧上限 1 MB，和服务端一致
_EVENT_ADAPTER: TypeAdapter[Any] = TypeAdapter(Event)


# 服务端返回的 JSON-RPC 错误（区别于网络层面的异常）
class IpcError(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


class SocketClient:
    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self._port = port
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._event_handlers: list[EventHandler] = []

    # 建立到 core 守护进程的 TCP 连接
    async def connect(self) -> None:
        self._reader, self._writer = await asyncio.open_connection(
            self._host, self._port, limit=_MAX_LINE_BYTES
        )

    # 关闭连接；没连过时什么都不做
    async def close(self) -> None:
        if self._writer is None:
            return
        self._writer.close()
        try:
            await asyncio.wait_for(self._writer.wait_closed(), timeout=1.0)
        except (TimeoutError, ConnectionError):
            pass

    # 注册服务端推送事件的处理函数，可以注册多个
    def on_event(self, handler: EventHandler) -> None:
        self._event_handlers.append(handler)

    # 发送 JSON-RPC 命令到 core 并等待响应；
    # 响应由 run_event_loop() 读回来，所以它必须已经在跑（一般和 send_command 并发）
    # timeout 传 None 表示不限时（session.send_message 要等整轮 run 结束）
    async def send_command(
        self, method: str, params: dict[str, Any], timeout: float | None = 10.0
    ) -> dict[str, Any]:
        if self._writer is None:
            raise RuntimeError("not connected — call connect() first")
        req_id = str(uuid.uuid4())
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        try:
            request = JsonRpcRequest(id=req_id, method=method, params=params)
            self._writer.write(request.model_dump_json().encode() + b"\n")
            await self._writer.drain()
            return await asyncio.wait_for(fut, timeout)
        finally:
            self._pending.pop(req_id, None)

    # 持续读取服务端消息
    async def run_event_loop(self) -> None:
        if self._reader is None:
            raise RuntimeError("not connected — call connect() first")
        try:
            while True:
                try:
                    line = await self._reader.readline()
                except (OSError, ValueError):  # 连接被重置，或单帧超过上限（流已经对不齐了）
                    break
                if not line:
                    break
                # RPC 响应交给对应的 send_command，推送事件交给 handler
                await self._dispatch(line)
        finally:
            self._fail_pending(ConnectionError("connection to core closed"))

    # 连接断了：让所有还在等响应的 send_command 立刻失败，而不是一直等到超时
    def _fail_pending(self, exc: BaseException) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    # 解析一行消息并分发：带 jsonrpc 的是响应，kind == "event" 的是事件推送
    async def _dispatch(self, line: bytes) -> None:
        try:
            msg: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("ignoring malformed message from core")
            return

        if "jsonrpc" in msg:
            req_id = msg.get("id")
            fut = self._pending.pop(req_id, None) if isinstance(req_id, str) else None
            if fut is not None and not fut.done():
                error = msg.get("error")
                if error is not None:
                    fut.set_exception(
                        IpcError(error.get("code", -1), error.get("message", "unknown"))
                    )
                else:
                    fut.set_result(msg.get("result") or {})
            return

        if msg.get("kind") == "event":
            try:
                event = _EVENT_ADAPTER.validate_python(msg.get("event"))
            except ValidationError:
                # 守护进程比客户端新、推了不认得的事件：跳过，不让客户端崩
                logger.debug("ignoring unknown event from core: %r", msg.get("event"))
                return
            for handler in list[EventHandler](self._event_handlers):
                try:
                    await handler(event)
                except Exception:
                    logger.exception("event handler failed for %s", type(event).__name__)

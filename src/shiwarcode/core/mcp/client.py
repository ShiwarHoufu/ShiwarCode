import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_STREAM_LIMIT = 64 * 1024 * 1024  # 大文件结果可能超过默认 64KB
_READ_TIMEOUT_S = 30.0
_CLOSE_TIMEOUT_S = 5.0
_PROTOCOL_VERSION = "2024-11-05"


# MCP 客户端错误基类
class McpError(Exception):
    pass


# 连接不可用：启动失败、断连、读超时
class McpServerUnavailableError(McpError):
    pass


# MCP server 返回的应用层错误（连接正常，但请求失败）
class McpRpcError(McpError):
    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class McpToolDef:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


# 通过 stdio 或 TCP 与 MCP server 通信的 JSON-RPC 2.0 客户端
class McpClient:
    def __init__(self) -> None:
        self._next_id = 0
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._stderr_task: asyncio.Task[None] | None = None

    # 启动 stdio 子进程并完成 initialize 握手
    async def connect_stdio(
        self,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
    ) -> None:
        merged_env = {**os.environ, **(env or {})}
        self._proc = await asyncio.create_subprocess_exec(
            command,
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=merged_env,
            limit=_STREAM_LIMIT,
        )
        if self._proc.stdin is None or self._proc.stdout is None:
            raise McpServerUnavailableError("failed to open stdio pipes")
        self._reader = self._proc.stdout
        self._writer = self._proc.stdin
        # 后台持续读取 stderr，防止管道写满导致子进程阻塞
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        await self._initialize()

    # 通过 TCP 连接 MCP server 并完成 initialize 握手
    async def connect_tcp(self, host: str, port: int) -> None:
        self._reader, self._writer = await asyncio.open_connection(
            host, port, limit=_STREAM_LIMIT
        )
        await self._initialize()

    # 发送 initialize 请求并完成 initialized 通知
    async def _initialize(self) -> None:
        await self._request(
            "initialize",
            {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "shiwar-core", "version": "0.1"},
            },
        )
        await self._notify("notifications/initialized", {})

    # 列出 MCP server 提供的工具定义
    async def list_tools(self) -> list[McpToolDef]:
        response = await self._request("tools/list", {})
        tools: list[McpToolDef] = []
        for item in response.get("tools", []):
            if not isinstance(item, dict):
                continue
            tools.append(
                McpToolDef(
                    name=str(item.get("name", "")),
                    description=str(item.get("description", "")),
                    input_schema=dict(item.get("inputSchema") or {}),
                )
            )
        return tools

    # 调用 MCP server 上的工具，拼接所有 text 内容
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        response = await self._request(
            "tools/call", {"name": name, "arguments": arguments}
        )
        parts: list[str] = []
        content = response.get("content", [])
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
        return "\n".join(parts)

    # 后台任务：持续读取 stderr 并记录日志
    async def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    return
                text = line.decode(errors="replace").rstrip()
                if text:
                    logger.debug("mcp stderr: %s", text)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("mcp stderr drain stopped", exc_info=True)

    # 关闭连接并终止 stdio 子进程
    async def close(self) -> None:
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except asyncio.CancelledError:
                pass
            self._stderr_task = None

        proc = self._proc
        writer = self._writer
        self._proc = None
        self._reader = None
        self._writer = None

        if proc is not None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=_CLOSE_TIMEOUT_S)
            except (ProcessLookupError, TimeoutError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=_CLOSE_TIMEOUT_S)
                except (ProcessLookupError, TimeoutError):
                    pass
        elif writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except (OSError, asyncio.CancelledError):
                pass

    # 发送 JSON-RPC 请求并等待对应响应
    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        request = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}

        async with self._lock:
            await self._write_line(json.dumps(request))
            while True:
                line = await self._read_line()
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("mcp: ignoring non-JSON line: %r", line[:200])
                    continue
                if not isinstance(message, dict):
                    continue

                message_id = message.get("id")
                if message_id is None:
                    # server 主动通知，忽略
                    logger.debug("mcp: server notification %s", message.get("method"))
                    continue
                # 有些 server 会把数字 id 返回成字符串
                if str(message_id) != str(request_id):
                    logger.debug("mcp: ignoring response for unexpected id %r", message_id)
                    continue

                error = message.get("error")
                if error is not None:
                    raise McpRpcError(_error_message(error), _error_code(error))
                result = message.get("result", {})
                return result if isinstance(result, dict) else {}

    # 发送 JSON-RPC 通知（无响应）
    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        notification = {"jsonrpc": "2.0", "method": method, "params": params}
        await self._write_line(json.dumps(notification))

    # 向 MCP server 写一行 JSON
    async def _write_line(self, line: str) -> None:
        writer = self._writer
        if writer is None:
            raise McpServerUnavailableError("MCP client is not connected")
        try:
            writer.write((line + "\n").encode())
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError, OSError) as exc:
            raise McpServerUnavailableError(f"MCP connection lost: {exc}") from exc

    # 从 MCP server 读一行 JSON；EOF / 超时 / 超长都转成连接不可用
    async def _read_line(self) -> str:
        reader = self._reader
        if reader is None:
            raise McpServerUnavailableError("MCP client is not connected")
        while True:
            try:
                data = await asyncio.wait_for(reader.readline(), timeout=_READ_TIMEOUT_S)
            except TimeoutError as exc:
                raise McpServerUnavailableError("MCP server read timeout") from exc
            except (asyncio.LimitOverrunError, ValueError) as exc:
                raise McpServerUnavailableError(
                    f"MCP response too large (>{_STREAM_LIMIT // 1024 // 1024}MB)"
                ) from exc
            except OSError as exc:
                raise McpServerUnavailableError(f"MCP connection error: {exc}") from exc

            if data == b"":
                raise McpServerUnavailableError("MCP server closed the connection")
            line = data.decode(errors="replace").strip()
            if line:
                return line


# 从 JSON-RPC error 对象里提取可读消息
def _error_message(error: Any) -> str:
    if isinstance(error, dict):
        return str(error.get("message", error))
    return str(error)


# 从 JSON-RPC error 对象里提取 code
def _error_code(error: Any) -> int | None:
    if isinstance(error, dict):
        code = error.get("code")
        if isinstance(code, int):
            return code
    return None

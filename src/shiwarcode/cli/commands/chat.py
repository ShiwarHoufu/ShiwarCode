import asyncio
import sys

from pydantic import BaseModel

from shiwarcode.cli.console import use_utf8_output
from shiwarcode.core.bus.events import (
    LlmTokenEvent,
    SessionClosedEvent,
    SessionWaitingForInputEvent,
    ToolCallFailedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.core.config import Settings
from shiwarcode.core.transport.socket_client import IpcError, SocketClient

_TOPICS = ["session.*", "run.*", "step.*", "tool.*", "llm.token"]  # chat 关注的事件


class ChatPrinter:
    # 初始化行内 token 输出状态
    def __init__(self) -> None:
        self._inline = False

    # 若当前 token 还没换行，先补一个换行
    def ensure_newline(self) -> None:
        if self._inline:
            print()
            self._inline = False

    # 按事件类型打印 token、工具调用和会话状态
    async def handle(self, event: BaseModel) -> None:
        if isinstance(event, LlmTokenEvent):
            print(event.token, end="", flush=True)
            self._inline = True
        elif isinstance(event, ToolCallStartedEvent):
            self.ensure_newline()
            print(f"[tool] {event.tool_name}")
        elif isinstance(event, ToolCallFailedEvent):
            self.ensure_newline()
            print(f"[tool] {event.tool_name} FAILED  {event.error_message}", file=sys.stderr)
        elif isinstance(event, SessionWaitingForInputEvent):
            self.ensure_newline()
            print("[waiting for input]")
        elif isinstance(event, SessionClosedEvent):
            self.ensure_newline()
            print("[session closed]")


# 在线程池里读 stdin，避免阻塞 socket 事件循环
async def _readline(prompt: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, input, prompt)


# 异步核心：创建 chat 会话，循环读取输入并发送给 core
async def _chat_async(config: Settings) -> int:
    client = SocketClient(config.host, config.port)
    try:
        await client.connect()
    except OSError:
        print(f"error: core not running ({config.host}:{config.port})", file=sys.stderr)
        print("hint: run `shiwar-core` in another terminal first", file=sys.stderr)
        return 1

    printer = ChatPrinter()
    client.on_event(printer.handle)
    loop_task = asyncio.create_task(client.run_event_loop())
    try:
        await client.send_command(
            "event.subscribe", {"type": "event.subscribe", "topics": _TOPICS}
        )
        created = await client.send_command(
            "session.create", {"type": "session.create", "mode": "chat"}
        )
        session_id = str(created["session_id"])
        print(f"[session] {session_id}")

        while True:
            try:
                line = await _readline("> ")
            except (EOFError, KeyboardInterrupt):
                break
            content = line.strip()
            if not content:
                continue
            try:
                # 这一轮可能要跑很久，不能套用默认的 10s 超时
                await client.send_command(
                    "session.send_message",
                    {
                        "type": "session.send_message",
                        "session_id": session_id,
                        "content": content,
                    },
                    timeout=None,
                )
            except IpcError as e:
                printer.ensure_newline()
                print(f"error: {e}", file=sys.stderr)
            except (OSError, RuntimeError) as e:
                printer.ensure_newline()
                print(f"error: lost connection to core ({e})", file=sys.stderr)
                break

        try:
            await client.send_command(
                "session.close", {"type": "session.close", "session_id": session_id}, timeout=5.0
            )
        except (IpcError, OSError, RuntimeError):
            pass  # 退出时关闭失败不影响退出码
    except IpcError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError) as e:
        print(f"error: lost connection to core ({e})", file=sys.stderr)
        return 1
    finally:
        loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)
        await client.close()
    return 0


# 执行 shiwar chat 命令
def cmd_chat(config: Settings) -> None:
    use_utf8_output()
    try:
        exit_code = asyncio.run(_chat_async(config))
    except KeyboardInterrupt:
        sys.exit(130)
    sys.exit(exit_code)

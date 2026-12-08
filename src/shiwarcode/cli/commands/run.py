import asyncio
import json
import sys
import time

from pydantic import BaseModel

from shiwarcode.core.bus.events import (
    LlmTokenEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StepFinishedEvent,
    StepStartedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.core.config import Settings
from shiwarcode.core.transport.socket_client import IpcError, SocketClient

_TOPICS = ["run.*", "step.*", "tool.*", "llm.*"]  # 订阅哪些事件


class StdoutPrinter:
    # 把收到的事件实时打印到终端
    def __init__(self) -> None:
        self._inline = False  # LLM token 正在行内输出时为 True
        self._run_start = 0.0
        self.status: str | None = None  # run 结束后的终态，供 cmd_run 决定退出码

    # token 是行内输出的，后面要打印整行内容前先补一个换行
    def _ensure_newline(self) -> None:
        if self._inline:
            print()
            self._inline = False

    async def handle(self, event: BaseModel) -> None:
        if isinstance(event, RunStartedEvent):
            self._run_start = time.monotonic()
            print(f"[run] {event.run_id}")

        elif isinstance(event, StepStartedEvent):
            self._ensure_newline()
            print(f"[step {event.step}] planning...")

        elif isinstance(event, LlmTokenEvent):
            print(event.token, end="", flush=True)
            self._inline = True

        elif isinstance(event, ToolCallStartedEvent):
            self._ensure_newline()
            params = json.dumps(event.params, ensure_ascii=False)
            print(f"[tool] {event.tool_name} {params}")

        elif isinstance(event, ToolCallFinishedEvent):
            print(f"[tool] {event.tool_name} ok  {event.elapsed_ms}ms")

        elif isinstance(event, ToolCallFailedEvent):
            print(f"[tool] {event.tool_name} FAILED  {event.error_message}", file=sys.stderr)

        elif isinstance(event, StepFinishedEvent):
            self._ensure_newline()
            print(f"[step {event.step}] done")

        elif isinstance(event, RunFinishedEvent):
            self._ensure_newline()
            self.status = event.status
            elapsed = time.monotonic() - self._run_start
            reason = f" ({event.reason})" if event.reason else ""
            print(f"[run] {event.status}{reason}  {event.steps} steps  {elapsed:.1f}s")


# 统一用 UTF-8 输出：Windows 上 stdout 接到管道（如 Git Bash）时默认按 GBK 编码，中文会变乱码；
# 遇到无法编码的字符用替换字符，而不是抛 UnicodeEncodeError
def _use_utf8_output() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


# 异步核心
async def _run_async(goal: str, config: Settings) -> int:
    # 实例化客户端并建立 TCP 连接
    client = SocketClient(config.host, config.port)
    try:
        await client.connect()
    except OSError:
        print(f"error: core not running ({config.host}:{config.port})", file=sys.stderr)
        print("hint: run `shiwar-core` in another terminal first", file=sys.stderr)
        return 1

    printer = StdoutPrinter()
    finished = asyncio.Event()

    async def on_event(event: BaseModel) -> None:
        await printer.handle(event)
        if isinstance(event, RunFinishedEvent):
            finished.set()

    client.on_event(on_event)
    loop_task = asyncio.create_task(client.run_event_loop())
    finished_task = asyncio.create_task(finished.wait())
    exit_code = 1
    try:
        await client.send_command("event.subscribe", {"type": "event.subscribe", "topics": _TOPICS})
        await client.send_command("agent.run", {"type": "agent.run", "goal": goal})
        # run.finished 和"连接断了"谁先来算谁：否则 core 挂掉后客户端会一直卡在这一行
        done, _pending = await asyncio.wait(
            {finished_task, loop_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if finished_task in done:
            exit_code = 0 if printer.status == "success" else 1
        else:
            print("error: lost connection to core", file=sys.stderr)
    except IpcError as e:
        print(f"error: {e}", file=sys.stderr)
    except TimeoutError:
        print("error: core did not respond in time", file=sys.stderr)
    except ConnectionError:
        print("error: lost connection to core", file=sys.stderr)
    finally:
        # 两个 task 都要取消：出错或断线时 finished 永远不会置位，只取消 loop_task 会卡在 gather 上
        loop_task.cancel()
        finished_task.cancel()
        await asyncio.gather(loop_task, finished_task, return_exceptions=True)
        await client.close()
    return exit_code


# 执行 shiwar run --goal "..." 命令
def cmd_run(goal: str, config: Settings) -> None:
    _use_utf8_output()
    try:
        exit_code = asyncio.run(_run_async(goal, config))
    except KeyboardInterrupt:
        sys.exit(130)  # 只断开客户端；core 里的 run 会继续跑完
    sys.exit(exit_code)

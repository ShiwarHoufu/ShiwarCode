import asyncio
import json
import sys
import time
from pathlib import Path

from pydantic import BaseModel

from shiwarcode.cli.console import use_utf8_output
from shiwarcode.core.bus.events import (
    LlmTokenEvent,
    PermissionRequestedEvent,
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

_TOPICS = ["run.*", "step.*", "tool.*", "llm.*", "permission.*"]

_DECISION_MAP: dict[str, str] = {
    "y": "allow_once",
    "a": "always_allow",
    "n": "deny_once",
    "d": "always_deny",
}


class StdoutPrinter:
    # 把收到的事件实时打印到终端
    def __init__(self) -> None:
        self._inline = False  # LLM token 正在行内输出时为 True
        self._run_start = 0.0
        self.status: str | None = None  # run 结束后的终态，供 cmd_run 决定退出码

    # token 是行内输出的，后面要打印整行内容前先补一个换行
    def ensure_newline(self) -> None:
        if self._inline:
            print()
            self._inline = False

    async def handle(self, event: BaseModel) -> None:
        if isinstance(event, RunStartedEvent):
            self._run_start = time.monotonic()
            print(f"[run] {event.run_id}")

        elif isinstance(event, StepStartedEvent):
            self.ensure_newline()
            print(f"[step {event.step}] planning...")

        elif isinstance(event, LlmTokenEvent):
            print(event.token, end="", flush=True)
            self._inline = True

        elif isinstance(event, ToolCallStartedEvent):
            self.ensure_newline()
            params = json.dumps(event.params, ensure_ascii=False)
            print(f"[tool] {event.tool_name} {params}")

        elif isinstance(event, ToolCallFinishedEvent):
            print(f"[tool] {event.tool_name} ok  {event.elapsed_ms}ms")

        elif isinstance(event, ToolCallFailedEvent):
            print(f"[tool] {event.tool_name} FAILED  {event.error_message}", file=sys.stderr)

        elif isinstance(event, StepFinishedEvent):
            self.ensure_newline()
            print(f"[step {event.step}] done")

        elif isinstance(event, RunFinishedEvent):
            self.ensure_newline()
            self.status = event.status
            elapsed = time.monotonic() - self._run_start
            reason = f" ({event.reason})" if event.reason else ""
            print(f"[run] {event.status}{reason}  {event.steps} steps  {elapsed:.1f}s")


# 非交互环境（CI / 管道）没有 stdin：立即拒绝，别让 run 空等 60 秒
async def _ask_permission(event: PermissionRequestedEvent) -> str:
    if not sys.stdin.isatty():
        print(
            f"[permission] non-interactive run: denying {event.tool_name}",
            file=sys.stderr,
        )
        return "deny_once"

    print(f"[permission] {event.tool_name}  {event.param_preview}")
    print("  y=allow once  a=always allow  n=deny once  d=always deny")
    loop = asyncio.get_running_loop()
    try:
        answer = await loop.run_in_executor(None, input, "permission> ")
    except (EOFError, KeyboardInterrupt):
        print("  no answer; denying", file=sys.stderr)
        return "deny_once"

    decision = _DECISION_MAP.get(answer.strip().lower())
    if decision is None:
        print("  invalid choice; denying", file=sys.stderr)
        return "deny_once"
    return decision


# 回答一次审批请求；由 on_event 起独立 task，避免在读循环里 await send_command 死锁
async def _handle_permission(
    event: PermissionRequestedEvent, client: SocketClient
) -> None:
    decision = await _ask_permission(event)
    try:
        await client.send_command(
            "permission.respond",
            {
                "type": "permission.respond",
                "tool_use_id": event.tool_use_id,
                "decision": decision,
            },
        )
    except (IpcError, OSError, RuntimeError) as e:
        print(f"error: failed to answer permission ({e})", file=sys.stderr)


# 异步核心
async def _run_async(goal: str, config: Settings, workspace: str | None = None) -> int:
    # 客户端当前目录就是 workspace；--workspace 可显式覆盖
    root = Path(workspace).expanduser().resolve() if workspace else Path.cwd().resolve()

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
    permission_tasks: set[asyncio.Task[None]] = set()

    async def on_event(event: BaseModel) -> None:
        await printer.handle(event)
        if isinstance(event, PermissionRequestedEvent):
            printer.ensure_newline()
            task = asyncio.create_task(_handle_permission(event, client))
            permission_tasks.add(task)
            task.add_done_callback(permission_tasks.discard)
        elif isinstance(event, RunFinishedEvent):
            finished.set()

    client.on_event(on_event)
    loop_task = asyncio.create_task(client.run_event_loop())
    finished_task = asyncio.create_task(finished.wait())
    exit_code = 1
    try:
        await client.send_command("event.subscribe", {"type": "event.subscribe", "topics": _TOPICS})
        await client.send_command(
            "agent.run",
            {"type": "agent.run", "goal": goal, "workspace_root": str(root)},
        )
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
        for task in list(permission_tasks):
            task.cancel()
        if permission_tasks:
            await asyncio.gather(*permission_tasks, return_exceptions=True)
        loop_task.cancel()
        finished_task.cancel()
        await asyncio.gather(loop_task, finished_task, return_exceptions=True)
        await client.close()
    return exit_code


# 执行 shiwar run --goal "..." 命令
def cmd_run(goal: str, config: Settings, workspace: str | None = None) -> None:
    use_utf8_output()
    try:
        exit_code = asyncio.run(_run_async(goal, config, workspace))
    except KeyboardInterrupt:
        sys.exit(130)  # 只断开客户端；core 里的 run 会继续跑完
    sys.exit(exit_code)

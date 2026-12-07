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
from shiwarcode.core.runner import AgentRunner


class StdoutPrinter:
    # 订阅事件总线，把运行进度实时打印到终端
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


# 执行 shiwar run --goal "..." 命令
def cmd_run(goal: str, config: Settings) -> None:
    _use_utf8_output()
    printer = StdoutPrinter()
    runner = AgentRunner(config, extra_handlers=[printer.handle])
    try:
        run_path = asyncio.run(runner.run(goal))
    except RuntimeError as e:  # 例如缺 API key
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    print(f"[run] events: {run_path / 'events.jsonl'}")
    if printer.status != "success":
        sys.exit(1)

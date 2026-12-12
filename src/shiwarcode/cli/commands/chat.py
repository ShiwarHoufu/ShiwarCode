import asyncio
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from shiwarcode.cli.console import use_utf8_output
from shiwarcode.core.bus.events import (
    ContextCompactedEvent,
    LlmTokenEvent,
    LlmUsageEvent,
    PermissionDeniedEvent,
    PermissionRequestedEvent,
    SessionClosedEvent,
    SessionWaitingForInputEvent,
    SkillInvokedEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
    ToolCallFailedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.core.config import Settings
from shiwarcode.core.transport.socket_client import IpcError, SocketClient

_TOPICS = [
    "session.*",
    "run.*",
    "step.*",
    "tool.*",
    "llm.token",
    "llm.usage",
    "permission.*",
    "context.*",
    "skill.*",
    "subagent.*",
]

_DECISION_MAP: dict[str, str] = {
    "y": "allow_once",
    "a": "always_allow",
    "n": "deny_once",
    "d": "always_deny",
}
_PERMISSION_HINT = "  y=allow once  a=always allow  n=deny once  d=always deny"


class ChatPrinter:
    # 初始化行内 token 输出状态和待审批请求
    def __init__(self) -> None:
        self._inline = False
        self.pending_permission_id: str | None = None

    # 若当前 token 还没换行，先补一个换行
    def ensure_newline(self) -> None:
        if self._inline:
            print()
            self._inline = False

    # 按事件类型打印 token、工具调用、权限审批和会话状态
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
        elif isinstance(event, PermissionRequestedEvent):
            self.ensure_newline()
            print(f"[permission] {event.tool_name}  {event.param_preview}")
            print(_PERMISSION_HINT)
            self.pending_permission_id = event.tool_use_id
        elif isinstance(event, PermissionDeniedEvent):
            self.ensure_newline()
            print(f"[permission] denied ({event.decision})")
            if self.pending_permission_id == event.tool_use_id:
                self.pending_permission_id = None
        elif isinstance(event, LlmUsageEvent):
            self.ensure_newline()
            print(
                f"[usage] in={event.input_tokens} out={event.output_tokens} "
                f"ctx={event.context_pct * 100:.1f}%"
            )
        elif isinstance(event, ContextCompactedEvent):
            self.ensure_newline()
            # 手动压缩的结果由 /compact 命令回包打印，这里只处理自动压缩
            if event.trigger == "auto":
                print(
                    f"[compact] context compacted  original≈{event.original_tokens} "
                    f"→ summary={event.summary_tokens} tokens"
                )
        elif isinstance(event, SkillInvokedEvent):
            self.ensure_newline()
            suffix = f" {event.arguments}" if event.arguments else ""
            print(f"[skill] /{event.skill_name}{suffix}")
        elif isinstance(event, SubagentStartedEvent):
            self.ensure_newline()
            print(f"[subagent] ┌─ {event.description}  {event.run_id[:8]}")
        elif isinstance(event, SubagentFinishedEvent):
            self.ensure_newline()
            mark = "✓" if event.status == "success" else "✗"
            print(
                f"[subagent] └─ {mark} {event.status}  "
                f"{event.elapsed_ms / 1000:.1f}s"
            )
        elif isinstance(event, SessionWaitingForInputEvent):
            self.ensure_newline()
            self.pending_permission_id = None
            print("[waiting for input]")
        elif isinstance(event, SessionClosedEvent):
            self.ensure_newline()
            print("[session closed]")


# 在线程池里读 stdin，避免阻塞 socket 事件循环
async def _readline(prompt: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, input, prompt)


# 异步核心：创建 chat 会话，循环读取输入并发送给 core；权限请求优先处理审批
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
    # 发送放后台 task：session.send_message 是长 RPC，主循环要能继续读审批决策
    send_task: asyncio.Task[dict[str, Any]] | None = None

    # 收掉已完成的发送任务；连接断了返回 True
    async def reap_send_task() -> bool:
        nonlocal send_task
        if send_task is None or not send_task.done():
            return False
        task, send_task = send_task, None
        try:
            await task
        except IpcError as e:
            printer.ensure_newline()
            print(f"error: {e}", file=sys.stderr)
        except (OSError, RuntimeError) as e:
            printer.ensure_newline()
            print(f"error: lost connection to core ({e})", file=sys.stderr)
            return True
        return False

    try:
        await client.send_command(
            "event.subscribe", {"type": "event.subscribe", "topics": _TOPICS}
        )
        created = await client.send_command(
            "session.create",
            {
                "type": "session.create",
                "mode": "chat",
                "workspace_root": str(Path.cwd().resolve()),
            },
        )
        session_id = str(created["session_id"])
        print(f"[session] {session_id}")

        while True:
            try:
                line = await _readline("> ")
            except (EOFError, KeyboardInterrupt):
                await reap_send_task()
                break

            if await reap_send_task():
                break

            content = line.strip()
            if not content:
                continue

            # 有待审批请求时，输入优先解释为决策
            if printer.pending_permission_id is not None:
                decision = _DECISION_MAP.get(content.lower())
                if decision is None:
                    print(_PERMISSION_HINT)
                    continue
                tool_use_id = printer.pending_permission_id
                printer.pending_permission_id = None
                try:
                    await client.send_command(
                        "permission.respond",
                        {
                            "type": "permission.respond",
                            "tool_use_id": tool_use_id,
                            "decision": decision,
                        },
                    )
                except IpcError as e:
                    printer.ensure_newline()
                    print(f"error: {e}", file=sys.stderr)
                except (OSError, RuntimeError) as e:
                    printer.ensure_newline()
                    print(f"error: lost connection to core ({e})", file=sys.stderr)
                    break
                continue

            if send_task is not None:
                print("agent is busy — wait for [waiting for input]")
                continue

            # 手动压缩当前会话；此时没有 run 在跑，等待回包不会挡住审批输入
            if content == "/compact":
                try:
                    result = await client.send_command(
                        "session.compact",
                        {
                            "type": "session.compact",
                            "session_id": session_id,
                            "focus": "",
                        },
                        timeout=None,
                    )
                    summary_tokens = int(result.get("summary_tokens", 0))
                    saved_tokens = int(result.get("saved_tokens", 0))
                    printer.ensure_newline()
                    print(
                        f"[compact] summary={summary_tokens} tokens  "
                        f"saved≈{saved_tokens} tokens"
                    )
                except IpcError as e:
                    printer.ensure_newline()
                    print(f"error: {e}", file=sys.stderr)
                except (OSError, RuntimeError) as e:
                    printer.ensure_newline()
                    print(f"error: lost connection to core ({e})", file=sys.stderr)
                    break
                continue

            send_task = asyncio.create_task(
                client.send_command(
                    "session.send_message",
                    {
                        "type": "session.send_message",
                        "session_id": session_id,
                        "content": content,
                    },
                    timeout=None,
                )
            )
            # 让发送 task 先起步；真实场景下下一次 _readline 会阻塞在 stdin
            await asyncio.sleep(0)

        if send_task is not None:
            send_task.cancel()
            await asyncio.gather(send_task, return_exceptions=True)
            send_task = None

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
        if send_task is not None:
            send_task.cancel()
            await asyncio.gather(send_task, return_exceptions=True)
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

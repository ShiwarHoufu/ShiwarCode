import asyncio
import sys
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.cli import main as main_module
from shiwarcode.cli.commands import chat as chat_module
from shiwarcode.cli.commands.chat import ChatPrinter, cmd_chat
from shiwarcode.core.bus.events import (
    ContextCompactedEvent,
    LlmTokenEvent,
    LlmUsageEvent,
    PermissionDeniedEvent,
    PermissionRequestedEvent,
    SessionWaitingForInputEvent,
    SkillInvokedEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
)
from shiwarcode.core.config import Settings
from shiwarcode.core.transport.socket_client import IpcError

pytestmark = pytest.mark.usefixtures("isolated_env")


# 假 SocketClient：记录命令，send_message 时手动推两个事件
class _FakeClient:
    connect_error: OSError | None = None
    send_error: IpcError | None = None
    permission_request: PermissionRequestedEvent | None = None
    block_send: asyncio.Event | None = None
    instances: list["_FakeClient"] = []

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.commands: list[tuple[str, dict[str, Any], float | None]] = []
        self.handlers: list[Any] = []
        self.closed = False
        _FakeClient.instances.append(self)

    async def connect(self) -> None:
        if _FakeClient.connect_error is not None:
            raise _FakeClient.connect_error

    async def close(self) -> None:
        self.closed = True

    def on_event(self, handler: Any) -> None:
        self.handlers.append(handler)

    async def emit(self, event: BaseModel) -> None:
        for handler in self.handlers:
            await handler(event)

    async def run_event_loop(self) -> None:
        await asyncio.Event().wait()  # 一直等到被 cancel

    async def send_command(
        self, method: str, params: dict[str, Any], timeout: float | None = 10.0
    ) -> dict[str, Any]:
        self.commands.append((method, params, timeout))
        if method == "session.create":
            return {"session_id": "sess-1", "status": "active"}
        if method == "session.send_message":
            if _FakeClient.send_error is not None:
                raise _FakeClient.send_error
            if _FakeClient.block_send is not None:
                await _FakeClient.block_send.wait()
            await self.emit(LlmTokenEvent(run_id="run-1", token="hi"))
            if _FakeClient.permission_request is not None:
                # 有审批时不发 waiting，让输入保持"决策"语义
                await self.emit(_FakeClient.permission_request)
            else:
                await self.emit(
                    SessionWaitingForInputEvent(session_id="sess-1", last_run_id="run-1")
                )
            return {"run_id": "run-1"}
        if method == "session.compact":
            return {"summary_tokens": 10, "saved_tokens": 90}
        if method == "session.close":
            return {"status": "closed"}
        return {}


@pytest.fixture(autouse=True)
def _fake_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeClient.connect_error = None
    _FakeClient.send_error = None
    _FakeClient.permission_request = None
    _FakeClient.block_send = None
    _FakeClient.instances = []
    monkeypatch.setattr(chat_module, "SocketClient", _FakeClient)


def _permission_request() -> PermissionRequestedEvent:
    return PermissionRequestedEvent(
        run_id="run-1",
        tool_use_id="t1",
        tool_name="bash",
        params={"command": "echo hi"},
        param_preview="command='echo hi'",
        session_id="sess-1",
    )


# 按顺序返回预设输入，耗尽后抛 EOFError 模拟 Ctrl-D
def _fake_inputs(monkeypatch: pytest.MonkeyPatch, *values: str) -> None:
    pending = list(values)

    async def fake_readline(prompt: str) -> str:
        if not pending:
            raise EOFError
        return pending.pop(0)

    monkeypatch.setattr(chat_module, "_readline", fake_readline)


# 完整一轮：订阅 → 建会话 → 发消息 → 关闭；token 和 waiting 提示都打出来
async def test_chat_async_runs_one_turn(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_inputs(monkeypatch, "hello", "")

    code = await chat_module._chat_async(Settings())

    assert code == 0
    client = _FakeClient.instances[-1]
    assert [cmd[0] for cmd in client.commands] == [
        "event.subscribe",
        "session.create",
        "session.send_message",
        "session.close",
    ]
    assert "session.*" in client.commands[0][1]["topics"]
    assert "permission.*" in client.commands[0][1]["topics"]
    assert "context.*" in client.commands[0][1]["topics"]
    assert "llm.usage" in client.commands[0][1]["topics"]
    assert client.commands[1][1]["mode"] == "chat"
    assert client.commands[2][1]["content"] == "hello"
    assert client.commands[2][2] is None  # 长 RPC 不套默认超时
    assert client.commands[3][2] == 5.0
    assert client.closed

    out = capsys.readouterr().out
    assert "[session] sess-1" in out
    assert "hi" in out
    assert "[waiting for input]" in out


# 核心没启动：给出提示并返回 1，不进入输入循环
async def test_chat_async_reports_connection_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _FakeClient.connect_error = ConnectionRefusedError()

    code = await chat_module._chat_async(Settings())

    assert code == 1
    assert "core not running" in capsys.readouterr().err


# 单轮失败（例如 SESSION_BUSY）只打印错误，会话继续可用
async def test_chat_async_keeps_going_after_ipc_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_inputs(monkeypatch, "first")
    _FakeClient.send_error = IpcError(-32012, "session busy")

    code = await chat_module._chat_async(Settings())

    assert code == 0
    assert "session busy" in capsys.readouterr().err


# 有待审批请求时，输入被解释为决策而不是聊天消息
async def test_chat_answers_permission_request(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _FakeClient.permission_request = _permission_request()
    _fake_inputs(monkeypatch, "do it", "y")

    code = await chat_module._chat_async(Settings())

    assert code == 0
    client = _FakeClient.instances[-1]
    assert (
        "permission.respond",
        {"type": "permission.respond", "tool_use_id": "t1", "decision": "allow_once"},
        10.0,
    ) in client.commands
    assert all(
        not (method == "session.send_message" and params.get("content") == "y")
        for method, params, _timeout in client.commands
    )

    out = capsys.readouterr().out
    assert "[permission] bash  command='echo hi'" in out
    assert "y=allow once" in out


# 非法的决策字母只打印提示，不发送任何命令
async def test_chat_invalid_decision_prints_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _FakeClient.permission_request = _permission_request()
    _fake_inputs(monkeypatch, "do it", "x", "n")

    code = await chat_module._chat_async(Settings())

    assert code == 0
    client = _FakeClient.instances[-1]
    responds = [cmd for cmd in client.commands if cmd[0] == "permission.respond"]
    assert len(responds) == 1
    assert responds[0][1]["decision"] == "deny_once"

    out = capsys.readouterr().out
    assert out.count("y=allow once") >= 2  # 请求时一次 + 非法输入时一次


# 上一轮还没结束时，第二条消息被拒绝
async def test_chat_rejects_second_message_while_busy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _FakeClient.block_send = asyncio.Event()  # 永远不 set：send_message 一直挂着
    _fake_inputs(monkeypatch, "first", "second")

    code = await chat_module._chat_async(Settings())

    assert code == 0
    out = capsys.readouterr().out
    assert "agent is busy" in out
    client = _FakeClient.instances[-1]
    sends = [cmd for cmd in client.commands if cmd[0] == "session.send_message"]
    assert len(sends) == 1
    assert sends[0][1]["content"] == "first"


# /compact 发送 session.compact，不当作聊天消息；打印 token 统计
async def test_chat_compact_command_sends_session_compact(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fake_inputs(monkeypatch, "/compact")

    code = await chat_module._chat_async(Settings())

    assert code == 0
    client = _FakeClient.instances[-1]
    assert (
        "session.compact",
        {"type": "session.compact", "session_id": "sess-1", "focus": ""},
        None,
    ) in client.commands
    assert all(method != "session.send_message" for method, _params, _timeout in client.commands)

    out = capsys.readouterr().out
    assert "summary=10" in out
    assert "saved≈90" in out


# 有待审批时，/compact 被当作非法决策，不发送压缩命令
async def test_compact_is_treated_as_invalid_permission_decision(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _FakeClient.permission_request = _permission_request()
    _fake_inputs(monkeypatch, "do it", "/compact", "n")

    code = await chat_module._chat_async(Settings())

    assert code == 0
    client = _FakeClient.instances[-1]
    assert all(method != "session.compact" for method, _params, _timeout in client.commands)
    responds = [cmd for cmd in client.commands if cmd[0] == "permission.respond"]
    assert len(responds) == 1
    assert responds[0][1]["decision"] == "deny_once"

    out = capsys.readouterr().out
    assert out.count("y=allow once") >= 2


# 上一轮还没结束时，/compact 只提示忙碌
async def test_chat_rejects_compact_while_busy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _FakeClient.block_send = asyncio.Event()
    _fake_inputs(monkeypatch, "first", "/compact")

    code = await chat_module._chat_async(Settings())

    assert code == 0
    client = _FakeClient.instances[-1]
    assert all(method != "session.compact" for method, _params, _timeout in client.commands)
    assert "agent is busy" in capsys.readouterr().out


# denied 事件（超时 / 断连）清掉 pending 状态
async def test_printer_clears_pending_on_denied(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printer = ChatPrinter()
    await printer.handle(_permission_request())
    assert printer.pending_permission_id == "t1"

    await printer.handle(
        PermissionDeniedEvent(run_id="run-1", tool_use_id="t1", decision="timeout")
    )
    assert printer.pending_permission_id is None
    assert "denied (timeout)" in capsys.readouterr().out


# token 行内输出，遇到 waiting 提示前补换行
async def test_printer_outputs_tokens_and_session_status(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printer = ChatPrinter()

    await printer.handle(LlmTokenEvent(run_id="r1", token="hello"))
    await printer.handle(
        SessionWaitingForInputEvent(session_id="sess-1", last_run_id="r1")
    )

    assert capsys.readouterr().out == "hello\n[waiting for input]\n"


# usage 行显示 token 和上下文占用率；自动压缩单独打一行
async def test_printer_prints_usage_and_auto_compaction(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printer = ChatPrinter()

    await printer.handle(
        LlmUsageEvent(
            run_id="r1",
            input_tokens=720,
            output_tokens=10,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
            context_pct=0.72,
        )
    )
    await printer.handle(
        ContextCompactedEvent(
            session_id="sess-1",
            run_id="r1",
            original_tokens=1000,
            summary_tokens=100,
            trigger="auto",
        )
    )

    out = capsys.readouterr().out
    assert "[usage] in=720 out=10 ctx=72.0%" in out
    assert "[compact] context compacted" in out
    assert "summary=100" in out


# 手动压缩的结果由 /compact 命令回包打印，事件不重复加横幅
async def test_printer_ignores_manual_compaction_banner(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printer = ChatPrinter()

    await printer.handle(
        ContextCompactedEvent(
            original_tokens=10,
            summary_tokens=2,
            trigger="manual",
        )
    )

    assert capsys.readouterr().out == ""


# cmd_chat 只是把 _chat_async 的结果变成退出码
@pytest.mark.parametrize("exit_code", [0, 1])
def test_cmd_chat_exits_with_the_code_from_chat_async(
    monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    async def fake_chat_async(config: Settings) -> int:
        return exit_code

    monkeypatch.setattr(chat_module, "_chat_async", fake_chat_async)
    with pytest.raises(SystemExit) as excinfo:
        cmd_chat(Settings())
    assert excinfo.value.code == exit_code


def test_cmd_chat_exits_130_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_chat_async(config: Settings) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(chat_module, "_chat_async", fake_chat_async)
    with pytest.raises(SystemExit) as excinfo:
        cmd_chat(Settings())
    assert excinfo.value.code == 130


def test_main_dispatches_chat_to_cmd_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(main_module, "cmd_chat", lambda config: calls.append(True))
    monkeypatch.setattr(main_module, "setup_logging", lambda config: None)
    monkeypatch.setattr(sys, "argv", ["shiwar", "chat"])
    main_module.main()
    assert calls == [True]


# skill / subagent 事件各打印一行
async def test_printer_prints_skill_and_subagent_events(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printer = ChatPrinter()

    await printer.handle(SkillInvokedEvent(skill_name="review", arguments="src/"))
    await printer.handle(
        SubagentStartedEvent(
            run_id="child1234", parent_run_id="r1", description="plan"
        )
    )
    await printer.handle(
        SubagentFinishedEvent(
            run_id="child1234",
            parent_run_id="r1",
            status="success",
            elapsed_ms=1200,
        )
    )

    out = capsys.readouterr().out
    assert "[skill] /review src/" in out
    assert "[subagent] ┌─ plan  child123" in out
    assert "[subagent] └─ ✓ success  1.2s" in out

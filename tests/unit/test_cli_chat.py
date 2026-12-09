import asyncio
import sys
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.cli import main as main_module
from shiwarcode.cli.commands import chat as chat_module
from shiwarcode.cli.commands.chat import ChatPrinter, cmd_chat
from shiwarcode.core.bus.events import LlmTokenEvent, SessionWaitingForInputEvent
from shiwarcode.core.config import Settings
from shiwarcode.core.transport.socket_client import IpcError

pytestmark = pytest.mark.usefixtures("isolated_env")


# 假 SocketClient：记录命令，send_message 时手动推两个事件
class _FakeClient:
    connect_error: OSError | None = None
    send_error: IpcError | None = None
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
            await self.emit(LlmTokenEvent(run_id="run-1", token="hi"))
            await self.emit(
                SessionWaitingForInputEvent(session_id="sess-1", last_run_id="run-1")
            )
            return {"run_id": "run-1"}
        if method == "session.close":
            return {"status": "closed"}
        return {}


@pytest.fixture(autouse=True)
def _fake_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeClient.connect_error = None
    _FakeClient.send_error = None
    _FakeClient.instances = []
    monkeypatch.setattr(chat_module, "SocketClient", _FakeClient)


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

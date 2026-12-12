import sys
from typing import Any

import pytest

from shiwarcode.cli import main as main_module
from shiwarcode.cli.commands import run as run_module
from shiwarcode.cli.commands.run import (
    StdoutPrinter,
    _ask_permission,
    _handle_permission,
    cmd_run,
)
from shiwarcode.cli.main import main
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

pytestmark = pytest.mark.usefixtures("isolated_env")

_TOOL = {"run_id": "r1", "tool_use_id": "t1", "tool_name": "read_file"}


def _permission_request() -> PermissionRequestedEvent:
    return PermissionRequestedEvent(
        run_id="r1",
        tool_use_id="t1",
        tool_name="bash",
        params={"command": "echo hi"},
        param_preview="command='echo hi'",
        session_id="s1",
    )


class _FakeStdin:
    def __init__(self, is_tty: bool) -> None:
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty


class _FakeClient:
    def __init__(self) -> None:
        self.commands: list[tuple[str, dict[str, Any], float | None]] = []

    async def send_command(
        self, method: str, params: dict[str, Any], timeout: float | None = 10.0
    ) -> dict[str, Any]:
        self.commands.append((method, params, timeout))
        return {}


# 非 TTY（CI / 管道）：立即拒绝，并给出明确提示
async def test_ask_permission_non_tty_denies(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_module.sys, "stdin", _FakeStdin(False))

    assert await _ask_permission(_permission_request()) == "deny_once"
    assert "non-interactive run: denying bash" in capsys.readouterr().err


# TTY 下四个快捷键各自映射到对应决策
@pytest.mark.parametrize(
    ("answer", "decision"),
    [
        ("y", "allow_once"),
        ("a", "always_allow"),
        ("n", "deny_once"),
        ("d", "always_deny"),
    ],
)
async def test_ask_permission_tty_maps_shortcuts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: str,
    decision: str,
) -> None:
    monkeypatch.setattr(run_module.sys, "stdin", _FakeStdin(True))
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)

    assert await _ask_permission(_permission_request()) == decision

    out = capsys.readouterr().out
    assert "[permission] bash  command='echo hi'" in out
    assert "y=allow once" in out


# 非法输入和 EOF 都按拒绝处理
async def test_ask_permission_invalid_or_eof_denies(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_module.sys, "stdin", _FakeStdin(True))
    monkeypatch.setattr("builtins.input", lambda prompt="": "x")
    assert await _ask_permission(_permission_request()) == "deny_once"
    assert "invalid choice" in capsys.readouterr().err

    def _raise_eof(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", _raise_eof)
    assert await _ask_permission(_permission_request()) == "deny_once"
    assert "no answer" in capsys.readouterr().err


# handler 把决策发给 core；在独立 task 里调用，不会阻塞读循环
async def test_handle_permission_sends_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_module.sys, "stdin", _FakeStdin(False))
    client = _FakeClient()

    await _handle_permission(_permission_request(), client)  # type: ignore[arg-type]

    assert client.commands == [
        (
            "permission.respond",
            {"type": "permission.respond", "tool_use_id": "t1", "decision": "deny_once"},
            10.0,
        )
    ]


async def test_printer_prints_progress(capsys: pytest.CaptureFixture[str]) -> None:
    printer = StdoutPrinter()
    await printer.handle(RunStartedEvent(run_id="r1", goal="g"))
    await printer.handle(StepStartedEvent(run_id="r1", step=1))
    await printer.handle(LlmTokenEvent(run_id="r1", token="hel"))
    await printer.handle(LlmTokenEvent(run_id="r1", token="lo"))
    await printer.handle(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
    await printer.handle(ToolCallFinishedEvent(**_TOOL, elapsed_ms=3))
    await printer.handle(StepFinishedEvent(run_id="r1", step=1))
    await printer.handle(RunFinishedEvent(run_id="r1", status="success", steps=1))

    assert capsys.readouterr().out.splitlines() == [
        "[run] r1",
        "[step 1] planning...",
        "hello",  # token 行内输出，tool.call_started 之前补了换行
        '[tool] read_file {"path": "a.txt"}',
        "[tool] read_file ok  3ms",
        "[step 1] done",
        "[run] success  1 steps  0.0s",
    ]
    assert printer.status == "success"


async def test_printer_reports_failures(capsys: pytest.CaptureFixture[str]) -> None:
    printer = StdoutPrinter()
    await printer.handle(RunStartedEvent(run_id="r1", goal="g"))
    await printer.handle(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
    await printer.handle(
        ToolCallFailedEvent(
            **_TOOL,
            error_type="timeout",
            error_message="tool timed out after 10.0s",
            elapsed_ms=10000,
        )
    )
    await printer.handle(
        RunFinishedEvent(run_id="r1", status="failed", reason="llm_error", steps=2)
    )

    captured = capsys.readouterr()
    assert "[tool] read_file FAILED  tool timed out after 10.0s" in captured.err
    assert "[run] failed (llm_error)  2 steps" in captured.out
    assert printer.status == "failed"


# cmd_run 只是把 _run_async 的结果变成退出码；真正的客户端逻辑在集成测试里对着 core 测
@pytest.mark.parametrize("exit_code", [0, 1])
def test_cmd_run_exits_with_the_code_from_run_async(
    monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    seen: list[str] = []

    async def fake_run_async(goal: str, config: Settings, workspace: str | None = None) -> int:
        seen.append(goal)
        return exit_code

    monkeypatch.setattr(run_module, "_run_async", fake_run_async)
    with pytest.raises(SystemExit) as excinfo:
        cmd_run("test goal", Settings())
    assert excinfo.value.code == exit_code
    assert seen == ["test goal"]


def test_cmd_run_exits_130_on_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_run_async(goal: str, config: Settings, workspace: str | None = None) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(run_module, "_run_async", fake_run_async)
    with pytest.raises(SystemExit) as excinfo:
        cmd_run("g", Settings())
    assert excinfo.value.code == 130


def test_main_dispatches_run_to_cmd_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        main_module,
        "cmd_run",
        lambda goal, config, workspace=None: calls.append((goal, workspace)),
    )
    monkeypatch.setattr(main_module, "setup_logging", lambda config: None)
    monkeypatch.setattr(sys, "argv", ["shiwar", "run", "--goal", "test goal"])
    main()
    assert calls == [("test goal", None)]


def test_main_forwards_workspace_to_cmd_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        main_module,
        "cmd_run",
        lambda goal, config, workspace=None: calls.append((goal, workspace)),
    )
    monkeypatch.setattr(main_module, "setup_logging", lambda config: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["shiwar", "run", "--goal", "test goal", "--workspace", r"D:\work\B"],
    )
    main()
    assert calls == [("test goal", r"D:\work\B")]


def test_run_requires_goal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["shiwar", "run"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 2
    assert "--goal" in capsys.readouterr().err

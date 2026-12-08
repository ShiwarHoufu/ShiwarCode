import sys

import pytest

from shiwarcode.cli import main as main_module
from shiwarcode.cli.commands import run as run_module
from shiwarcode.cli.commands.run import StdoutPrinter, cmd_run
from shiwarcode.cli.main import main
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

pytestmark = pytest.mark.usefixtures("isolated_env")

_TOOL = {"run_id": "r1", "tool_use_id": "t1", "tool_name": "read_file"}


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

    async def fake_run_async(goal: str, config: Settings) -> int:
        seen.append(goal)
        return exit_code

    monkeypatch.setattr(run_module, "_run_async", fake_run_async)
    with pytest.raises(SystemExit) as excinfo:
        cmd_run("test goal", Settings())
    assert excinfo.value.code == exit_code
    assert seen == ["test goal"]


def test_cmd_run_exits_130_on_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_run_async(goal: str, config: Settings) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(run_module, "_run_async", fake_run_async)
    with pytest.raises(SystemExit) as excinfo:
        cmd_run("g", Settings())
    assert excinfo.value.code == 130


def test_main_dispatches_run_to_cmd_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(main_module, "cmd_run", lambda goal, config: calls.append(goal))
    monkeypatch.setattr(main_module, "setup_logging", lambda config: None)
    monkeypatch.setattr(sys, "argv", ["shiwar", "run", "--goal", "test goal"])
    main()
    assert calls == ["test goal"]


def test_run_requires_goal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["shiwar", "run"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 2
    assert "--goal" in capsys.readouterr().err

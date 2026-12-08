from rich.text import Text
from textual.widgets import Label, RichLog

from shiwarcode.core.bus.events import (
    CoreStartedEvent,
    LlmModelSelectedEvent,
    LlmTokenEvent,
    LlmUsageEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StepFinishedEvent,
    StepStartedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.tui.app import ShiwarTuiApp

_TOOL = {"run_id": "r1", "tool_use_id": "t1", "tool_name": "read_file"}


# 记录 write() 收到的 Text 的假日志
class _FakeLog:
    def __init__(self) -> None:
        self.lines: list[Text] = []

    def write(self, content: Text) -> None:
        self.lines.append(content)


def _plain(log: _FakeLog) -> list[str]:
    return [line.plain for line in log.lines]


async def test_app_mounts_status_and_log(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)  # 这个端口上什么都没起，worker 只会连不上
    async with app.run_test():
        assert app.query_one("#status", Label) is not None
        assert app.query_one("#log", RichLog) is not None


def test_handle_event_writes_one_line_per_event() -> None:
    log = _FakeLog()
    app = ShiwarTuiApp("127.0.0.1", 7438)

    for event in (
        RunStartedEvent(run_id="r1", goal="g"),
        StepStartedEvent(run_id="r1", step=1),
        ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}),
        ToolCallFinishedEvent(**_TOOL, elapsed_ms=3),
        ToolCallFailedEvent(**_TOOL, error_type="timeout", error_message="boom", elapsed_ms=1),
        StepFinishedEvent(run_id="r1", step=1),
        LlmUsageEvent(
            run_id="r1",
            input_tokens=1,
            output_tokens=2,
            cache_read_input_tokens=3,
            cache_creation_input_tokens=0,
        ),
        RunFinishedEvent(run_id="r1", status="success", steps=1),
    ):
        app._handle_event(event, log)  # type: ignore[arg-type]

    assert _plain(log) == [
        "▶ run  r1  g",
        "  step 1  planning...",
        '  tool  read_file  {"path": "a.txt"}',
        "  tool  read_file  ✓  3ms",
        "  tool  read_file  ✗  boom",
        "  step 1  done",
        "  usage  in=1 out=2 cache_read=3",
        "■ run  success  1 steps",
    ]


def test_failed_run_is_red_and_keeps_the_status() -> None:
    log = _FakeLog()
    app = ShiwarTuiApp("127.0.0.1", 7438)

    app._handle_event(  # type: ignore[arg-type]
        RunFinishedEvent(run_id="r1", status="failed", reason="llm_error", steps=2), log
    )

    assert _plain(log) == ["■ run  failed  2 steps"]
    assert log.lines[0].spans[0].style == "red"


def test_tokens_are_buffered_until_the_next_event() -> None:
    log = _FakeLog()
    app = ShiwarTuiApp("127.0.0.1", 7438)

    app._handle_event(LlmTokenEvent(run_id="r1", token="hel"), log)  # type: ignore[arg-type]
    app._handle_event(LlmTokenEvent(run_id="r1", token="lo"), log)  # type: ignore[arg-type]
    assert log.lines == []

    app._handle_event(StepFinishedEvent(run_id="r1", step=1), log)  # type: ignore[arg-type]
    assert _plain(log) == ["hello", "  step 1  done"]


def test_markup_like_text_is_not_interpreted() -> None:
    log = _FakeLog()
    app = ShiwarTuiApp("127.0.0.1", 7438)

    app._handle_event(  # type: ignore[arg-type]
        LlmTokenEvent(run_id="r1", token="[bold]not markup[/bold]"), log
    )
    app._handle_event(RunFinishedEvent(run_id="r1", status="success", steps=1), log)  # type: ignore[arg-type]

    assert log.lines[0].plain == "[bold]not markup[/bold]"
    assert log.lines[0].spans == []  # 没有任何样式：没被当成标记


def test_unknown_events_are_ignored() -> None:
    log = _FakeLog()
    app = ShiwarTuiApp("127.0.0.1", 7438)

    app._handle_event(  # type: ignore[arg-type]
        CoreStartedEvent(listen_addr="127.0.0.1:7438", version="0.1.0"), log
    )
    app._handle_event(  # type: ignore[arg-type]
        LlmModelSelectedEvent(run_id="r1", model="deepseek-flash"), log
    )

    assert log.lines == []

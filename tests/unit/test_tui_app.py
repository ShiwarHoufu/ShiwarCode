from typing import Any

from rich.markdown import Markdown
from rich.text import Text
from textual.containers import VerticalScroll
from textual.widgets import Label, Static

from shiwarcode.core.bus.events import (
    ContextCompactedEvent,
    CoreStartedEvent,
    LlmModelSelectedEvent,
    LlmTokenEvent,
    LlmUsageEvent,
    PermissionDeniedEvent,
    PermissionRequestedEvent,
    RunFinishedEvent,
    RunStartedEvent,
    SessionWaitingForInputEvent,
    SkillInvokedEvent,
    StepFinishedEvent,
    StepStartedEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.core.config import TuiDisplayConfig
from shiwarcode.core.transport.socket_client import IpcError
from shiwarcode.tui.app import ShiwarTuiApp
from shiwarcode.tui.widgets import (
    ChatTextArea,
    LLMStreamBlock,
    PermissionBlock,
    PermissionSelect,
    SlashCompleteWidget,
    ToolCallBlock,
    _param_summary,
)
from tests.conftest import wait_until

_TOOL = {"run_id": "r1", "tool_use_id": "t1", "tool_name": "read_file"}


# #log-view 里已经挂载的事件 widget，按挂载顺序；banner 是常驻首行，不计入
def _children(app: ShiwarTuiApp) -> list[Any]:
    view = app.query_one("#log-view", VerticalScroll)
    return [child for child in view.children if child.id != "banner"]


# widget 上的文本内容；流结束后的 LLM 块是 Markdown，其余是没被解析的 Text
def _plain(content: Any) -> str:
    if isinstance(content, Markdown):
        return content.markup
    assert isinstance(content, Text)
    return content.plain


# 每个 widget 显示的文本：工具调用块取它的摘要行
def _lines(app: ShiwarTuiApp) -> list[str]:
    lines: list[str] = []
    for child in _children(app):
        if isinstance(child, ToolCallBlock):
            lines.append(_plain(child.query_one(".summary", Static).content))
        else:
            lines.append(_plain(child.content))
    return lines


def _tool_blocks(app: ShiwarTuiApp) -> list[ToolCallBlock]:
    return [c for c in _children(app) if isinstance(c, ToolCallBlock)]


# 状态栏文本
def _header(app: ShiwarTuiApp) -> Text:
    content = app.query_one("#status", Label).content
    assert isinstance(content, Text)
    return content


def _summary(block: ToolCallBlock) -> str:
    return _plain(block.query_one(".summary", Static).content)


def _detail(block: ToolCallBlock) -> str:
    return _plain(block.query_one(".detail", Static).content)


# 工具参数摘要优先展示关键字段，取不到再退化成前两个参数
def test_param_summary_prefers_key_fields() -> None:
    assert _param_summary("read_file", {"path": "README.md"}) == "path='README.md'"
    assert _param_summary("bash", {"command": "echo hi", "timeout": 1}) == "command='echo hi'"
    assert _param_summary("list_dir", {"path": "src", "max_depth": 2}) == "path='src', max_depth=2"
    assert _param_summary("note_save", {"content": "Python 3.12"}) == "content='Python 3.12'"
    assert _param_summary("unknown", {"a": 1, "b": 2, "c": 3}) == "a=1, b=2"
    assert _param_summary("read_file", {}) == ""


async def test_app_mounts_status_and_log_view(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)  # 这个端口上什么都没起，worker 只会连不上
    async with app.run_test():
        assert app.query_one("#status", Label) is not None
        assert app.query_one("#log-view", VerticalScroll) is not None


# 启动 banner 显示大 logo 和操作提示
async def test_banner_shows_logo_and_hint(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        banner = app.query_one("#banner", Static)
        content = banner.content
        assert isinstance(content, Text)
        assert "█" in content.plain
        assert "Ctrl+Q" in content.plain
        # banner 在滚动容器里，会随日志一起滚走，而不是固定在顶部
        assert banner.parent is app.query_one("#log-view", VerticalScroll)


async def test_each_event_mounts_one_line(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        for event in (
            RunStartedEvent(run_id="r1", goal="g"),
            StepStartedEvent(run_id="r1", step=1),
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
            await app._handle_event(event)

        assert _lines(app) == [
            "▶ run  r1",
            "  step 1  planning...",
            "  step 1  done",
            "  usage  in=1 out=2 cache_read=3",
            "■ success  1 steps",
        ]


# 关掉 run_id 后 run 行只保留 goal；子 Agent 的短 id 也一并隐藏
async def test_run_id_can_be_hidden(free_port: int) -> None:
    app = ShiwarTuiApp(
        "127.0.0.1", free_port, display=TuiDisplayConfig(show_run_id=False)
    )
    async with app.run_test():
        await app._handle_event(RunStartedEvent(run_id="r1", goal="g"))
        await app._handle_event(
            SubagentStartedEvent(run_id="child1234", parent_run_id="r1", description="plan")
        )

        assert _lines(app) == ["▶ run", "┌─ plan"]


# 关掉 step / usage：不再打印 step 行和 usage 行，run 结束行也不带步数
async def test_steps_and_usage_can_be_hidden(free_port: int) -> None:
    app = ShiwarTuiApp(
        "127.0.0.1",
        free_port,
        display=TuiDisplayConfig(show_steps=False, show_usage=False),
    )
    async with app.run_test():
        await app._handle_event(RunStartedEvent(run_id="r1", goal="g"))
        await app._handle_event(StepStartedEvent(run_id="r1", step=1))
        await app._handle_event(
            LlmUsageEvent(
                run_id="r1",
                input_tokens=1,
                output_tokens=2,
                cache_read_input_tokens=3,
                cache_creation_input_tokens=0,
                context_pct=0.72,
            )
        )
        await app._handle_event(StepFinishedEvent(run_id="r1", step=1))
        await app._handle_event(RunFinishedEvent(run_id="r1", status="success", steps=3))

        assert _lines(app) == ["▶ run  r1", "■ success"]
        app._update_header("ready")
        assert "ctx:" not in _header(app).plain


# 状态栏的 host 和 session id 各自可隐藏，状态与 ctx 占用率仍显示
async def test_header_host_and_session_id_can_be_hidden(free_port: int) -> None:
    app = ShiwarTuiApp(
        "127.0.0.1",
        free_port,
        display=TuiDisplayConfig(show_host=False, show_session_id=False),
    )
    async with app.run_test():
        app._session_id = "sess-1"
        app._last_context_pct = 0.5
        app._update_header("ready")

        header = _header(app).plain
        assert "127.0.0.1" not in header
        assert "sess-1" not in header
        assert "ready" in header
        assert "ctx:50.0%" in header


# usage 事件把 context_pct 画进状态栏；70% 以上用黄色
async def test_usage_updates_context_pct_in_header(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(
            LlmUsageEvent(
                run_id="r1",
                input_tokens=720,
                output_tokens=10,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                context_pct=0.72,
            )
        )

        header = _header(app)
        assert "ctx:72.0%" in header.plain
        span = next(s for s in header.spans if "ctx:" in header.plain[s.start : s.end])
        assert span.style == "yellow"


# context.compacted 把占用率归零，自动压缩显示横幅
async def test_context_compacted_resets_pct_and_shows_banner(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(
            LlmUsageEvent(
                run_id="r1",
                input_tokens=900,
                output_tokens=10,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                context_pct=0.9,
            )
        )
        assert app._last_context_pct == 0.9

        await app._handle_event(
            ContextCompactedEvent(
                session_id="s1",
                run_id="r1",
                original_tokens=1000,
                summary_tokens=100,
                trigger="auto",
            )
        )

        assert app._last_context_pct == 0.0
        assert "ctx:" not in _header(app).plain
        assert any("context compacted" in line for line in _lines(app))


# 手动压缩的结果由 _do_compact 打印，事件不重复加横幅
async def test_manual_compacted_event_does_not_duplicate_banner(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(
            ContextCompactedEvent(
                original_tokens=1000,
                summary_tokens=100,
                trigger="manual",
            )
        )
        assert _lines(app) == []


async def test_failed_run_is_red_and_keeps_the_status(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(
            RunFinishedEvent(run_id="r1", status="failed", reason="llm_error", steps=2)
        )

        assert _lines(app) == ["■ failed  2 steps"]
        content = _children(app)[0].content
        assert isinstance(content, Text)
        assert content.spans[0].style == "red"


# token 逐个到达：累积在同一个 widget 里，原地增长
async def test_tokens_grow_the_same_block(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(LlmTokenEvent(run_id="r1", token="hel"))
        await app._handle_event(LlmTokenEvent(run_id="r1", token="lo"))

        children = _children(app)
        assert len(children) == 1
        assert isinstance(children[0], LLMStreamBlock)
        assert _lines(app) == ["hello"]


# 两段 token 之间夹了别的事件：第二段另起一块，不接在半句话后面
async def test_a_non_token_event_starts_a_new_stream_block(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(LlmTokenEvent(run_id="r1", token="first"))
        await app._handle_event(StepFinishedEvent(run_id="r1", step=1))
        await app._handle_event(LlmTokenEvent(run_id="r1", token="second"))

        children = _children(app)
        assert [type(c) for c in children] == [LLMStreamBlock, Static, LLMStreamBlock]
        assert _lines(app) == ["first", "  step 1  done", "second"]
        assert isinstance(children[0].content, Markdown)  # 第一段已经结束并渲染成 Markdown
        assert isinstance(children[2].content, Text)  # 第二段还在流式累积


# 流结束后 finalize 成 Markdown，之后的 token 不再追加
async def test_stream_block_finalizes_to_markdown(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(LlmTokenEvent(run_id="r1", token="## Title"))
        await app._handle_event(StepFinishedEvent(run_id="r1", step=1))

        block = _children(app)[0]
        assert isinstance(block, LLMStreamBlock)
        assert isinstance(block.content, Markdown)
        assert block.content.markup == "## Title"

        block.append_token("more")
        assert block._text == "## Title"  # type: ignore[attr-defined]


# 断线后（_break_llm）再来的 token 同样另起一块
async def test_disconnect_resets_the_current_stream_block(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(LlmTokenEvent(run_id="r1", token="before"))
        app._break_llm()
        await app._handle_event(LlmTokenEvent(run_id="r1", token="after"))

        assert _lines(app) == ["before", "after"]


async def test_markup_like_text_is_not_interpreted(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(LlmTokenEvent(run_id="r1", token="[bold]not markup[/bold]"))

        # 流式阶段用 Text：token 里的 [bold] 不会被当成 Rich 标记
        token_line = _children(app)[0]
        assert isinstance(token_line.content, Text)
        assert token_line.content.plain == "[bold]not markup[/bold]"
        assert token_line.content.spans == []

        await app._handle_event(RunFinishedEvent(run_id="r1", status="success", steps=1))
        assert isinstance(token_line.content, Markdown)  # 结束后才渲染 Markdown


async def test_unknown_events_are_ignored(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(CoreStartedEvent(listen_addr="127.0.0.1:7438", version="0.1.0"))
        await app._handle_event(LlmModelSelectedEvent(run_id="r1", model="deepseek-flash"))

        assert _children(app) == []


# ---- 工具调用块 ----


# 工具调用开始：只挂一块，摘要里只有工具名和参数，还没有结果
async def test_tool_block_shows_only_the_summary_before_it_finishes(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))

        blocks = _tool_blocks(app)
        assert len(blocks) == 1
        assert _summary(blocks[0]) == "  ✎ read_file  path='a.txt'"
        assert "expanded" not in blocks[0].classes


# 工具调用结束：摘要多一行结果预览和耗时，默认是折叠的
async def test_tool_block_summary_shows_the_result_and_elapsed(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
        await app._handle_event(ToolCallFinishedEvent(**_TOOL, elapsed_ms=3, output="hello"))

        block = _tool_blocks(app)[0]
        assert _summary(block) == "  ✎ read_file  path='a.txt'\n  ↳ hello  3ms"
        assert "expanded" not in block.classes


# 结果太长：摘要里只放预览，并提示可以点开
async def test_long_output_is_previewed_with_a_hint(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
        await app._handle_event(ToolCallFinishedEvent(**_TOOL, elapsed_ms=1, output="x" * 60))

        summary = _summary(_tool_blocks(app)[0])
        assert "x" * 50 + "…" in summary
        assert summary.endswith("▸ click to expand")


# note_save 成功时摘要显示 remembered，不展示正文
async def test_note_save_summary_shows_remembered(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        note = {**_TOOL, "tool_name": "note_save"}
        await app._handle_event(
            ToolCallStartedEvent(**note, params={"content": "Python 3.12"})
        )
        await app._handle_event(ToolCallFinishedEvent(**note, elapsed_ms=3, output="saved"))

        assert _summary(_tool_blocks(app)[0]) == "  ✎ remembered  3ms"


# 工具失败：错误信息用红色显示
async def test_failed_tool_is_red(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "nope.txt"}))
        await app._handle_event(
            ToolCallFailedEvent(
                **_TOOL, error_type="runtime_error", error_message="boom", elapsed_ms=1
            )
        )

        block = _tool_blocks(app)[0]
        assert _summary(block).endswith("  ↳ boom  1ms")
        content = block.query_one(".summary", Static).content
        assert isinstance(content, Text)
        red = [content.plain[s.start : s.end] for s in content.spans if s.style == "red"]
        assert red == ["boom"]


# 点击展开：摘要整个隐藏，只显示完整的参数和输出；再点一次折叠回去
async def test_click_expands_and_collapses_the_detail(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test() as pilot:
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
        await app._handle_event(
            ToolCallFinishedEvent(**_TOOL, elapsed_ms=5, output="line1\nline2")
        )
        block = _tool_blocks(app)[0]
        summary = block.query_one(".summary", Static)
        await pilot.pause()
        assert summary.display

        await pilot.click(ToolCallBlock)
        await pilot.pause()
        assert "expanded" in block.classes
        assert not summary.display  # 折叠时的摘要不再显示，避免和完整内容重复
        assert _detail(block) == (
            "  ✎ read_file  5ms\n\n"
            'params:\n    {"path": "a.txt"}\n\n'
            "output:\n    line1\n    line2\n\n"
            "  ▾ click to collapse"
        )

        await pilot.click(ToolCallBlock)
        await pilot.pause()
        assert "expanded" not in block.classes
        assert summary.display


# 输出为空时，展开视图里给个占位符而不是一片空白
async def test_expanded_detail_marks_empty_output(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test() as pilot:
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={}))
        await app._handle_event(ToolCallFinishedEvent(**_TOOL, elapsed_ms=0, output=""))
        block = _tool_blocks(app)[0]
        await pilot.pause()
        await pilot.click(ToolCallBlock)
        await pilot.pause()

        assert "output:\n    (empty)" in _detail(block)


# 结果还没回来时点击不展开
async def test_click_before_the_call_finishes_does_nothing(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test() as pilot:
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
        block = _tool_blocks(app)[0]
        await pilot.pause()

        await pilot.click(ToolCallBlock)
        await pilot.pause()
        assert "expanded" not in block.classes
        assert _detail(block) == ""


# 找不到对应工具块的结果事件（比如 tool_use_id 对不上）：忽略，不崩
async def test_result_for_an_unknown_tool_use_id_is_ignored(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
        await app._handle_event(
            ToolCallFinishedEvent(**{**_TOOL, "tool_use_id": "t2"}, elapsed_ms=1, output="x")
        )

        assert _summary(_tool_blocks(app)[0]) == "  ✎ read_file  path='a.txt'"


# 参数和输出里的 [bold] 之类不会被当成 Rich 标记
async def test_tool_text_is_not_interpreted_as_markup(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test() as pilot:
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "[bold]p[/bold]"}))
        await app._handle_event(
            ToolCallFinishedEvent(**_TOOL, elapsed_ms=1, output="[red]o[/red]")
        )
        block = _tool_blocks(app)[0]
        await pilot.pause()
        await pilot.click(ToolCallBlock)
        await pilot.pause()

        assert _summary(block) == (
            "  ✎ read_file  path='[bold]p[/bold]'\n  ↳ [red]o[/red]  1ms"
        )
        assert "[bold]p[/bold]" in _detail(block)
        assert "[red]o[/red]" in _detail(block)


# 提交：追加 user 行、清空并禁用输入框、进入 busy，send_message 不限时
async def test_submit_sends_message_and_enters_busy(free_port: int) -> None:
    class _FakeArea:
        def __init__(self) -> None:
            self.text = "hello"
            self.disabled = False
            self.border_title = ""

    class _FakeEvent:
        def __init__(self, area: _FakeArea) -> None:
            self.value = area.text
            self.text_area = area

    class _FakeClient:
        def __init__(self) -> None:
            self.commands: list[tuple[str, dict[str, Any], float | None]] = []

        async def send_command(
            self, method: str, params: dict[str, Any], timeout: float | None = 10.0
        ) -> dict[str, Any]:
            self.commands.append((method, params, timeout))
            return {"run_id": "r1"}

    app = ShiwarTuiApp("127.0.0.1", free_port)
    appended: list[Any] = []

    async def fake_append(widget: Any) -> None:
        appended.append(widget)

    async with app.run_test():
        app._append = fake_append  # type: ignore[method-assign]
        app._update_header = lambda state: None  # type: ignore[method-assign]
        client = _FakeClient()
        app._client = client  # type: ignore[assignment]
        app._session_id = "sess-1"

        area = _FakeArea()
        await app.on_chat_text_area_submitted(_FakeEvent(area))  # type: ignore[arg-type]
        # 发送在 worker 里执行，等它把命令发出去
        await wait_until(lambda: bool(client.commands))

        assert app._busy
        assert area.text == ""
        assert area.disabled
        assert "agent is working" in area.border_title
        assert client.commands == [
            (
                "session.send_message",
                {
                    "type": "session.send_message",
                    "session_id": "sess-1",
                    "content": "hello",
                },
                None,
            )
        ]
        assert appended[0].content.plain == "> hello"
        assert "user-line" in appended[0].classes  # 用户输入行有独立底色

        # 一轮结束事件到达后解除 busy
        await app._handle_event(
            SessionWaitingForInputEvent(session_id="sess-1", last_run_id="r1")
        )
        assert not app._busy


# ---- 手动压缩命令 ----


class _CompactArea:
    def __init__(self, text: str) -> None:
        self.text = text
        self.disabled = False
        self.border_title = ""


class _CompactEvent:
    def __init__(self, area: _CompactArea) -> None:
        self.value = area.text
        self.text_area = area


class _CompactClient:
    def __init__(self) -> None:
        self.commands: list[tuple[str, dict[str, Any], float | None]] = []

    async def send_command(
        self, method: str, params: dict[str, Any], timeout: float | None = 10.0
    ) -> dict[str, Any]:
        self.commands.append((method, params, timeout))
        return {"summary_tokens": 10, "saved_tokens": 90}


class _BoomCompactClient:
    async def send_command(
        self, method: str, params: dict[str, Any], timeout: float | None = 10.0
    ) -> dict[str, Any]:
        raise IpcError(-32020, "compaction failed")


# 提交 /compact：发送 session.compact，不发 session.send_message；结束后恢复输入框
async def test_compact_command_sends_session_compact(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        client = _CompactClient()
        app._client = client  # type: ignore[assignment]
        app._session_id = "sess-1"

        area = _CompactArea("/compact")
        await app.on_chat_text_area_submitted(_CompactEvent(area))  # type: ignore[arg-type]
        await wait_until(lambda: not app._busy)

        assert area.text == ""
        assert client.commands == [
            (
                "session.compact",
                {
                    "type": "session.compact",
                    "session_id": "sess-1",
                    "focus": "",
                },
                None,
            )
        ]
        assert any("summary=10" in line for line in _lines(app))
        prompt = app.query_one("#prompt", ChatTextArea)
        assert not prompt.disabled


# agent 忙时 /compact 被拒绝，不发命令
async def test_compact_command_rejected_when_busy(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        client = _CompactClient()
        app._client = client  # type: ignore[assignment]
        app._session_id = "sess-1"
        app._busy = True

        await app.on_chat_text_area_submitted(
            _CompactEvent(_CompactArea("/compact"))  # type: ignore[arg-type]
        )

        assert client.commands == []
        assert _lines(app)[-1] == "agent busy or disconnected"


# 压缩失败：恢复输入框并显示错误
async def test_compact_error_restores_input(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        app._client = _BoomCompactClient()  # type: ignore[assignment]
        app._session_id = "sess-1"
        app._busy = True

        await app._do_compact()

        assert not app._busy
        prompt = app.query_one("#prompt", ChatTextArea)
        assert not prompt.disabled
        assert any("compact error" in line for line in _lines(app))


# ---- 权限审批 UI ----


def _permission_request(tool_use_id: str = "t1") -> PermissionRequestedEvent:
    return PermissionRequestedEvent(
        run_id="r1",
        tool_use_id=tool_use_id,
        tool_name="bash",
        params={"command": "echo hi"},
        param_preview="command='echo hi'",
        session_id="s1",
    )


class _FakePermissionClient:
    def __init__(self) -> None:
        self.commands: list[tuple[str, dict[str, Any], float | None]] = []

    async def send_command(
        self, method: str, params: dict[str, Any], timeout: float | None = 10.0
    ) -> dict[str, Any]:
        self.commands.append((method, params, timeout))
        return {"ok": True}


# 审批请求：日志里出现摘要，输入框上方挂选择控件，输入框标题变 permission required
async def test_permission_request_mounts_block_and_select(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(_permission_request())

        blocks = list(app.query(PermissionBlock))
        assert len(blocks) == 1
        assert "? permission" in _plain(blocks[0].content)
        assert "bash" in _plain(blocks[0].content)
        assert len(list(app.query(PermissionSelect))) == 1

        prompt = app.query_one("#prompt", ChatTextArea)
        assert prompt.disabled
        assert prompt.border_title == "permission required"


# 按 y：发送 permission.respond，卡片收缩，输入框仍保持禁用（run 还在跑）
async def test_permission_shortcut_sends_response(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test() as pilot:
        client = _FakePermissionClient()
        app._client = client  # type: ignore[assignment]
        app._session_id = "s1"

        await app._handle_event(_permission_request())
        await pilot.pause()
        await pilot.press("y")

        await wait_until(lambda: bool(client.commands))
        assert client.commands == [
            (
                "permission.respond",
                {
                    "type": "permission.respond",
                    "tool_use_id": "t1",
                    "decision": "allow_once",
                },
                10.0,
            )
        ]
        assert list(app.query(PermissionSelect)) == []
        block = app.query_one(PermissionBlock)
        assert "allowed (once)" in _plain(block.content)
        prompt = app.query_one("#prompt", ChatTextArea)
        assert prompt.disabled
        assert prompt.border_title == "agent is working..."


# 超时 / 断连触发的 denied 事件：卡片收缩，控件移除
async def test_permission_denied_event_resolves_the_block(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(_permission_request())
        await app._handle_event(
            PermissionDeniedEvent(run_id="r1", tool_use_id="t1", decision="timeout")
        )

        assert list(app.query(PermissionSelect)) == []
        block = app.query_one(PermissionBlock)
        assert "timed out" in _plain(block.content)
        assert "⏱" in _plain(block.content)


# 一轮结束：清掉可能残留的审批控件并恢复输入框
async def test_waiting_for_input_clears_pending_permission(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(_permission_request())
        await app._handle_event(
            SessionWaitingForInputEvent(session_id="s1", last_run_id="r1")
        )

        assert list(app.query(PermissionSelect)) == []
        assert app._pending_permission_blocks == {}
        prompt = app.query_one("#prompt", ChatTextArea)
        assert not prompt.disabled


# --replay 回放的历史审批只显示只读记录，不弹交互控件
async def test_replayed_permission_is_not_interactive(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        app._replay_run_id = "r1"
        await app._handle_event(_permission_request())

        assert list(app.query(PermissionSelect)) == []
        assert list(app.query(PermissionBlock)) == []
        assert any("(history)" in line for line in _lines(app))


# Enter 提交、Shift+Enter 换行；没连上 core 时提交只提示，不清空输入
async def test_chat_text_area_key_handling(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test() as pilot:
        prompt = app.query_one("#prompt", ChatTextArea)
        prompt.disabled = False
        prompt.focus()

        await pilot.press("shift+enter")
        assert prompt.text == "\n"

        prompt.text = "hello"
        await pilot.press("enter")
        await pilot.pause()

        assert prompt.text == "hello"
        assert _lines(app)[-1] == "agent busy or disconnected"


# skill 调用单独打一行
async def test_skill_event_renders_a_line(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(SkillInvokedEvent(skill_name="review", arguments="src/"))
        assert _lines(app) == ["▶ skill /review  src/"]


# 子 Agent 的 step / usage 被过滤，只留开始和结束两行
async def test_subagent_events_render_nested_progress(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(
            SubagentStartedEvent(
                run_id="child1234", parent_run_id="r1", description="plan"
            )
        )
        await app._handle_event(StepStartedEvent(run_id="child1234", step=1))
        await app._handle_event(StepFinishedEvent(run_id="child1234", step=1))
        await app._handle_event(
            LlmUsageEvent(
                run_id="child1234",
                input_tokens=1,
                output_tokens=2,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            )
        )
        await app._handle_event(
            SubagentFinishedEvent(
                run_id="child1234",
                parent_run_id="r1",
                status="success",
                elapsed_ms=1200,
            )
        )

        assert _lines(app) == [
            "┌─ plan  child123",
            "└─ ✓  plan  1.2s",
        ]


# 失败的子 Agent 显示 ✗ 和失败原因
async def test_failed_subagent_shows_reason(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(
            SubagentStartedEvent(
                run_id="child1234", parent_run_id="r1", description="run plan"
            )
        )
        await app._handle_event(
            SubagentFinishedEvent(
                run_id="child1234",
                parent_run_id="r1",
                status="failed",
                reason="llm_error",
                elapsed_ms=500,
            )
        )
        assert _lines(app) == ["┌─ run plan  child123", "└─ ✗  run plan  0.5s  llm_error"]


# 输入 / 时弹出补全框；过滤后选中会把命令填回输入框
async def test_slash_popup_filters_and_fills_prompt(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    app._slash_items = [
        ("compact", "compress context window"),
        ("review", "review code"),
        ("init", "init project"),
    ]
    async with app.run_test():
        await app.on_chat_text_area_slash_changed(ChatTextArea.SlashChanged("re"))

        popup = app.query_one(SlashCompleteWidget)
        assert popup.has_selection()

        app.on_slash_complete_widget_selected(SlashCompleteWidget.Selected("review"))
        prompt = app.query_one("#prompt", ChatTextArea)
        assert prompt.text == "/review "

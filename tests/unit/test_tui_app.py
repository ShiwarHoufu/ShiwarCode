from typing import Any

from rich.text import Text
from textual.containers import VerticalScroll
from textual.widgets import Label, Static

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
from shiwarcode.tui.app import LLMStreamBlock, ShiwarTuiApp, ToolCallBlock

_TOOL = {"run_id": "r1", "tool_use_id": "t1", "tool_name": "read_file"}


# #log-view 里已经挂载的 widget，按挂载顺序
def _children(app: ShiwarTuiApp) -> list[Any]:
    return list(app.query_one("#log-view", VerticalScroll).children)


# widget 上的文本内容；我们传给 Static 的都是 Text，没被当成 Rich 标记解析
def _plain(content: Any) -> str:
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


def _summary(block: ToolCallBlock) -> str:
    return _plain(block.query_one(".summary", Static).content)


def _detail(block: ToolCallBlock) -> str:
    return _plain(block.query_one(".detail", Static).content)


async def test_app_mounts_status_and_log_view(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)  # 这个端口上什么都没起，worker 只会连不上
    async with app.run_test():
        assert app.query_one("#status", Label) is not None
        assert app.query_one("#log-view", VerticalScroll) is not None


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
            "▶ run  r1  g",
            "  step 1  planning...",
            "  step 1  done",
            "  usage  in=1 out=2 cache_read=3",
            "■ run  success  1 steps",
        ]


async def test_failed_run_is_red_and_keeps_the_status(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(
            RunFinishedEvent(run_id="r1", status="failed", reason="llm_error", steps=2)
        )

        assert _lines(app) == ["■ run  failed  2 steps"]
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
        await app._handle_event(RunFinishedEvent(run_id="r1", status="success", steps=1))

        token_line, run_line = _children(app)
        assert isinstance(token_line.content, Text)
        assert token_line.content.plain == "[bold]not markup[/bold]"
        assert token_line.content.spans == []  # 没有任何样式：没被当成标记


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
        assert _summary(blocks[0]) == '  ✎ read_file  {"path": "a.txt"}'
        assert "expanded" not in blocks[0].classes


# 工具调用结束：摘要多一行结果预览和耗时，默认是折叠的
async def test_tool_block_summary_shows_the_result_and_elapsed(free_port: int) -> None:
    app = ShiwarTuiApp("127.0.0.1", free_port)
    async with app.run_test():
        await app._handle_event(ToolCallStartedEvent(**_TOOL, params={"path": "a.txt"}))
        await app._handle_event(ToolCallFinishedEvent(**_TOOL, elapsed_ms=3, output="hello"))

        block = _tool_blocks(app)[0]
        assert _summary(block) == '  ✎ read_file  {"path": "a.txt"}\n  ↳ hello  3ms'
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

        assert _summary(_tool_blocks(app)[0]) == '  ✎ read_file  {"path": "a.txt"}'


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
            '  ✎ read_file  {"path": "[bold]p[/bold]"}\n  ↳ [red]o[/red]  1ms'
        )
        assert "[bold]p[/bold]" in _detail(block)
        assert "[red]o[/red]" in _detail(block)

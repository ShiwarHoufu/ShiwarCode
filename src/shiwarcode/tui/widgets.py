import json
from typing import Any

from rich.markdown import Markdown
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Static, TextArea

_PARAMS_PREVIEW = 60  # 摘要里参数预览的最大字符数
_OUTPUT_PREVIEW = 50  # 摘要里结果预览的最大字符数

# 摘要里优先展示的关键参数；取不到再退化成前两个参数
_SUMMARY_KEYS: dict[str, tuple[str, ...]] = {
    "read_file": ("path",),
    "write_file": ("path",),
    "list_dir": ("path", "max_depth"),
    "bash": ("command",),
    "note_save": ("content",),
}


# 超长文本截断成预览，后面加省略号
def _preview(text: str, limit: int) -> str:
    return text[:limit] + "…" if len(text) > limit else text


# 每行前面缩进四个空格，让多行输出在展开视图里对齐
def _indent(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())


# 从工具参数里挑最适合摘要展示的字段，避免整段 JSON 占满一行
def _param_summary(
    tool_name: str, params: dict[str, Any], max_len: int = _PARAMS_PREVIEW
) -> str:
    keys = _SUMMARY_KEYS.get(tool_name, ())
    parts = [f"{key}={params[key]!r}" for key in keys if key in params]
    if not parts:
        parts = [f"{key}={value!r}" for key, value in list(params.items())[:2]]
    return _preview(", ".join(parts), max_len)


class LLMStreamBlock(Static):
    """在同一个 Static widget 里累积 LLM 流式 token：每来一个 token 就原地刷新。"""

    DEFAULT_CSS = "LLMStreamBlock { padding: 0 2; }"

    # 初始化为空文本块
    def __init__(self) -> None:
        super().__init__(Text(""))
        self._text = ""
        self._finalized = False

    # 追加一个 token 并刷新显示；用 Text 包一层，token 里的 [bold] 不会被当成 Rich 标记
    def append_token(self, token: str) -> None:
        if self._finalized:
            return
        self._text += token
        self.update(Text(self._text))

    # 流结束后把累积文本渲染成 Markdown；之后的 token 不再追加
    def finalize_markdown(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        if self._text.strip():
            self.update(Markdown(self._text, code_theme="monokai"))


class ToolCallBlock(Widget):
    """可折叠的工具调用块：折叠时只显示摘要，点击后换成完整的参数和输出。"""

    DEFAULT_CSS = """
    ToolCallBlock { height: auto; }
    ToolCallBlock > .summary { padding: 0 2; }
    ToolCallBlock > .detail { display: none; padding: 0 4; }
    ToolCallBlock.expanded > .summary { display: none; }
    ToolCallBlock.expanded > .detail { display: block; }
    """

    # 初始化工具调用信息；结果要等 tool.call_finished / call_failed 才回填
    def __init__(self, tool_name: str, params: dict[str, Any]) -> None:
        super().__init__()
        self._tool_name = tool_name
        self._params = dict(params)
        self._params_full = json.dumps(params, ensure_ascii=False)
        self._output = ""
        self._elapsed_ms = 0
        self._is_error = False
        self._finished = False

    def compose(self) -> ComposeResult:
        yield Static(self._summary(), classes="summary")
        yield Static(Text(""), classes="detail")

    # 生成摘要文本：工具名 + 关键参数；结束后再加一行结果预览和耗时
    def _summary(self) -> Text:
        if self._tool_name == "note_save" and self._finished and not self._is_error:
            return Text.assemble(
                ("  ✎ ", "yellow"),
                ("remembered", "green"),
                f"  {self._elapsed_ms}ms",
            )

        line = Text.assemble(("  ✎ ", "yellow"), (self._tool_name, "bold"))
        params_pre = _param_summary(self._tool_name, self._params)
        if params_pre:
            line.append("  ")
            line.append(params_pre, style="dim")
        if self._finished:
            color = "red" if self._is_error else "dim"
            hint = "  ▸ click to expand" if len(self._output) > _OUTPUT_PREVIEW else ""
            line.append("\n  ↳ ")
            line.append(_preview(self._output, _OUTPUT_PREVIEW), style=color)
            line.append(f"  {self._elapsed_ms}ms", style="dim")
            line.append(hint, style="dim")
        return line

    # 工具调用结束：回填结果并刷新摘要
    def set_result(self, output: str, elapsed_ms: int, *, is_error: bool = False) -> None:
        self._output = output
        self._elapsed_ms = elapsed_ms
        self._is_error = is_error
        self._finished = True
        self.query_one(".summary", Static).update(self._summary())

    # 点击切换展开 / 折叠；还没结束的工具调用不能展开（结果还没回来）
    def on_click(self) -> None:
        if not self._finished:
            return
        if "expanded" in self.classes:
            self.remove_class("expanded")
            return
        detail = Text()
        detail.append("  ✎ ", style="yellow")
        detail.append(self._tool_name, style="bold")
        detail.append(f"  {self._elapsed_ms}ms\n\n", style="dim")
        detail.append("params:\n", style="dim")
        detail.append(f"    {self._params_full}\n\n")
        detail.append("output:\n", style="dim")
        detail.append(f"{_indent(self._output) or '    (empty)'}\n\n")
        detail.append("  ▾ click to collapse", style="dim")
        self.query_one(".detail", Static).update(detail)
        self.add_class("expanded")


class PermissionBlock(Static):
    """日志流里的审批摘要：等待时提问，决策后收缩成一行结果。"""

    _LABEL_MAP: dict[str, str] = {
        "allow_once": "allowed (once)",
        "always_allow": "always allowed",
        "deny_once": "denied",
        "always_deny": "always denied",
        "timeout": "timed out",
    }

    # 初始化审批块：记录工具 ID、名称和参数摘要
    def __init__(self, tool_use_id: str, tool_name: str, param_preview: str) -> None:
        self._tool_use_id = tool_use_id
        self._tool_name = tool_name
        self._param_preview = param_preview
        self._resolved = False
        super().__init__(self._pending_text(), classes="log-line")

    # 生成等待审批时的文本
    def _pending_text(self) -> Text:
        text = Text()
        text.append("? permission", style="bold red")
        text.append("  ")
        text.append(self._tool_name, style="bold")
        if self._param_preview:
            text.append(f"  {self._param_preview}", style="dim")
        return text

    # 决策后换成一行摘要；同一个块只 resolve 一次
    def resolve(self, decision: str) -> None:
        if self._resolved:
            return
        self._resolved = True
        if decision == "timeout":
            icon, style = "⏱", "yellow"
        elif decision in ("allow_once", "always_allow"):
            icon, style = "✓", "bold green"
        else:
            icon, style = "✗", "bold red"

        text = Text()
        text.append(icon, style=style)
        text.append(" permission  ")
        text.append(self._tool_name, style="bold")
        if self._param_preview:
            text.append(f"  {self._param_preview}", style="dim")
        text.append(f"  {self._LABEL_MAP.get(decision, decision)}", style="dim")
        self.update(text)


class PermissionSelect(Static):
    """内联权限选择控件：挂在输入框上方，键盘焦点直达。"""

    can_focus = True

    DEFAULT_CSS = """
    PermissionSelect {
        height: auto;
        padding: 0 2;
        margin-bottom: 1;
    }
    """

    _CHOICES: tuple[tuple[str, str, str], ...] = (
        ("allow_once", "Allow once", "y / 1"),
        ("always_allow", "Always allow", "a / 2"),
        ("deny_once", "Deny", "n / 3"),
        ("always_deny", "Always deny", "d / 4"),
    )
    _KEY_MAP: dict[str, str] = {
        "y": "allow_once",
        "1": "allow_once",
        "a": "always_allow",
        "2": "always_allow",
        "n": "deny_once",
        "3": "deny_once",
        "d": "always_deny",
        "4": "always_deny",
    }

    # 用户作出决定时发布，携带工具 ID 和决策字符串
    class Decided(Message):
        def __init__(
            self, widget: "PermissionSelect", tool_use_id: str, decision: str
        ) -> None:
            self.widget = widget
            self.tool_use_id = tool_use_id
            self.decision = decision
            super().__init__()

    # 初始化控件，存储工具 ID（用于 IPC 回复）
    def __init__(self, tool_use_id: str) -> None:
        super().__init__("")
        self._tool_use_id = tool_use_id
        self._cursor = 0

    def on_mount(self) -> None:
        self.update(self._render_ui())
        self.focus()

    # 生成带光标高亮的选项列表
    def _render_ui(self) -> Text:
        text = Text()
        for i, (_, label, key_hint) in enumerate(self._CHOICES):
            if i > 0:
                text.append("\n")
            if i == self._cursor:
                text.append("  ❯ ", style="bold cyan")
                text.append(label, style="bold cyan")
            else:
                text.append(f"    {label}")
            text.append(f"  {key_hint}", style="dim")
        text.append("\n  ↑↓ navigate   enter confirm", style="dim")
        return text

    # 方向键导航；快捷键直接选择；enter 确认光标位置
    def on_key(self, event: events.Key) -> None:
        key = event.key
        if key in ("up", "k"):
            event.stop()
            self._cursor = (self._cursor - 1) % len(self._CHOICES)
            self.update(self._render_ui())
        elif key in ("down", "j"):
            event.stop()
            self._cursor = (self._cursor + 1) % len(self._CHOICES)
            self.update(self._render_ui())
        elif key == "enter":
            event.stop()
            self._pick(self._CHOICES[self._cursor][0])
        else:
            decision = self._KEY_MAP.get(key)
            if decision is not None:
                event.stop()
                self._pick(decision)

    # 发布决策消息，由宿主 App 负责 IPC 回复和控件清理
    def _pick(self, decision: str) -> None:
        self.post_message(self.Decided(self, self._tool_use_id, decision))


class SlashCompleteWidget(Static):
    """输入 / 时显示可用命令，支持过滤、上下移动与选中。"""

    can_focus = False

    DEFAULT_CSS = """
    SlashCompleteWidget {
        height: auto;
        max-height: 12;
        padding: 0 1;
        margin: 0 2;
        background: $surface;
        border: round $surface-lighten-2;
    }
    """

    # 用户选中某条命令时发布
    class Selected(Message):
        def __init__(self, skill_name: str) -> None:
            self.skill_name = skill_name
            super().__init__()

    # 初始化，接收全量 (name, description) 列表
    def __init__(self, items: list[tuple[str, str]]) -> None:
        super().__init__("")
        self._all_items = list(items)
        self._filtered = list(items)
        self._cursor = 0

    # 根据查询字符串筛选列表，重置光标并重新渲染
    def set_query(self, query: str) -> None:
        lowered = query.lower()
        self._filtered = [
            (name, desc) for name, desc in self._all_items if not lowered or lowered in name.lower()
        ]
        self._cursor = min(self._cursor, max(0, len(self._filtered) - 1))
        if self.is_attached:
            self._redraw()

    # 向上移动光标并重新渲染
    def move_up(self) -> None:
        if self._filtered:
            self._cursor = (self._cursor - 1) % len(self._filtered)
            self._redraw()

    # 向下移动光标并重新渲染
    def move_down(self) -> None:
        if self._filtered:
            self._cursor = (self._cursor + 1) % len(self._filtered)
            self._redraw()

    # 选中当前光标项并发布 Selected 消息
    def select_current(self) -> None:
        if self._filtered:
            self.post_message(self.Selected(self._filtered[self._cursor][0]))

    # 返回当前是否有可选项
    def has_selection(self) -> bool:
        return bool(self._filtered)

    def on_mount(self) -> None:
        self._redraw()

    # 渲染筛选后的命令列表；用 Text 拼接，描述里的方括号不会被当成 markup
    def _redraw(self) -> None:
        if not self._filtered:
            self.update(Text("  no matching commands", style="dim"))
            return

        lines = Text()
        for index, (name, description) in enumerate(self._filtered):
            if index == self._cursor:
                lines.append("  ❯ ", style="bold cyan")
                lines.append(f"/{name}", style="bold cyan")
            else:
                lines.append("    ", style="")
                lines.append(f"/{name}", style="cyan")
            if description:
                lines.append(f"  {description}", style="dim")
            lines.append("\n")
        lines.append("  ↑↓ navigate   tab/enter select   esc dismiss", style="dim")
        self.update(lines)


class ChatTextArea(TextArea):
    """Enter 提交；Cmd/Shift/Alt+Enter 换行。"""

    DEFAULT_CSS = """
    ChatTextArea {
        height: auto;
        min-height: 3;
        max-height: 12;
        border: round $surface-lighten-2;
        background: $background;
        padding: 0 1;
        margin: 1 2;
        scrollbar-size-vertical: 1;
    }
    ChatTextArea:focus {
        border: round $accent;
    }
    """

    # 自定义提交消息，宿主 App 用 on_chat_text_area_submitted 接收
    class Submitted(Message):
        def __init__(self, area: "ChatTextArea") -> None:
            self.text_area = area
            self.value = area.text
            super().__init__()

    # 文本以 / 开头且没有空格时发布查询串；None 表示收起补全弹窗
    class SlashChanged(Message):
        def __init__(self, query: str | None) -> None:
            self.query = query
            super().__init__()

    # 文本变化时检测 / 前缀，通知宿主 App 更新补全弹窗
    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        text = self.text
        if text.startswith("/") and " " not in text:
            self.post_message(self.SlashChanged(text[1:]))
        else:
            self.post_message(self.SlashChanged(None))

    # Enter 提交；↑↓/Tab/Esc 路由到补全弹窗；Cmd/Shift/Alt+Enter 插入换行
    async def _on_key(self, event: events.Key) -> None:
        key = event.key

        popup: SlashCompleteWidget | None
        try:
            popup = self.app.query_one(SlashCompleteWidget)
        except NoMatches:
            popup = None

        if key == "enter":
            event.stop()
            event.prevent_default()
            if popup is not None and popup.has_selection():
                popup.select_current()
                return
            if self.text.strip():
                self.post_message(self.Submitted(self))
            return
        if key in ("alt+enter", "shift+enter", "ctrl+j", "super+enter"):
            event.stop()
            event.prevent_default()
            if not self.read_only:
                self.insert("\n")
            return
        if popup is not None:
            if key == "up":
                event.stop()
                event.prevent_default()
                popup.move_up()
                return
            if key == "down":
                event.stop()
                event.prevent_default()
                popup.move_down()
                return
            if key == "tab":
                event.stop()
                event.prevent_default()
                popup.select_current()
                return
            if key == "escape":
                event.stop()
                event.prevent_default()
                self.post_message(self.SlashChanged(None))
                return
        await super()._on_key(event)

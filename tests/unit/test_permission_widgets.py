import pytest
from textual.app import App, ComposeResult

from shiwarcode.tui.widgets import PermissionBlock, PermissionSelect


class _SelectApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.decisions: list[tuple[str, str]] = []

    def compose(self) -> ComposeResult:
        yield PermissionSelect("tool-1")

    def on_permission_select_decided(self, message: PermissionSelect.Decided) -> None:
        self.decisions.append((message.tool_use_id, message.decision))


# y/a/n/d 和 1/2/3/4 都能直接选中对应决策
@pytest.mark.parametrize(
    ("key", "decision"),
    [
        ("y", "allow_once"),
        ("1", "allow_once"),
        ("a", "always_allow"),
        ("2", "always_allow"),
        ("n", "deny_once"),
        ("3", "deny_once"),
        ("d", "always_deny"),
        ("4", "always_deny"),
    ],
)
async def test_shortcut_keys_emit_decided(key: str, decision: str) -> None:
    app = _SelectApp()
    async with app.run_test() as pilot:
        await pilot.press(key)
        assert app.decisions == [("tool-1", decision)]


# 方向键移动光标，enter 确认
async def test_arrow_navigation_and_enter() -> None:
    app = _SelectApp()
    async with app.run_test() as pilot:
        await pilot.press("down")
        await pilot.press("down")
        await pilot.press("enter")
        assert app.decisions == [("tool-1", "deny_once")]


# 在第一个选项上按 up 会回绕到最后一个
async def test_up_wraps_around() -> None:
    app = _SelectApp()
    async with app.run_test() as pilot:
        await pilot.press("up")
        await pilot.press("enter")
        assert app.decisions == [("tool-1", "always_deny")]


class _BlockApp(App[None]):
    def compose(self) -> ComposeResult:
        yield PermissionBlock("tool-1", "bash", "command='echo hi'")


# 等待时显示 ? permission；决策后换成带图标的一行摘要
@pytest.mark.parametrize(
    ("decision", "icon", "label"),
    [
        ("allow_once", "✓", "allowed (once)"),
        ("always_allow", "✓", "always allowed"),
        ("deny_once", "✗", "denied"),
        ("always_deny", "✗", "always denied"),
        ("timeout", "⏱", "timed out"),
    ],
)
async def test_block_resolve_renders_decision(
    decision: str, icon: str, label: str
) -> None:
    app = _BlockApp()
    async with app.run_test():
        block = app.query_one(PermissionBlock)
        assert "? permission" in str(block.content)
        assert "bash" in str(block.content)

        block.resolve(decision)
        text = str(block.content)
        assert icon in text
        assert label in text
        assert "bash" in text


# 同一个块只 resolve 一次，后续事件不会覆盖已展示的决策
async def test_block_resolves_only_once() -> None:
    app = _BlockApp()
    async with app.run_test():
        block = app.query_one(PermissionBlock)
        block.resolve("deny_once")
        block.resolve("allow_once")
        text = str(block.content)
        assert "denied" in text
        assert "allowed" not in text

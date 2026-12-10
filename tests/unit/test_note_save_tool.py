from pathlib import Path

import pytest
from pydantic import ValidationError

from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.tools.builtin.note_save import NoteSaveTool


# 构造一个绑定到 sess-1 / run-1 的工具和它的 store
def _tool(tmp_path: Path) -> tuple[NoteSaveTool, SessionStore]:
    store = SessionStore(tmp_path)
    return NoteSaveTool(store, "sess-1", "run-1"), store


# 正常调用会把去掉首尾空白的 content 追进 notes.md，并带上 run_id
async def test_note_save_appends_note(tmp_path: Path) -> None:
    tool, store = _tool(tmp_path)

    result = await tool.invoke({"content": "  Python 3.12  "})

    assert result.content == "saved"
    assert not result.is_error
    notes = store.read_notes("sess-1")
    assert notes.startswith("## Note (")
    assert "run-1" in notes
    assert "Python 3.12" in notes


# 空内容返回工具错误，不创建 notes.md
async def test_note_save_rejects_empty_content(tmp_path: Path) -> None:
    tool, store = _tool(tmp_path)

    result = await tool.invoke({"content": "   "})

    assert result.is_error
    assert result.error_type == "runtime_error"
    assert store.read_notes("sess-1") == ""


# 缺少 content 参数在参数模型层就被拒绝，不写文件
async def test_note_save_rejects_missing_content(tmp_path: Path) -> None:
    tool, store = _tool(tmp_path)

    with pytest.raises(ValidationError):
        await tool.invoke({})

    assert store.read_notes("sess-1") == ""


# 多次调用按顺序追加，不覆盖已有笔记
async def test_note_save_appends_multiple_notes(tmp_path: Path) -> None:
    tool, store = _tool(tmp_path)

    await tool.invoke({"content": "first"})
    await tool.invoke({"content": "second"})

    notes = store.read_notes("sess-1")
    assert notes.index("first") < notes.index("second")
    assert notes.count("## Note (") == 2

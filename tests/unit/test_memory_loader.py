from __future__ import annotations

from pathlib import Path

import pytest

from shiwarcode.core.memory.loader import load_context_file


# 文件存在时返回去掉首尾空白的完整内容
def test_load_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "context.md"
    path.write_text("  # My Context\n- item one\n", encoding="utf-8")
    assert load_context_file(path) == "# My Context\n- item one"


# 文件不存在时返回空字符串
def test_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_context_file(tmp_path / "nonexistent.md") == ""


# 文件存在但只有空白时返回空字符串
def test_blank_file_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "context.md"
    path.write_text("   \n\n  ", encoding="utf-8")
    assert load_context_file(path) == ""


# 路径是目录时返回空字符串，不抛 IsADirectoryError
def test_directory_returns_empty(tmp_path: Path) -> None:
    assert load_context_file(tmp_path) == ""


# 空路径表示关闭该层记忆
def test_empty_path_returns_empty() -> None:
    assert load_context_file("") == ""


# ~ 会展开成用户 home
def test_expanduser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "context.md").write_text("home rule", encoding="utf-8")
    assert load_context_file("~/context.md") == "home rule"

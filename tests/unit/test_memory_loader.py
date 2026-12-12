from __future__ import annotations

from pathlib import Path

import pytest

from shiwarcode.core.memory.loader import load_context_file, load_project_context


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


# 相对路径按 workspace root 解析，而不是进程 cwd
def test_project_context_is_relative_to_workspace_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    root = tmp_path / "projA"
    (root / ".shiwar").mkdir(parents=True)
    (root / ".shiwar" / "context.md").write_text("A rule", encoding="utf-8")
    (cwd / ".shiwar").mkdir()
    (cwd / ".shiwar" / "context.md").write_text("cwd rule", encoding="utf-8")

    assert load_project_context(root, ".shiwar/context.md") == "A rule"


# 绝对路径不拼到 root 下
def test_project_context_absolute_path_is_used_as_is(tmp_path: Path) -> None:
    path = tmp_path / "custom.md"
    path.write_text("custom rule", encoding="utf-8")
    assert load_project_context(tmp_path / "projA", path) == "custom rule"


# ~ 路径原样展开，不拼到 root 下
def test_project_context_expands_user_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "context.md").write_text("home rule", encoding="utf-8")
    assert load_project_context(tmp_path / "projA", "~/context.md") == "home rule"


# 空路径关闭该层记忆；文件不存在时返回空字符串
def test_project_context_empty_and_missing(tmp_path: Path) -> None:
    assert load_project_context(tmp_path, "") == ""
    assert load_project_context(tmp_path, ".shiwar/nope.md") == ""

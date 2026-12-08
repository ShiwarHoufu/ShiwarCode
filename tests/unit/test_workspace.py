from pathlib import Path

import pytest

from shiwarcode.core.tools.workspace import resolve_in_workspace


# 相对路径解析成 workspace 内的绝对路径
def test_relative_path_resolves_inside_the_workspace(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    assert resolve_in_workspace(tmp_path, "a.txt") == (tmp_path / "a.txt").resolve()


# 子目录里的相对路径同样落在 workspace 内
def test_relative_path_in_subdirectory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    assert resolve_in_workspace(tmp_path, "sub/a.txt") == (tmp_path / "sub" / "a.txt").resolve()


# .. 逃出 workspace 一律拒绝，错误信息里带上原始路径
def test_parent_traversal_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(PermissionError, match=r"path outside the workspace: \.\./secret\.txt"):
        resolve_in_workspace(workspace, "../secret.txt")


# 多层 .. 逃出 workspace 也拒绝
def test_deep_traversal_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "sub").mkdir(parents=True)
    with pytest.raises(PermissionError):
        resolve_in_workspace(workspace, "sub/../../secret.txt")


# workspace 之外的绝对路径拒绝（只查 ".." 片段的实现漏掉这一种）
def test_absolute_path_outside_the_workspace_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(PermissionError):
        resolve_in_workspace(workspace, str(outside))


# 落在 workspace 内的绝对路径允许
def test_absolute_path_inside_the_workspace_is_allowed(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    assert resolve_in_workspace(tmp_path, str(tmp_path / "a.txt")) == (tmp_path / "a.txt").resolve()


# 绕了一圈但没出 workspace 的 .. 允许
def test_traversal_that_stays_inside_is_allowed(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    assert resolve_in_workspace(tmp_path, "sub/../a.txt") == (tmp_path / "a.txt").resolve()


# 路径不存在时不抛错：write_file 要先解析再创建父目录
def test_missing_path_is_resolved_without_raising(tmp_path: Path) -> None:
    assert resolve_in_workspace(tmp_path, "nope/deeper/a.txt") == (
        tmp_path / "nope" / "deeper" / "a.txt"
    ).resolve()


# root 自己没规范化（带 ..）也能正确判断越界
def test_unresolved_root_is_accepted(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    root = tmp_path / "workspace" / "sub" / ".."
    (workspace / "sub").mkdir()
    assert resolve_in_workspace(root, "sub/a.txt") == (workspace / "sub" / "a.txt").resolve()
    with pytest.raises(PermissionError):
        resolve_in_workspace(root, "../../secret.txt")

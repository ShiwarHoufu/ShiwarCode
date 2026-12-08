from pathlib import Path

import pytest

from shiwarcode.core.tools.base import ToolResult
from shiwarcode.core.tools.builtin.write_file import _MAX_BYTES, WriteFileTool


# 新建文件并写入内容，返回写入的字节数
async def test_creates_a_new_file(tmp_path: Path) -> None:
    result = await WriteFileTool(tmp_path).invoke({"path": "a.txt", "content": "hello"})
    assert result == ToolResult(content="wrote 5 bytes to a.txt")
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hello"


# 父目录不存在时自动创建
async def test_creates_missing_parent_directories(tmp_path: Path) -> None:
    result = await WriteFileTool(tmp_path).invoke({"path": "a/b/c.txt", "content": "x"})
    assert result.content == "wrote 1 bytes to a/b/c.txt"
    assert (tmp_path / "a" / "b" / "c.txt").read_text(encoding="utf-8") == "x"


# 已有文件被整体覆盖（不是追加）
async def test_overwrites_an_existing_file(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("old content that is longer", encoding="utf-8")
    await WriteFileTool(tmp_path).invoke({"path": "a.txt", "content": "new"})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "new"


# 写进磁盘的字节和 content 完全一致：换行不被转换，中文 / emoji 按 UTF-8 计字节数
async def test_writes_the_exact_bytes(tmp_path: Path) -> None:
    content = "line1\nline2\r\n中文😀"
    result = await WriteFileTool(tmp_path).invoke({"path": "a.txt", "content": content})
    assert (tmp_path / "a.txt").read_bytes() == content.encode("utf-8")
    assert result.content == f"wrote {len(content.encode('utf-8'))} bytes to a.txt"


# .. 越界拒绝，workspace 外的文件不受影响
async def test_parent_traversal_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(PermissionError):
        await WriteFileTool(workspace).invoke({"path": "../secret.txt", "content": "x"})
    assert not (tmp_path / "secret.txt").exists()


# workspace 之外的绝对路径拒绝
async def test_absolute_path_outside_workspace_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    with pytest.raises(PermissionError):
        await WriteFileTool(workspace).invoke({"path": str(outside), "content": "x"})
    assert not outside.exists()


# 绕了一圈但没出 workspace 的 .. 允许
async def test_traversal_that_stays_inside_is_allowed(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    await WriteFileTool(tmp_path).invoke({"path": "sub/../a.txt", "content": "x"})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "x"


# 超 1MB 拒绝，且不创建文件
async def test_content_over_the_limit_is_rejected(tmp_path: Path) -> None:
    content = "a" * (_MAX_BYTES + 1)
    result = await WriteFileTool(tmp_path).invoke({"path": "big.txt", "content": content})
    assert result.is_error
    assert result.error_type == "runtime_error"
    assert result.content == f"content too large: {_MAX_BYTES + 1} bytes (limit {_MAX_BYTES} bytes)"
    assert not (tmp_path / "big.txt").exists()


# 刚好 1MB 可以写
async def test_content_at_the_limit_is_written(tmp_path: Path) -> None:
    result = await WriteFileTool(tmp_path).invoke({"path": "big.txt", "content": "a" * _MAX_BYTES})
    assert result.content == f"wrote {_MAX_BYTES} bytes to big.txt"
    assert (tmp_path / "big.txt").stat().st_size == _MAX_BYTES


# 按字节数算上限：字符数不到 1MB 但 UTF-8 编码后超过，也拒绝
async def test_limit_is_measured_in_bytes_not_characters(tmp_path: Path) -> None:
    content = "中" * (_MAX_BYTES // 3 + 1)  # 每个字 3 字节
    result = await WriteFileTool(tmp_path).invoke({"path": "big.txt", "content": content})
    assert result.is_error
    assert not (tmp_path / "big.txt").exists()


# 路径指向一个已存在的目录：write_text 抛 OSError，由 invoke_tool 转成错误结果
# POSIX 是 IsADirectoryError，Windows 是 PermissionError
async def test_writing_to_a_directory_raises(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    with pytest.raises((IsADirectoryError, PermissionError)):
        await WriteFileTool(tmp_path).invoke({"path": "sub", "content": "x"})


# 不传 workspace_root 时以当前工作目录为根
async def test_defaults_to_the_current_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    await WriteFileTool().invoke({"path": "a.txt", "content": "cwd"})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "cwd"

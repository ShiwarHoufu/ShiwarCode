from pathlib import Path

import pytest

from shiwarcode.core.tools.base import ToolResult
from shiwarcode.core.tools.builtin.read_file import _MAX_BYTES, ReadFileTool


async def test_reads_file_content(tmp_path: Path) -> None:
    # 用 write_bytes 写入，Windows 上 write_text 会把 \n 换成 \r\n
    (tmp_path / "a.txt").write_bytes(b"hello\nworld")
    result = await ReadFileTool(tmp_path).invoke({"path": "a.txt"})
    assert result == ToolResult(content="hello\nworld")


async def test_reads_file_in_subdirectory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("nested", encoding="utf-8")
    result = await ReadFileTool(tmp_path).invoke({"path": "sub/a.txt"})
    assert result.content == "nested"


async def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        await ReadFileTool(tmp_path).invoke({"path": "nope.txt"})


async def test_parent_traversal_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    with pytest.raises(PermissionError):
        await ReadFileTool(workspace).invoke({"path": "../secret.txt"})


async def test_absolute_path_outside_workspace_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(PermissionError):
        await ReadFileTool(workspace).invoke({"path": str(outside)})


async def test_traversal_that_stays_inside_is_allowed(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("inside", encoding="utf-8")
    result = await ReadFileTool(tmp_path).invoke({"path": "sub/../a.txt"})
    assert result.content == "inside"


async def test_large_file_is_truncated(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_bytes(b"a" * (_MAX_BYTES + 10))
    result = await ReadFileTool(tmp_path).invoke({"path": "big.txt"})
    assert result.content == "a" * _MAX_BYTES + "\n[truncated]"


async def test_file_at_the_limit_is_not_truncated(tmp_path: Path) -> None:
    (tmp_path / "limit.txt").write_bytes(b"a" * _MAX_BYTES)
    result = await ReadFileTool(tmp_path).invoke({"path": "limit.txt"})
    assert result.content == "a" * _MAX_BYTES


async def test_invalid_utf8_is_replaced(tmp_path: Path) -> None:
    (tmp_path / "bin.txt").write_bytes(b"ok\xff\xfe")
    result = await ReadFileTool(tmp_path).invoke({"path": "bin.txt"})
    assert result.content == "ok��"


async def test_defaults_to_the_current_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "a.txt").write_text("cwd", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    result = await ReadFileTool().invoke({"path": "a.txt"})
    assert result.content == "cwd"

from pathlib import Path

import pytest

from shiwarcode.core.tools.builtin.list_dir import _MAX_DEPTH, _MAX_ENTRIES, ListDirTool


# 建一个目录并往里写空文件
def _make(directory: Path, *names: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_text("", encoding="utf-8")


# 单层：目录在前、文件在后，各按名字排序，目录带 /
async def test_single_level_tree(tmp_path: Path) -> None:
    _make(tmp_path, "b.txt", "a.txt")
    _make(tmp_path / "z_dir")
    result = await ListDirTool(tmp_path).invoke({"path": "."})
    assert result.content == "./\n├── z_dir/\n├── a.txt\n└── b.txt"


# 多层：连接线正确延续（│   / 四个空格）
async def test_nested_tree_uses_the_right_connectors(tmp_path: Path) -> None:
    _make(tmp_path / "a", "c.txt", "d.txt")
    _make(tmp_path / "b" / "inner", "e.txt")
    _make(tmp_path, "top.txt")
    result = await ListDirTool(tmp_path).invoke({"path": ".", "max_depth": 3})
    assert result.content == "\n".join(
        [
            "./",
            "├── a/",
            "│   ├── c.txt",
            "│   └── d.txt",
            "├── b/",
            "│   └── inner/",
            "│       └── e.txt",
            "└── top.txt",
        ]
    )


# 深度截断：max_depth=1 只列根目录这一层，不报错也不提示
async def test_depth_limit_stops_recursion(tmp_path: Path) -> None:
    _make(tmp_path / "a" / "b", "deep.txt")
    _make(tmp_path, "top.txt")
    result = await ListDirTool(tmp_path).invoke({"path": ".", "max_depth": 1})
    assert result.content == "./\n├── a/\n└── top.txt"


# 默认深度是 2：能看到孙目录里的文件，看不到曾孙
async def test_default_depth_is_two(tmp_path: Path) -> None:
    _make(tmp_path / "a" / "b", "deep.txt")
    _make(tmp_path / "a", "mid.txt")
    result = await ListDirTool(tmp_path).invoke({"path": "."})
    assert result.content == "./\n└── a/\n    ├── b/\n    └── mid.txt"


# 超过上限的 max_depth 被夹到 _MAX_DEPTH，而不是直接报错
async def test_depth_above_the_limit_is_clamped(tmp_path: Path) -> None:
    deep = tmp_path
    for name in ("a", "b", "c", "d", "e"):
        deep = deep / name
    _make(deep, "leaf.txt")
    result = await ListDirTool(tmp_path).invoke({"path": ".", "max_depth": 99})
    lines = result.content.splitlines()
    assert len(lines) == _MAX_DEPTH + 1  # 根行 + 每层一个条目，e/ 和 leaf.txt 看不到
    assert lines[-1].strip() == "└── d/"


# max_depth 小于 1 时夹到 1（0 不表示"只输出根行"）
async def test_depth_below_one_is_clamped(tmp_path: Path) -> None:
    _make(tmp_path / "a", "c.txt")
    _make(tmp_path, "top.txt")
    result = await ListDirTool(tmp_path).invoke({"path": ".", "max_depth": 0})
    assert result.content == "./\n├── a/\n└── top.txt"


# 条目截断：只列前 _MAX_ENTRIES 个，并且只出现一次截断标记
async def test_entry_limit_truncates_once(tmp_path: Path) -> None:
    _make(tmp_path / "sub", *[f"f{i:03d}.txt" for i in range(10)])
    _make(tmp_path, *[f"f{i:03d}.txt" for i in range(_MAX_ENTRIES)])
    result = await ListDirTool(tmp_path).invoke({"path": ".", "max_depth": 2})
    lines = result.content.splitlines()
    entries = [line for line in lines if not line.endswith("(truncated)")]
    assert len(entries) == _MAX_ENTRIES + 1  # 根行 + 200 个条目
    assert [line for line in lines if line.endswith("(truncated)")] == ["... (truncated)"]


# 隐藏文件 / 目录也列出
async def test_hidden_entries_are_included(tmp_path: Path) -> None:
    _make(tmp_path / ".hidden_dir", "x.txt")
    _make(tmp_path, ".env")
    result = await ListDirTool(tmp_path).invoke({"path": "."})
    assert result.content == "./\n├── .hidden_dir/\n│   └── x.txt\n└── .env"


# 空目录只有根行
async def test_empty_directory(tmp_path: Path) -> None:
    result = await ListDirTool(tmp_path).invoke({"path": "."})
    assert result.content == "./"


# 列子目录：根行显示的是传入的路径
async def test_lists_a_subdirectory(tmp_path: Path) -> None:
    _make(tmp_path / "sub", "a.txt")
    result = await ListDirTool(tmp_path).invoke({"path": "sub"})
    assert result.content == "sub/\n└── a.txt"


# 路径末尾的 / 不影响根行
async def test_trailing_slash_in_path(tmp_path: Path) -> None:
    _make(tmp_path / "sub", "a.txt")
    result = await ListDirTool(tmp_path).invoke({"path": "sub/"})
    assert result.content == "sub/\n└── a.txt"


# 不传 path 时列当前工作目录
async def test_defaults_to_the_current_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _make(tmp_path, "a.txt")
    monkeypatch.chdir(tmp_path)
    result = await ListDirTool().invoke({})
    assert result.content == "./\n└── a.txt"


# .. 越界拒绝
async def test_parent_traversal_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(PermissionError):
        await ListDirTool(workspace).invoke({"path": "../"})


# workspace 之外的绝对路径拒绝
async def test_absolute_path_outside_workspace_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(PermissionError):
        await ListDirTool(workspace).invoke({"path": str(outside)})


# 目录不存在
async def test_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no such directory: nope"):
        await ListDirTool(tmp_path).invoke({"path": "nope"})


# 路径是文件不是目录
async def test_path_to_a_file_raises(tmp_path: Path) -> None:
    _make(tmp_path, "a.txt")
    with pytest.raises(NotADirectoryError, match="not a directory: a.txt"):
        await ListDirTool(tmp_path).invoke({"path": "a.txt"})


# max_depth 不是整数：ValueError，由 invoke_tool 转成错误结果
async def test_non_integer_depth_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        await ListDirTool(tmp_path).invoke({"path": ".", "max_depth": "deep"})

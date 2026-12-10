from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.workspace import resolve_in_workspace

_MAX_DEPTH = 4
_MAX_ENTRIES = 200
_DEFAULT_DEPTH = 2


class ListDirParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str = "."
    max_depth: int = Field(default=_DEFAULT_DEPTH, ge=1, le=_MAX_DEPTH)


class ListDirTool(BaseTool):
    params_model = ListDirParams
    name = "list_dir"
    description = (
        "List the contents of a directory as a tree. "
        "Path must be relative to the current working directory. "
        "Directories come first, then files, each sorted by name; "
        "hidden entries (starting with .) are included. "
        f"Maximum depth is {_MAX_DEPTH} levels, maximum total entries is {_MAX_ENTRIES}."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the directory (default '.').",
            },
            "max_depth": {
                "type": "integer",
                "description": (
                    f"How many levels deep to recurse "
                    f"(default {_DEFAULT_DEPTH}, min 1, max {_MAX_DEPTH})."
                ),
            },
        },
        "required": [],
    }

    # workspace_root 限定可列出的范围，默认当前工作目录
    def __init__(self, workspace_root: Path | None = None) -> None:
        self._root = (workspace_root or Path.cwd()).resolve()

    # 以树状格式列出目录内容；深度和条目数有上限，超出时只标一次截断
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        p = ListDirParams.model_validate(params)
        path_str = p.path
        max_depth = p.max_depth

        root = resolve_in_workspace(self._root, path_str)
        if not root.exists():
            raise FileNotFoundError(f"no such directory: {path_str}")
        if not root.is_dir():
            raise NotADirectoryError(f"not a directory: {path_str}")

        lines: list[str] = [f"{path_str.rstrip('/')}/"]
        count = 0
        truncated = False

        def _walk(directory: Path, depth: int, prefix: str) -> None:
            nonlocal count, truncated
            if depth > max_depth:
                return
            entries = sorted(directory.iterdir(), key=lambda e: (e.is_file(), e.name))
            for i, entry in enumerate(entries):
                if count >= _MAX_ENTRIES:
                    lines.append(f"{prefix}... (truncated)")
                    truncated = True
                    return
                last = i == len(entries) - 1
                connector = "└── " if last else "├── "
                suffix = "/" if entry.is_dir() else ""
                lines.append(f"{prefix}{connector}{entry.name}{suffix}")
                count += 1
                if entry.is_dir() and depth < max_depth:
                    _walk(entry, depth + 1, prefix + ("    " if last else "│   "))
                    if truncated:  # 已经截断了，上层不用再往下走
                        return

        _walk(root, 1, "")
        return ToolResult(content="\n".join(lines))

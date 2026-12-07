from pathlib import Path
from typing import Any

from shiwarcode.core.tools.base import BaseTool, ToolResult

_MAX_BYTES = 512 * 1024  # 512 KB


class ReadFileTool(BaseTool):
    name = "read_file"
    description = (
        "Read the text content of a file. "
        "Path must be relative to the current working directory. "
        "Files larger than 512 KB are truncated."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file (relative to current working directory).",
            }
        },
        "required": ["path"],
    }

    # workspace_root 限定可读取的范围，默认当前工作目录
    def __init__(self, workspace_root: Path | None = None) -> None:
        self._root = (workspace_root or Path.cwd()).resolve()

    # 读取文件内容；超 512KB 截断；工作目录之外的文件一律拒绝
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        path_str = str(params["path"])
        path = (self._root / path_str).resolve()
        if not path.is_relative_to(self._root):
            raise PermissionError(f"path outside the workspace: {path_str}")

        raw = path.read_bytes()  # 文件不存在时抛 FileNotFoundError
        truncated = len(raw) > _MAX_BYTES
        text = raw[:_MAX_BYTES].decode("utf-8", errors="replace")
        if truncated:
            text += "\n[truncated]"

        return ToolResult(content=text)

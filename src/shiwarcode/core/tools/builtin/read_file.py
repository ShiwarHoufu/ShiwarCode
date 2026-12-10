from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.workspace import resolve_in_workspace

_MAX_BYTES = 512 * 1024  # 512 KB


class ReadFileParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str


class ReadFileTool(BaseTool):
    params_model = ReadFileParams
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
        path_str = ReadFileParams.model_validate(params).path
        path = resolve_in_workspace(self._root, path_str)

        raw = path.read_bytes()  # 文件不存在时抛 FileNotFoundError
        truncated = len(raw) > _MAX_BYTES
        text = raw[:_MAX_BYTES].decode("utf-8", errors="replace")
        if truncated:
            text += "\n[truncated]"

        return ToolResult(content=text)

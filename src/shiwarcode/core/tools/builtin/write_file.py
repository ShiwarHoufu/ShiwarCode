from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.workspace import resolve_in_workspace

_MAX_BYTES = 1 * 1024 * 1024  # 1 MB


class WriteFileParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    path: str
    content: str


class WriteFileTool(BaseTool):
    params_model = WriteFileParams
    name = "write_file"
    description = (
        "Write text content to a file, creating it (and any parent directories) if it "
        "does not exist, or overwriting it if it does. "
        "Path must be relative to the current working directory. "
        "Content size is limited to 1 MB."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file (relative to current working directory).",
            },
            "content": {
                "type": "string",
                "description": "Text content to write.",
            },
        },
        "required": ["path", "content"],
    }

    # workspace_root 限定可写入的范围，默认当前工作目录
    def __init__(self, workspace_root: Path | None = None) -> None:
        self._root = (workspace_root or Path.cwd()).resolve()

    # 写入文件内容；超 1MB 拒绝（不落盘）；工作目录之外一律拒绝；自动创建父目录
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        p = WriteFileParams.model_validate(params)
        path_str = p.path
        content = p.content
        path = resolve_in_workspace(self._root, path_str)

        encoded = content.encode("utf-8")
        if len(encoded) > _MAX_BYTES:
            return ToolResult(
                content=f"content too large: {len(encoded)} bytes (limit {_MAX_BYTES} bytes)",
                is_error=True,
                error_type="runtime_error",
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n"：不做换行转换，写进磁盘的字节和 content.encode() 完全一致，
        # 返回的字节数才是真的（Windows 上默认会把 \n 换成 \r\n）
        path.write_text(content, encoding="utf-8", newline="\n")

        return ToolResult(content=f"wrote {len(encoded)} bytes to {path_str}")

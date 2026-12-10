import asyncio
import locale
import sys
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field

from shiwarcode.core.tools.base import BaseTool, ToolResult

_MAX_OUTPUT_BYTES = 64 * 1024  # 64 KB
_DEFAULT_TIMEOUT = 60
_MAX_TIMEOUT = 120
_KILL_GRACE = 2.0  # 超时后等子进程收尾的最长时间
_SHELL = "cmd.exe" if sys.platform == "win32" else "sh"


class BashParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    command: str
    timeout: int = Field(default=_DEFAULT_TIMEOUT, ge=1, le=_MAX_TIMEOUT)


# 优先按 UTF-8 解码；cmd.exe 和子进程的输出可能是本机代码页（中文 Windows 上是 GBK），退回它
def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode(locale.getpreferredencoding(False), errors="replace")


# 进程已经退出时再 kill 会抛 ProcessLookupError
def _kill(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        proc.kill()


# 放弃等待时显式关掉子进程的传输层；否则孤儿进程还攥着管道，事件循环关闭时会报错
# asyncio 的 Process 没有公开的 close()，只能直接关它内部的传输层
def _release(proc: asyncio.subprocess.Process) -> None:
    cast("Any", proc)._transport.close()


class BashTool(BaseTool):
    params_model = BashParams
    name = "bash"
    description = (
        "Execute a shell command in the workspace directory and return its output "
        f"(stdout and stderr combined). The shell is {_SHELL}, so use {_SHELL} syntax. "
        "Non-interactive only — commands that wait for user input will hang until the timeout. "
        "Prefer short, focused commands. "
        f"Output is truncated at {_MAX_OUTPUT_BYTES // 1024} KB. "
        f"Default timeout is {_DEFAULT_TIMEOUT}s, maximum {_MAX_TIMEOUT}s."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": f"Shell command to execute ({_SHELL} syntax).",
            },
            "timeout": {
                "type": "integer",
                "description": (
                    f"Maximum seconds to wait (default {_DEFAULT_TIMEOUT}, max {_MAX_TIMEOUT})."
                ),
            },
        },
        "required": ["command"],
    }
    # 外层兜底：比工具自己的上限多留 5 秒，超时时由工具自己处理（返回 timeout 结果并杀掉进程）
    timeout: float = _MAX_TIMEOUT + 5.0

    # 命令在 workspace_root 下执行，默认当前工作目录
    def __init__(self, workspace_root: Path | None = None) -> None:
        self._root = (workspace_root or Path.cwd()).resolve()

    # 在子进程里执行 shell 命令，合并 stdout/stderr；超时或非零退出码时返回错误结果
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        p = BashParams.model_validate(params)
        command = p.command
        timeout = p.timeout

        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=self._root,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            _kill(proc)
            # kill 只杀 shell，子进程可能还攥着管道（Windows 上常见）；
            # 等一小会儿就放弃，不让工具卡死
            try:
                await asyncio.wait_for(proc.communicate(), timeout=_KILL_GRACE)
            except TimeoutError:
                _release(proc)
            return ToolResult(
                content=f"[timeout after {timeout}s]",
                is_error=True,
                error_type="timeout",
            )
        except BaseException:  # 取消（停机 / 外层兜底超时）或别的异常：别把子进程丢下
            _kill(proc)
            raise

        output = _decode(stdout_bytes)
        if len(stdout_bytes) > _MAX_OUTPUT_BYTES:
            output = output[:_MAX_OUTPUT_BYTES] + "\n[truncated]"

        returncode = proc.returncode or 0
        if returncode != 0:
            return ToolResult(
                content=f"[exit {returncode}]\n{output}",
                is_error=True,
                error_type="runtime_error",
            )
        return ToolResult(content=output or "[no output]")

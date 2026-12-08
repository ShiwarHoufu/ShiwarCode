import locale
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from shiwarcode.core.tools.base import ToolResult
from shiwarcode.core.tools.builtin.bash import (
    _DEFAULT_TIMEOUT,
    _MAX_OUTPUT_BYTES,
    _MAX_TIMEOUT,
    BashTool,
    _parse_timeout,
)


# 拼一条"用当前解释器跑 Python"的 shell 命令：Windows 走 cmd 的引号规则，POSIX 走 sh 的
def _python(*args: str) -> str:
    parts = [sys.executable, *args]
    if sys.platform == "win32":
        return subprocess.list2cmdline(parts)
    return " ".join(shlex.quote(p) for p in parts)


# 往 workspace 里写一个脚本并返回跑它的命令；脚本里的中文、换行不受命令行长度和引号限制
def _script(workspace: Path, body: str) -> str:
    (workspace / "script.py").write_text(body, encoding="utf-8")
    return _python("script.py")


# 子进程输出的换行在 Windows 上是 \r\n，统一成 \n 再比较
def _norm(text: str) -> str:
    return text.replace("\r\n", "\n")


# stdout 原样返回
async def test_captures_stdout(tmp_path: Path) -> None:
    result = await BashTool(tmp_path).invoke({"command": _python("-c", "print('hi')")})
    assert _norm(result.content) == "hi\n"
    assert not result.is_error


# stderr 合并进 stdout（stderr 不缓冲，先出现）
async def test_merges_stderr_into_stdout(tmp_path: Path) -> None:
    command = _script(
        tmp_path,
        "import sys\nsys.stderr.write('err\\n')\nprint('out')\n",
    )
    result = await BashTool(tmp_path).invoke({"command": command})
    assert _norm(result.content) == "err\nout\n"


# 非零退出码：结果标错，输出前面带上退出码
async def test_non_zero_exit_code_is_an_error(tmp_path: Path) -> None:
    command = _script(tmp_path, "import sys\nprint('before')\nsys.exit(3)\n")
    result = await BashTool(tmp_path).invoke({"command": command})
    assert result.is_error
    assert result.error_type == "runtime_error"
    assert _norm(result.content) == "[exit 3]\nbefore\n"


# 成功但没有任何输出
async def test_no_output(tmp_path: Path) -> None:
    result = await BashTool(tmp_path).invoke({"command": _python("-c", "pass")})
    assert result == ToolResult(content="[no output]")


# 超时：杀掉进程并返回 timeout 结果，不等子进程自己跑完
async def test_timeout_kills_the_command(tmp_path: Path) -> None:
    t0 = time.monotonic()
    command = _python("-c", "import time; time.sleep(30)")
    result = await BashTool(tmp_path).invoke({"command": command, "timeout": 1})
    elapsed = time.monotonic() - t0
    assert result == ToolResult(content="[timeout after 1s]", is_error=True, error_type="timeout")
    assert elapsed < 10


# 超长输出截断到 64 KB 并带提示
async def test_output_is_truncated(tmp_path: Path) -> None:
    command = _script(tmp_path, f"print('a' * {_MAX_OUTPUT_BYTES + 1000})\n")
    result = await BashTool(tmp_path).invoke({"command": command})
    assert len(result.content) == _MAX_OUTPUT_BYTES + len("\n[truncated]")
    assert result.content.startswith("a")
    assert result.content.endswith("\n[truncated]")


# 刚好 64 KB 的输出不截断
async def test_output_at_the_limit_is_not_truncated(tmp_path: Path) -> None:
    command = _script(tmp_path, f"import sys\nsys.stdout.write('a' * {_MAX_OUTPUT_BYTES})\n")
    result = await BashTool(tmp_path).invoke({"command": command})
    assert result.content == "a" * _MAX_OUTPUT_BYTES


# 命令在 workspace 目录下执行
async def test_runs_in_the_workspace_directory(tmp_path: Path) -> None:
    command = _script(tmp_path, "open('marker.txt', 'w').close()\n")
    await BashTool(tmp_path).invoke({"command": command})
    assert (tmp_path / "marker.txt").exists()


# 不传 workspace_root 时以当前工作目录为根
async def test_defaults_to_the_current_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "a.txt").write_text("from cwd", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    command = _python("-c", "print(open('a.txt', encoding='utf-8').read())")
    result = await BashTool().invoke({"command": command})
    assert _norm(result.content) == "from cwd\n"


# 输出不是合法 UTF-8 时退回本机代码页解码，坏字节换成替换字符而不是抛异常
async def test_non_utf8_output_is_decoded_with_replacement(tmp_path: Path) -> None:
    command = _script(tmp_path, "import sys\nsys.stdout.buffer.write(b'ok\\xff\\xfe')\n")
    result = await BashTool(tmp_path).invoke({"command": command})
    assert result.content.startswith("ok")
    assert "�" in result.content


# 中文输出：子进程显式用 UTF-8 写 stdout（Windows 上管道默认是本机代码页，emoji 编不过去）
async def test_utf8_output(tmp_path: Path) -> None:
    body = "import sys\nsys.stdout.reconfigure(encoding='utf-8')\nprint('中文 😀')\n"
    result = await BashTool(tmp_path).invoke({"command": _script(tmp_path, body)})
    assert _norm(result.content) == "中文 😀\n"


# 子进程按本机代码页输出（中文 Windows 上 Python 默认就是 cp936）：UTF-8 解不了，退回本机编码
async def test_output_in_the_locale_encoding(tmp_path: Path) -> None:
    encoding = locale.getpreferredencoding(False)
    try:
        encoded = "中文".encode(encoding)
    except UnicodeEncodeError:
        pytest.skip(f"{encoding} cannot encode Chinese")
    body = f"import sys\nsys.stdout.buffer.write({encoded!r})\n"
    result = await BashTool(tmp_path).invoke({"command": _script(tmp_path, body)})
    assert result.content == "中文"


# 工具描述里写明用的是哪个 shell，模型才不会拿错语法
def test_description_names_the_platform_shell() -> None:
    shell = "cmd.exe" if sys.platform == "win32" else "sh"
    assert shell in BashTool.description
    assert shell in str(BashTool.input_schema["properties"]["command"]["description"])


# 外层兜底超时比工具自己的上限长，否则两者同时到点，超时处理会落在外层
def test_outer_timeout_is_longer_than_the_tool_limit() -> None:
    assert BashTool.timeout > _MAX_TIMEOUT


# timeout 参数：缺省 60，夹到 [1, 120]
@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, _DEFAULT_TIMEOUT),
        ("", _DEFAULT_TIMEOUT),
        (5, 5),
        ("5", 5),
        (999, _MAX_TIMEOUT),
        (0, 1),
        (-3, 1),
    ],
)
def test_parse_timeout(raw: object, expected: int) -> None:
    assert _parse_timeout(raw) == expected


# timeout 不是整数：ValueError，由 invoke_tool 转成错误结果
def test_parse_timeout_rejects_non_integers() -> None:
    with pytest.raises(ValueError):
        _parse_timeout("soon")


# 超过上限的 timeout 被夹到 120：命令正常结束时不会等 999 秒
async def test_timeout_above_the_limit_does_not_break_a_fast_command(tmp_path: Path) -> None:
    command = _python("-c", "print('ok')")
    result = await BashTool(tmp_path).invoke({"command": command, "timeout": 999})
    assert _norm(result.content) == "ok\n"

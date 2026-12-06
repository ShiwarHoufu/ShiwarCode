import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest


# 隔离真实环境：清掉 SHIWAR_* 变量、TOML 路径指向不存在的文件、切到临时目录（避开仓库里的 .env）
@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in list(os.environ):
        if name.startswith("SHIWAR_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("SHIWAR_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


# 找一个空闲端口并释放，daemon 随后绑定它
@pytest.fixture
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# daemon 子进程的环境：固定 host/port、不写日志文件、不读用户自己的 TOML
def daemon_env(port: int, tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SHIWAR_")}
    env.update(
        SHIWAR_HOST="127.0.0.1",
        SHIWAR_PORT=str(port),
        SHIWAR_LOG_FILE="",
        SHIWAR_LOG_LEVEL="WARNING",
        SHIWAR_CONFIG=str(tmp_path / "nope.toml"),
    )
    return env


# 起一个 daemon 子进程；Windows 上放进独立进程组，之后才能单独给它发 Ctrl+Break
def spawn_daemon(port: int, tmp_path: Path) -> subprocess.Popen[bytes]:
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    return subprocess.Popen(
        [sys.executable, "-m", "shiwarcode.core"],
        env=daemon_env(port, tmp_path),
        creationflags=flags,
    )


# 轮询直到 daemon 接受连接；单次尝试限时 0.5s，否则 Windows 上被拒绝的连接要等 ~2s
async def wait_until_listening(host: str, port: int, proc: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 15.0
    while True:
        try:
            _reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=0.5
            )
        except OSError:  # 连不上，或 0.5s 内没连上（TimeoutError 也是 OSError）
            if proc.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"daemon did not start (exit code {proc.poll()})")
            await asyncio.sleep(0.05)
        else:
            writer.close()
            await writer.wait_closed()
            return


# 优雅停止 daemon 并确认它干净退出：Windows 发 Ctrl+Break，POSIX 发 SIGTERM
def stop_daemon(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        if sys.platform == "win32":
            os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
        else:
            proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0, f"daemon did not exit cleanly (exit code {proc.returncode})"


# 起一个真实的 core 守护进程，yield (host, port)，用完优雅停止
@pytest.fixture
async def daemon(free_port: int, tmp_path: Path) -> AsyncIterator[tuple[str, int]]:
    proc = spawn_daemon(free_port, tmp_path)
    try:
        await wait_until_listening("127.0.0.1", free_port, proc)
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    try:
        yield "127.0.0.1", free_port
    finally:
        stop_daemon(proc)

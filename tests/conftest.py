import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, SecretStr

from shiwarcode.core.app import CoreApp
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import PermissionRequestedEvent
from shiwarcode.core.config import Settings
from shiwarcode.core.llm.base import LLMProvider
from shiwarcode.core.llm.types import LlmResponse


# 隔离真实环境：清掉 SHIWAR_* 变量、TOML 路径指向不存在的文件、切到临时目录（避开仓库里的 .env）
@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in list(os.environ):
        if name.startswith("SHIWAR_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("SHIWAR_CONFIG", str(tmp_path / "missing.toml"))
    # 持久化审批策略绝不能写到开发者真实 home
    monkeypatch.setenv("SHIWAR_PERMISSION_POLICY_FILE", str(tmp_path / "policy.toml"))
    # 分层记忆也不能读开发者真实 home；project 默认相对 cwd（已切到 tmp）
    monkeypatch.setenv("SHIWAR_GLOBAL_CONTEXT_FILE", str(tmp_path / "global_context.md"))
    # run / session 产物同样不能落到真实 ~/.shiwar
    monkeypatch.setenv("SHIWAR_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SHIWAR_SESSIONS_DIR", str(tmp_path / "sessions"))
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
        SHIWAR_TRACE_ENABLED="false",  # 跑测试不要往 ~/.shiwar/traces 里堆记录
        SHIWAR_PERMISSION_POLICY_FILE=str(tmp_path / "policy.toml"),
        SHIWAR_GLOBAL_CONTEXT_FILE=str(tmp_path / "global_context.md"),
        SHIWAR_RUNS_DIR=str(tmp_path / "runs"),
        SHIWAR_SESSIONS_DIR=str(tmp_path / "sessions"),
        SHIWAR_MCP_SERVERS="[]",  # 不读开发者真实配置里的 MCP server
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
# proc 只在子进程 daemon 的场景传入：它提前退出时立刻失败，而不是干等到超时
async def wait_until_listening(
    host: str, port: int, proc: subprocess.Popen[bytes] | None = None
) -> None:
    deadline = time.monotonic() + 15.0
    while True:
        try:
            _reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=0.5
            )
        except OSError:  # 连不上，或 0.5s 内没连上（TimeoutError 也是 OSError）
            if proc is not None and proc.poll() is not None:
                pytest.fail(f"daemon did not start (exit code {proc.poll()})")
            if time.monotonic() > deadline:
                pytest.fail(f"nothing is listening on {host}:{port}")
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


# ---- 进程内 CoreApp 与假 provider（都不联网、不需要 API key） ----


# 轮询直到条件成立，最多等 5 秒
async def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5.0
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail("condition was not met within 5s")
        await asyncio.sleep(0.01)


# 按顺序返回预设响应；exc 不为 None 时每次调用都抛它
class MockProvider:
    def __init__(self, responses: list[LlmResponse], exc: BaseException | None = None) -> None:
        self._responses = iter(responses)
        self._exc = exc
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        self.calls.append([dict(m) for m in messages])
        if self._exc is not None:
            raise self._exc
        return next(self._responses)


# 一直阻塞到被取消为止
class BlockingProvider:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        self.started.set()
        await asyncio.sleep(10)
        return LlmResponse(stop_reason="end_turn")


# 一条"直接回答、不调工具"的响应
def end_turn(text: str = "done") -> LlmResponse:
    return LlmResponse(stop_reason="end_turn", text=text, content=[{"type": "text", "text": text}])


# 进程内 CoreApp 的配置：固定 host/port、不写日志文件、关掉 trace、带一个假的 API key（过前置校验）
# overrides 用于按用例覆盖 permission_timeout_s / permission_policy_file 等字段
def core_app_config(port: int, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": port,
        "log_file": "",
        "trace_enabled": False,
        "deepseek_api_key": SecretStr("test-key"),
    }
    values.update(overrides)
    return Settings(**values)


# 在进程内 CoreApp 的 bus 上自动回答审批请求（测试里没有 UI）
def auto_approve(app: CoreApp, decision: str = "allow_once") -> None:
    async def handle(event: BaseModel) -> None:
        if isinstance(event, PermissionRequestedEvent):
            assert app._permissions is not None
            app._permissions.respond(event.tool_use_id, decision)

    app._bus.subscribe(handle)


# 在当前事件循环里起一个真实的 CoreApp，就绪后 yield (app, host, port)，离开时 cancel 掉
@asynccontextmanager
async def running_core_app(
    provider: LLMProvider | None,
    *,
    port: int,
    config: Settings | None = None,
) -> AsyncIterator[tuple[CoreApp, str, int]]:
    app = CoreApp(config or core_app_config(port), provider)
    task = asyncio.create_task(app.run())
    try:
        listening = asyncio.create_task(wait_until_listening("127.0.0.1", port))
        done, _pending = await asyncio.wait({listening, task}, return_when=asyncio.FIRST_COMPLETED)
        if task in done:  # app.run() 自己崩了（或提前退出）：把原因带出来，别干等到超时
            await asyncio.gather(listening, return_exceptions=True)
            exc = task.exception()
            raise exc or RuntimeError("core app exited before it started listening")
        await listening  # 正常是 None；一直连不上时在这里抛出 pytest.fail
        yield app, "127.0.0.1", port
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

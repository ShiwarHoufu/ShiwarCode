import sys
from pathlib import Path

import pytest

from shiwarcode.core.config import McpServerConfig
from shiwarcode.core.mcp.server import McpServerManager

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "fake_mcp_server.py"
_FAKE_TOOLS = {"fake__echo", "fake__fail", "fake__hang", "fake__junk"}


def _stdio_config(name: str = "fake") -> McpServerConfig:
    return McpServerConfig(
        name=name,
        transport="stdio",
        command=sys.executable,
        args=[str(_FIXTURE)],
    )


async def test_start_discovers_tools_and_stop_closes() -> None:
    manager = McpServerManager()
    await manager.start_all([_stdio_config()])
    try:
        assert {tool.name for tool in manager.get_tools()} == _FAKE_TOOLS
    finally:
        await manager.stop_all()

    assert manager.get_tools() == []


# 一个 server 启动失败不影响其它 server
async def test_bad_server_is_skipped() -> None:
    bad = McpServerConfig(
        name="bad",
        transport="stdio",
        command="definitely-not-a-real-command-xyz",
    )
    manager = McpServerManager()
    await manager.start_all([bad, _stdio_config()])
    try:
        assert {tool.name for tool in manager.get_tools()} == _FAKE_TOOLS
    finally:
        await manager.stop_all()


def test_stdio_requires_command() -> None:
    with pytest.raises(ValueError):
        McpServerConfig(name="empty", transport="stdio")

import logging

from shiwarcode.core.config import McpServerConfig
from shiwarcode.core.mcp.client import McpClient
from shiwarcode.core.mcp.tool import McpTool

logger = logging.getLogger(__name__)


# 管理所有 MCP server 连接的生命周期：启动、工具发现、关闭
class McpServerManager:
    def __init__(self) -> None:
        self._clients: dict[str, McpClient] = {}
        self._tools: list[McpTool] = []

    # 依次连接每个 server 并缓存发现的工具；单个失败记日志后跳过
    async def start_all(self, servers: list[McpServerConfig]) -> None:
        for cfg in servers:
            client: McpClient | None = None
            try:
                client = await self._connect(cfg)
                tool_defs = await client.list_tools()
                for tool_def in tool_defs:
                    self._tools.append(McpTool(client, cfg.name, tool_def))
                self._clients[cfg.name] = client
                logger.info(
                    "mcp: server '%s' connected, %d tool(s) discovered",
                    cfg.name,
                    len(tool_defs),
                )
            except Exception:
                if client is not None:
                    await client.close()
                logger.exception("mcp: server '%s' failed to start; skipping", cfg.name)

    # 返回已发现的工具，供 runner 每次 run 注入新的 registry
    def get_tools(self) -> list[McpTool]:
        return list(self._tools)

    # 关闭所有连接并终止 stdio 子进程
    async def stop_all(self) -> None:
        for name, client in list(self._clients.items()):
            try:
                await client.close()
                logger.info("mcp: server '%s' closed", name)
            except Exception:
                logger.warning("mcp: error closing server '%s'", name, exc_info=True)
        self._clients.clear()
        self._tools.clear()

    # 根据 transport 建立连接
    async def _connect(self, cfg: McpServerConfig) -> McpClient:
        client = McpClient()
        if cfg.transport == "stdio":
            if not cfg.command:
                raise ValueError(f"mcp server '{cfg.name}': stdio requires 'command'")
            await client.connect_stdio(cfg.command, cfg.args, cfg.env or None)
        else:
            await client.connect_tcp(cfg.host, cfg.port)
        return client

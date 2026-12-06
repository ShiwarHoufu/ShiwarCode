import asyncio
import json
import sys
import time

import shiwarcode
from shiwarcode.core.bus.commands import PingCommand, PongResult
from shiwarcode.core.bus.envelope import JsonRpcError, JsonRpcRequest, JsonRpcSuccess
from shiwarcode.core.config import Settings

_TIMEOUT = 10.0  # 等待 core 响应的超时（秒）


# 同步入口：运行 ping 协程，core 没启动或没响应时打印错误并退出
def cmd_ping(config: Settings) -> None:
    try:
        asyncio.run(_ping(config))
    except TimeoutError:  # 必须写在 OSError 前面：TimeoutError 是 OSError 的子类
        print(f"error: core did not respond within {_TIMEOUT:.0f}s", file=sys.stderr)
        sys.exit(1)
    except OSError:
        print(f"error: core not running ({config.host}:{config.port})", file=sys.stderr)
        sys.exit(1)


# 向 core 守护进程发送 ping 请求，打印 pong 响应及延迟
async def _ping(config: Settings) -> None:
    t0 = time.monotonic()
    reader, writer = await asyncio.open_connection(config.host, config.port)
    try:
        req = JsonRpcRequest(
            id="cli-1",
            method="core.ping",
            params=PingCommand(client=f"cli/{shiwarcode.__version__}").model_dump(),
        )
        writer.write(req.model_dump_json().encode() + b"\n")
        await writer.drain()

        line = await asyncio.wait_for(reader.readline(), timeout=_TIMEOUT)
        latency_ms = int((time.monotonic() - t0) * 1000)
    finally:
        writer.close()
        await writer.wait_closed()

    if not line:
        print("error: core closed the connection without responding", file=sys.stderr)
        sys.exit(1)

    raw = json.loads(line)
    if "error" in raw:
        err = JsonRpcError.model_validate(raw)
        print(f"error: {err.error.code} {err.error.message}", file=sys.stderr)
        sys.exit(1)

    resp = JsonRpcSuccess.model_validate(raw)
    result = PongResult.model_validate(resp.result)
    print(f"pong server={result.server_version} uptime={result.uptime_ms}ms latency={latency_ms}ms")

"""测试用的最小 MCP stdio server：NDJSON JSON-RPC，无第三方依赖。"""

import json
import sys
import time

_TOOLS = [
    {
        "name": "echo",
        "description": "Echo the arguments as JSON",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
    },
    {
        "name": "fail",
        "description": "Always returns a JSON-RPC error",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "hang",
        "description": "Never responds (for timeout tests)",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "junk",
        "description": "Emits a non-JSON line before the response",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _write(message: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _result(request_id: object, result: dict[str, object]) -> None:
    _write({"jsonrpc": "2.0", "id": request_id, "result": result})


def _error(request_id: object, code: int, message: str) -> None:
    _write(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }
    )


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = request.get("method")
        request_id = request.get("id")

        if method == "initialize":
            _result(
                request_id,
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "serverInfo": {"name": "fake-mcp", "version": "0.1"},
                },
            )
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _result(request_id, {"tools": _TOOLS})
        elif method == "tools/call":
            params = request.get("params") or {}
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if name == "echo":
                _result(
                    request_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(arguments, ensure_ascii=False),
                            }
                        ]
                    },
                )
            elif name == "fail":
                _error(request_id, -32001, "boom")
            elif name == "hang":
                time.sleep(1.0)
            elif name == "junk":
                sys.stdout.write("this is not json\n")
                sys.stdout.flush()
                _result(
                    request_id,
                    {"content": [{"type": "text", "text": "after junk"}]},
                )
            else:
                _error(request_id, -32601, f"unknown tool: {name}")
        else:
            _error(request_id, -32601, f"unknown method: {method}")


if __name__ == "__main__":
    main()

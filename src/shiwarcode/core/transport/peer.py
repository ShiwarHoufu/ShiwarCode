from typing import Any


# 把 StreamWriter.get_extra_info("peername") 的结果格式化成 trace 里的 client_id
# 正常是 ("127.0.0.1", 51234) 这样的元组；连接已断开或测试里拿不到时退回原样 / 占位
def format_peer(peer: Any) -> str:
    if peer is None:
        return "<unknown>"
    if isinstance(peer, tuple) and len(peer) >= 2:
        return f"{peer[0]}:{peer[1]}"
    return str(peer)

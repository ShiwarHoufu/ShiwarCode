import ipaddress
from pathlib import Path

from shiwarcode.core.bus.envelope import INVALID_PARAMS, RpcError


# 校验并规范化客户端传来的 workspace_root；不传时回退到 daemon 的 cwd
# 只接受绝对路径，且目录必须已经存在——打错盘符时不凭空创建
def resolve_workspace_root(
    value: str | None,
    *,
    default: Path,
    peer_ip: str | None = None,
    allow_remote: bool = False,
) -> Path:
    if not value:
        return default.resolve()

    # 非 loopback 客户端传 root 等于让 daemon 读写本机任意路径，默认拒绝
    if not allow_remote and not _is_loopback(peer_ip):
        raise RpcError(
            INVALID_PARAMS, "workspace_root is only accepted from loopback clients"
        )

    p = Path(value).expanduser()
    # expanduser 必须在 is_absolute 之前：~/x 展开后才是绝对路径
    if not p.is_absolute():
        raise RpcError(INVALID_PARAMS, "workspace_root must be an absolute path")

    # resolve 处理 ..、符号链接和 Windows junction，避免“看似在 A、实际指向 B”
    p = p.resolve()
    if not p.is_dir():
        raise RpcError(INVALID_PARAMS, f"workspace_root is not a directory: {value}")
    return p


# 判断连接来源是否本机；拿不到 peername 时视为本机（真实 TCP 连接一定有 peername）
def _is_loopback(peer_ip: str | None) -> bool:
    if peer_ip is None:
        return True
    try:
        addr = ipaddress.ip_address(peer_ip)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    # ::ffff:127.0.0.1 这类 IPv4-mapped 地址也要认成 loopback
    mapped = getattr(addr, "ipv4_mapped", None)
    return bool(mapped is not None and mapped.is_loopback)

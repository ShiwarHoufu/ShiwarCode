from pathlib import Path

import pytest

from shiwarcode.core.bus.envelope import INVALID_PARAMS, RpcError
from shiwarcode.core.workspace import resolve_workspace_root


def _code(exc_info: pytest.ExceptionInfo[RpcError]) -> int:
    return exc_info.value.code


# 不传 workspace_root 时回退到 default（daemon cwd），且不看 peer
def test_empty_value_falls_back_to_default(tmp_path: Path) -> None:
    assert resolve_workspace_root(
        None, default=tmp_path, peer_ip="192.168.1.5"
    ) == tmp_path.resolve()
    assert resolve_workspace_root(
        "", default=tmp_path, peer_ip="192.168.1.5"
    ) == tmp_path.resolve()


# 绝对目录通过，并被 resolve 规范化
def test_absolute_directory_is_accepted(tmp_path: Path) -> None:
    root = tmp_path / "projA"
    root.mkdir()
    assert resolve_workspace_root(
        str(root), default=tmp_path, peer_ip="127.0.0.1"
    ) == root.resolve()


# ~ 在 is_absolute 之前展开
def test_expanduser_is_applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "projA"
    root.mkdir()
    assert resolve_workspace_root(
        "~/projA", default=tmp_path, peer_ip="::1"
    ) == root.resolve()


# 相对路径拒绝：客户端和 daemon 的“相对”含义不同，协议层要求绝对路径
def test_relative_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(RpcError) as exc_info:
        resolve_workspace_root("projA", default=tmp_path, peer_ip="127.0.0.1")
    assert _code(exc_info) == INVALID_PARAMS
    assert "absolute" in exc_info.value.message


# 文件不是合法 workspace
def test_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(RpcError) as exc_info:
        resolve_workspace_root(str(path), default=tmp_path, peer_ip="127.0.0.1")
    assert _code(exc_info) == INVALID_PARAMS
    assert "not a directory" in exc_info.value.message


# 不存在的路径拒绝，而不是凭空创建（打错盘符时能立刻发现）
def test_missing_directory_is_rejected(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    with pytest.raises(RpcError) as exc_info:
        resolve_workspace_root(str(missing), default=tmp_path, peer_ip="127.0.0.1")
    assert _code(exc_info) == INVALID_PARAMS
    assert not missing.exists()


# 非 loopback 客户端传 root：默认拒绝
def test_remote_peer_is_rejected_without_opt_in(tmp_path: Path) -> None:
    root = tmp_path / "projA"
    root.mkdir()
    with pytest.raises(RpcError) as exc_info:
        resolve_workspace_root(
            str(root), default=tmp_path, peer_ip="192.168.1.5", allow_remote=False
        )
    assert _code(exc_info) == INVALID_PARAMS
    assert "loopback" in exc_info.value.message


# 显式开启 allow_remote 后，远程客户端可以传 root
def test_remote_peer_is_accepted_with_opt_in(tmp_path: Path) -> None:
    root = tmp_path / "projA"
    root.mkdir()
    assert resolve_workspace_root(
        str(root), default=tmp_path, peer_ip="192.168.1.5", allow_remote=True
    ) == root.resolve()


# IPv4 / IPv6 / IPv4-mapped 都算 loopback；拿不到 peer 也视为本机
@pytest.mark.parametrize("peer", ["127.0.0.1", "127.0.0.5", "::1", "::ffff:127.0.0.1", None])
def test_loopback_peers_are_accepted(peer: str | None, tmp_path: Path) -> None:
    root = tmp_path / "projA"
    root.mkdir()
    assert resolve_workspace_root(
        str(root), default=tmp_path, peer_ip=peer
    ) == root.resolve()


# peername 不是合法 IP（真实 TCP 不会出现）时按不可信处理
def test_unparseable_peer_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "projA"
    root.mkdir()
    with pytest.raises(RpcError):
        resolve_workspace_root(str(root), default=tmp_path, peer_ip="localhost")


# 解析后的 root 是真实路径：符号链接 / .. 都被消除
def test_resolved_root_has_no_dotdot(tmp_path: Path) -> None:
    root = tmp_path / "projA"
    root.mkdir()
    assert resolve_workspace_root(
        str(root / "sub" / ".."), default=tmp_path, peer_ip="127.0.0.1"
    ) == root.resolve()

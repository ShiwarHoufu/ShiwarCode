from dataclasses import dataclass, field
from typing import Any, Literal, Self

from shiwarcode.core.runs import new_run_id

SessionMode = Literal["one_shot", "chat"]
SessionStatus = Literal["active", "waiting_for_input", "closed"]
MODES: tuple[SessionMode, ...] = ("one_shot", "chat")
STATUSES: tuple[SessionStatus, ...] = ("active", "waiting_for_input", "closed")


# 生成格式为 sess-<run_id> 的会话 ID，和 run ID 共用时间戳 + 随机后缀
def new_session_id() -> str:
    return f"sess-{new_run_id()}"


@dataclass
class Session:
    id: str
    mode: SessionMode
    status: SessionStatus
    title: str
    created_at: str
    updated_at: str
    run_ids: list[str] = field(default_factory=list)
    # 会话绑定的工作区根目录；None 表示旧会话 / 旧客户端，回退到 daemon 的 cwd
    workspace_root: str | None = None

    # 序列化为 dict，字段名就是 meta.json 里的键
    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "mode": self.mode,
            "status": self.status,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "run_ids": list(self.run_ids),
            "workspace_root": self.workspace_root,
        }

    # 从 meta.json 的 dict 构造 Session；id 缺失抛 KeyError，mode/status 非法抛 ValueError
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        mode = data.get("mode", "chat")
        if mode not in MODES:
            raise ValueError(f"invalid mode: {mode!r}")
        status = data.get("status", "active")
        if status not in STATUSES:
            raise ValueError(f"invalid status: {status!r}")
        return cls(
            id=str(data["id"]),
            mode=mode,
            status=status,
            title=str(data.get("title", "")),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            run_ids=[str(x) for x in data.get("run_ids", [])],
            # 旧 meta.json 没有该键：得到 None，按 daemon cwd 处理
            workspace_root=str(root) if (root := data.get("workspace_root")) else None,
        )

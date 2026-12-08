from dataclasses import dataclass
from typing import Any, Literal, Self

TaskStatus = Literal["pending", "in_progress", "completed"]
STATUSES: tuple[TaskStatus, ...] = ("pending", "in_progress", "completed")


@dataclass
class Task:
    id: int
    subject: str
    description: str
    status: TaskStatus
    blocked_by: list[int]
    created_at: str
    updated_at: str

    # 序列化为 dict，字段名就是 tasks.json 里的键
    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "subject": self.subject,
            "description": self.description,
            "status": self.status,
            "blocked_by": list(self.blocked_by),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    # 从 dict 构造 Task；id / subject 缺失抛 KeyError，status 非法抛 ValueError
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        status = data.get("status", "pending")
        if status not in STATUSES:
            raise ValueError(f"invalid status: {status!r}")
        return cls(
            id=int(data["id"]),
            subject=str(data["subject"]),
            description=str(data.get("description", "")),
            status=status,
            blocked_by=[int(x) for x in data.get("blocked_by", [])],
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
        )

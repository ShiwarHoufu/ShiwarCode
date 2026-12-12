import json
import logging
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shiwarcode.core.compact.budget import (
    TOOL_RESULT_KEEP,
    TOOL_RESULT_LIMIT,
    truncate_tool_results,
)
from shiwarcode.core.session.model import Session

logger = logging.getLogger(__name__)

SESSIONS_DIR = Path("sessions")  # 模块级默认值；CoreApp 启动时注入 config.sessions_dir
MessageContent = str | list[dict[str, Any]]


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


# 返回适合放进文件名的 UTC 时间戳（含微秒，避免同一秒内重名）
def _file_ts() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")


class SessionStore:
    # 初始化会话存储根目录；目录不存在时自动创建
    # 超过 tool_result_limit 的工具结果在读回时只保留前 tool_result_keep 个字符
    def __init__(
        self,
        root: Path = SESSIONS_DIR,
        *,
        tool_result_limit: int = TOOL_RESULT_LIMIT,
        tool_result_keep: int = TOOL_RESULT_KEEP,
    ) -> None:
        self._root = root.expanduser()
        self._root.mkdir(parents=True, exist_ok=True)
        self._tool_result_limit = tool_result_limit
        self._tool_result_keep = tool_result_keep

    # 返回指定 session 的目录路径
    def session_dir(self, sid: str) -> Path:
        return self._root / sid

    # 将 session 元数据写入 meta.json
    def write_meta(self, session: Session) -> None:
        path = self.session_dir(session.id)
        path.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(session.to_dict(), ensure_ascii=False, indent=2)
        (path / "meta.json").write_text(payload + "\n", encoding="utf-8")

    # 从 meta.json 读回 session 元数据
    def read_meta(self, sid: str) -> Session:
        text = (self.session_dir(sid) / "meta.json").read_text(encoding="utf-8")
        return Session.from_dict(json.loads(text))

    # 追加一条消息到 thread.jsonl；ts / run_id 只用于排查，不回放给模型
    def append_message(
        self,
        sid: str,
        role: str,
        content: MessageContent,
        run_id: str | None = None,
    ) -> None:
        row: dict[str, Any] = {"ts": _now(), "role": role, "content": content}
        if run_id is not None:
            row["run_id"] = run_id
        path = self.session_dir(sid)
        path.mkdir(parents=True, exist_ok=True)
        with (path / "thread.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 批量追加一次 run 新产生的消息；整轮结束后只写增量
    def append_messages(
        self,
        sid: str,
        messages: list[dict[str, Any]],
        run_id: str,
    ) -> None:
        for msg in messages:
            self.append_message(sid, str(msg["role"]), msg["content"], run_id)

    # 读取完整 thread，返回可直接传给 Anthropic 的 messages（已修复孤儿 tool block）
    def read_messages(self, sid: str) -> list[dict[str, Any]]:
        path = self.session_dir(sid) / "thread.jsonl"
        if not path.exists():
            return []

        messages: list[dict[str, Any]] = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line:
                continue
            try:
                row: Any = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("skip broken thread row sid=%s line=%s", sid, line_no)
                continue
            if not isinstance(row, dict):
                logger.warning("skip non-object thread row sid=%s line=%s", sid, line_no)
                continue
            role = row.get("role")
            if role not in ("user", "assistant"):
                logger.warning(
                    "skip unknown thread role sid=%s line=%s role=%s", sid, line_no, role
                )
                continue
            content = row.get("content", "")
            if not isinstance(content, (str, list)):
                logger.warning("skip malformed thread content sid=%s line=%s", sid, line_no)
                continue
            messages.append({"role": role, "content": content})

        messages = self._repair_tool_blocks(messages)
        # 先修孤儿块，再截断：被丢弃的 tool_result 不需要再处理
        return truncate_tool_results(
            messages,
            limit=self._tool_result_limit,
            keep=self._tool_result_keep,
        )

    # 清掉未配对的 tool_use 和指向未知 tool_use 的 tool_result；不截断后续消息
    def _repair_tool_blocks(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        use_ids: set[str] = set()
        result_ids: set[str] = set()
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    use_ids.add(str(block.get("id", "")))
                elif block.get("type") == "tool_result":
                    result_ids.add(str(block.get("tool_use_id", "")))

        orphan_use = use_ids - result_ids
        unknown_result = result_ids - use_ids
        if not orphan_use and not unknown_result:
            return messages

        repaired: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                repaired.append(msg)
                continue
            blocks: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    blocks.append(block)
                    continue
                if block.get("type") == "tool_use" and str(block.get("id", "")) in orphan_use:
                    continue
                if (
                    block.get("type") == "tool_result"
                    and str(block.get("tool_use_id", "")) in unknown_result
                ):
                    continue
                blocks.append(block)
            # 过滤后整条消息只剩空壳时丢弃（例如只有一次未执行的工具调用）
            if blocks:
                repaired.append({"role": msg["role"], "content": blocks})
        logger.warning("repaired orphan tool blocks in thread")
        return repaired

    # 用压缩后的消息对原子重写 thread.jsonl
    # 原文件复制为 thread_<ts>.jsonl.bak
    def write_compacted(
        self,
        sid: str,
        messages: list[dict[str, Any]],
        *,
        run_id: str | None = None,
    ) -> Path | None:
        path = self.session_dir(sid)
        path.mkdir(parents=True, exist_ok=True)
        target = path / "thread.jsonl"
        tmp = path / "thread.jsonl.tmp"

        try:
            with tmp.open("w", encoding="utf-8") as f:
                for msg in messages:
                    row: dict[str, Any] = {
                        "ts": _now(),
                        "role": msg["role"],
                        "content": msg["content"],
                        "compacted": True,
                    }
                    if run_id is not None:
                        row["run_id"] = run_id
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            backup: Path | None = None
            if target.exists():
                backup = path / f"thread_{_file_ts()}.jsonl.bak"
                shutil.copy2(target, backup)

            os.replace(tmp, target)
            return backup
        finally:
            tmp.unlink(missing_ok=True)

    # 读取 notes.md 全文；文件不存在时返回空字符串
    def read_notes(self, sid: str) -> str:
        path = self.session_dir(sid) / "notes.md"
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    # 将一条主动笔记追加到 notes.md
    def append_note(self, sid: str, content: str, run_id: str) -> None:
        path = self.session_dir(sid)
        path.mkdir(parents=True, exist_ok=True)
        with (path / "notes.md").open("a", encoding="utf-8") as f:
            f.write(f"## Note ({_now()}, {run_id})\n{content}\n\n")

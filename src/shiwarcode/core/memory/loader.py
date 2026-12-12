from __future__ import annotations

from pathlib import Path


# 读取分层记忆文件；路径为空、不是普通文件或内容为空白时返回空字符串
def load_context_file(path: str | Path) -> str:
    if not str(path).strip():
        return ""
    p = Path(path).expanduser()
    if not p.is_file():
        return ""
    return p.read_text(encoding="utf-8").strip()


# 读取项目记忆：相对路径按 workspace root 解析；绝对路径 / ~ 原样使用
def load_project_context(root: str | Path, path: str | Path) -> str:
    if not str(path).strip():
        return ""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path(root) / p
    return load_context_file(p)

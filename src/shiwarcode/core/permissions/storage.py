import logging
import tomllib
from pathlib import Path

logger = logging.getLogger(__name__)

_DECISIONS = ("allow", "deny")
_FILE_HEADER = [
    "# 由 shiwar-core 自动管理；手动编辑后重启 core 生效",
    "",
    "[always]",
]


# 读取 policy.toml 的 [always] 节；文件不存在、解析失败或结构不对时都返回空表
def load_policy_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        logger.warning("failed to load permission policy %s: %s", path, e)
        return {}

    always = data.get("always")
    if not isinstance(always, dict):
        return {}
    result: dict[str, str] = {}
    for tool, decision in always.items():
        if isinstance(decision, str) and decision in _DECISIONS:
            result[str(tool)] = decision
    return result


# 把 {tool_name: "allow"/"deny"} 写入 [always] 节；先写临时文件再原子替换，避免半截文件
def save_policy_file(always: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {path}", *_FILE_HEADER]
    for tool, decision in sorted(always.items()):
        lines.append(f'{tool} = "{decision}"')
    content = "\n".join(lines) + "\n"

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)

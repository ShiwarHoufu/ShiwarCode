import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

_BUILTIN_DIR = Path(__file__).parent / "builtin"
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
# 文件开头的 YAML frontmatter：--- ... ---
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)

SkillSource = Literal["builtin", "project", "global"]
_KNOWN_KEYS = {"name", "description", "allowed_tools"}


# Skill 文件不存在或格式非法；显式解析坏文件时抛出，list_all 会跳过
class SkillError(Exception):
    pass


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    system_prompt_template: str
    allowed_tools: tuple[str, ...] = ()
    source: SkillSource = "builtin"

    # 把 $ARGUMENTS 替换成用户传入的参数串
    def render(self, arguments: str) -> str:
        return self.system_prompt_template.replace("$ARGUMENTS", arguments)


# 按项目本地 > 用户全局 > 内建的优先级查找 Markdown skill
class SkillLoader:
    def __init__(
        self,
        *,
        project_dir: Path | None = None,
        global_dir: Path | None = None,
        builtin_dir: Path | None = None,
    ) -> None:
        # 测试注入临时目录；生产环境用 cwd 与 ~
        self._project_dir = project_dir if project_dir is not None else Path(".shiwar/skills")
        self._global_dir = (
            global_dir if global_dir is not None else Path("~/.shiwar/skills").expanduser()
        )
        self._builtin_dir = builtin_dir if builtin_dir is not None else _BUILTIN_DIR

    # 返回第一个存在的 skill；未知名称返回 None，坏文件抛 SkillError
    def resolve(self, name: str) -> Skill | None:
        if not _NAME_RE.match(name):
            raise SkillError(f"invalid skill name: {name!r}")

        for source, path in self._search_paths(name):
            if path.is_file():
                return self._parse(path, name, source)
        return None

    # 列出所有可解析的 skill；同名时项目本地覆盖用户/内建，坏文件跳过并记日志
    def list_all(self) -> list[Skill]:
        seen: dict[str, Skill] = {}
        # 从低优先级到高优先级遍历，后写入的覆盖先写入的
        for source, directory in reversed(self._source_dirs()):
            if not directory.is_dir():
                continue
            for path in self._iter_files(directory):
                try:
                    skill = self._parse(path, _default_name(path), source)
                except (OSError, SkillError) as exc:
                    logger.warning("skip invalid skill %s: %s", path, exc)
                    continue
                seen[skill.name] = skill
        return list(seen.values())

    # 每个目录同时支持 name.md 与 name/SKILL.md
    def _search_paths(self, name: str) -> list[tuple[SkillSource, Path]]:
        paths: list[tuple[SkillSource, Path]] = []
        for source, directory in self._source_dirs():
            paths.append((source, directory / f"{name}.md"))
            paths.append((source, directory / name / "SKILL.md"))
        return paths

    # 按优先级返回 (来源, 目录)：项目本地 > 用户全局 > 内建
    def _source_dirs(self) -> list[tuple[SkillSource, Path]]:
        return [
            ("project", self._project_dir),
            ("global", self._global_dir),
            ("builtin", self._builtin_dir),
        ]

    # 按稳定顺序列出目录下的两种文件格式
    @staticmethod
    def _iter_files(directory: Path) -> list[Path]:
        files = list(directory.glob("*.md"))
        files.extend(directory.glob("*/SKILL.md"))
        return sorted(files)

    # 读取并解析单个 skill 文件
    def _parse(self, path: Path, default_name: str, source: SkillSource) -> Skill:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SkillError(f"failed to read skill {path}: {exc}") from exc

        meta, allowed_tools, body = _parse_frontmatter(text)
        name = meta.get("name") or default_name
        if not _NAME_RE.match(name):
            raise SkillError(f"invalid skill name in {path}: {name!r}")

        template = body.strip()
        if not template:
            raise SkillError(f"skill {path} has an empty body")

        return Skill(
            name=name,
            description=meta.get("description", ""),
            system_prompt_template=template,
            allowed_tools=tuple(allowed_tools),
            source=source,
        )


# 目录式 skill 的默认名取父目录名；扁平文件取 stem
def _default_name(path: Path) -> str:
    if path.name == "SKILL.md":
        return path.parent.name
    return path.stem


# 解析 frontmatter，返回 (元数据, 工具列表, 正文)
# 只识别 name / description / allowed_tools；其余键忽略并记 debug 日志
def _parse_frontmatter(text: str) -> tuple[dict[str, str], list[str], str]:
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, [], text

    lines = match.group(1).splitlines()
    body = text[match.end():]
    meta: dict[str, str] = {}
    tools: list[str] = []

    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        i += 1
        if not line or line.startswith("#"):
            continue

        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()

        if key not in _KNOWN_KEYS:
            logger.debug("ignore unknown skill frontmatter key %r", key)
            continue

        if key == "allowed_tools":
            if value.startswith("[") and value.endswith("]"):
                tools.extend(_parse_inline_list(value))
                continue
            while i < len(lines):
                sub = lines[i]
                stripped = sub.strip()
                if not stripped:
                    i += 1
                    continue
                # 回到顶格说明列表结束
                if not (sub.startswith(" ") or sub.startswith("\t")):
                    break
                if stripped.startswith("- "):
                    item = _unquote(stripped[2:].strip())
                    if item:
                        tools.append(item)
                i += 1
            continue

        if value in (">", "|", ">-", "|-", ">+", "|+"):
            fold = value.startswith(">")
            parts: list[str] = []
            while i < len(lines):
                sub = lines[i]
                if sub.strip() and not (sub.startswith(" ") or sub.startswith("\t")):
                    break
                parts.append(sub.strip())
                i += 1
            if fold:
                meta[key] = " ".join(part for part in parts if part).strip()
            else:
                meta[key] = "\n".join(parts).strip()
            continue

        meta[key] = _unquote(value)

    return meta, tools, body


# 去掉值两侧成对的单/双引号
def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


# 解析 [a, b, "c"] 形式的行内列表
def _parse_inline_list(value: str) -> list[str]:
    inner = value[1:-1].strip()
    if not inner:
        return []
    return [item for raw in inner.split(",") if (item := _unquote(raw.strip()))]

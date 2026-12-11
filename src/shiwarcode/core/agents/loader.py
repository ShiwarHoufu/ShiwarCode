import logging
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

_BUILTIN_DIR = Path(__file__).parent / "builtin"
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


# 角色配置文件不存在或格式非法；显式请求坏配置时直接抛出，便于定位
class ProfileError(Exception):
    pass


@dataclass(frozen=True)
class AgentProfile:
    name: str
    description: str
    system_prompt: str
    allowed_tools: tuple[str, ...] = ()
    model: str = ""


# TOML 文件的结构：[agent] 表
class _AgentTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = ""
    system_prompt: str = Field(min_length=1)
    allowed_tools: list[str] = Field(default_factory=list)
    model: str = ""


class _AgentFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: _AgentTable


# 按项目本地 > 用户全局 > 内建的优先级查找角色配置
class AgentProfileLoader:
    def __init__(
        self,
        *,
        project_dir: Path | None = None,
        global_dir: Path | None = None,
        builtin_dir: Path | None = None,
    ) -> None:
        # 测试注入临时目录；生产环境用 cwd 与 ~
        self._project_dir = project_dir if project_dir is not None else Path(".shiwar/agents")
        self._global_dir = (
            global_dir if global_dir is not None else Path("~/.shiwar/agents").expanduser()
        )
        self._builtin_dir = builtin_dir if builtin_dir is not None else _BUILTIN_DIR

    # 返回第一个存在的角色配置；未知角色返回 None，坏配置抛 ProfileError
    def load(self, name: str) -> AgentProfile | None:
        if not _NAME_RE.match(name):
            raise ProfileError(f"invalid agent profile name: {name!r}")

        for path in self._search_paths(name):
            if path.is_file():
                return self._parse(path, name)
        return None

    # 列出所有可解析的角色；同名时项目本地覆盖用户/内建，坏文件跳过并记日志
    def list_all(self) -> list[AgentProfile]:
        seen: dict[str, AgentProfile] = {}
        for directory in (self._builtin_dir, self._global_dir, self._project_dir):
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.toml")):
                try:
                    profile = self._parse(path, path.stem)
                except (OSError, tomllib.TOMLDecodeError, ValidationError, ProfileError) as exc:
                    logger.warning("skip invalid agent profile %s: %s", path, exc)
                    continue
                seen[profile.name] = profile
        return list(seen.values())

    # 查找路径：项目本地 > 用户全局 > 内建
    def _search_paths(self, name: str) -> list[Path]:
        return [
            self._project_dir / f"{name}.toml",
            self._global_dir / f"{name}.toml",
            self._builtin_dir / f"{name}.toml",
        ]

    # 解析并校验单个 TOML 文件
    def _parse(self, path: Path, name: str) -> AgentProfile:
        try:
            with open(path, "rb") as f:
                data = tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ProfileError(f"failed to read agent profile {path}: {exc}") from exc

        try:
            parsed = _AgentFile.model_validate(data)
        except ValidationError as exc:
            raise ProfileError(f"invalid agent profile {path}: {exc}") from exc

        agent = parsed.agent
        profile = AgentProfile(
            name=name,
            description=agent.description,
            system_prompt=agent.system_prompt.strip(),
            allowed_tools=tuple(agent.allowed_tools),
            model=agent.model,
        )
        if not profile.system_prompt:
            raise ProfileError(f"agent profile {path} has an empty system_prompt")
        return profile

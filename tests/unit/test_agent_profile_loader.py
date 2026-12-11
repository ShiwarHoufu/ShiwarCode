from pathlib import Path

import pytest

from shiwarcode.core.agents.loader import AgentProfileLoader, ProfileError

_ROLES = ["planner", "executor", "reviewer"]


# 构造隔离的 loader：项目 / 全局目录都在 tmp，内建目录用包内默认值
def make_loader(tmp_path: Path) -> AgentProfileLoader:
    return AgentProfileLoader(
        project_dir=tmp_path / "project",
        global_dir=tmp_path / "global",
    )


# 在指定目录写一个角色 TOML
def write_profile(root: Path, name: str, text: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _profile_text(name: str, tools: str = '["list_dir"]') -> str:
    return (
        "[agent]\n"
        f'description = "{name}"\n'
        f'system_prompt = "you are {name}"\n'
        f"allowed_tools = {tools}\n"
        'model = "some-model"\n'
    )


@pytest.mark.parametrize("role", _ROLES)
def test_builtin_roles_are_loadable(tmp_path: Path, role: str) -> None:
    profile = make_loader(tmp_path).load(role)
    assert profile is not None
    assert profile.name == role
    assert profile.description
    assert profile.system_prompt
    assert profile.allowed_tools


def test_unknown_role_returns_none(tmp_path: Path) -> None:
    assert make_loader(tmp_path).load("nonexistent_role_xyz") is None


def test_project_profile_parsed(tmp_path: Path) -> None:
    write_profile(
        tmp_path / "project",
        "tester",
        _profile_text("tester", '["read_file", "bash"]'),
    )
    profile = make_loader(tmp_path).load("tester")
    assert profile is not None
    assert profile.description == "tester"
    assert profile.system_prompt == "you are tester"
    assert profile.allowed_tools == ("read_file", "bash")
    assert profile.model == "some-model"


def test_project_overrides_builtin(tmp_path: Path) -> None:
    write_profile(
        tmp_path / "project",
        "planner",
        _profile_text("local planner", '["list_dir"]'),
    )
    profile = make_loader(tmp_path).load("planner")
    assert profile is not None
    assert profile.description == "local planner"
    assert profile.allowed_tools == ("list_dir",)


def test_global_overrides_builtin_when_project_missing(tmp_path: Path) -> None:
    write_profile(
        tmp_path / "global",
        "planner",
        _profile_text("global planner", '["read_file"]'),
    )
    profile = make_loader(tmp_path).load("planner")
    assert profile is not None
    assert profile.description == "global planner"


def test_project_overrides_global(tmp_path: Path) -> None:
    write_profile(tmp_path / "global", "planner", _profile_text("global planner"))
    write_profile(tmp_path / "project", "planner", _profile_text("project planner"))
    profile = make_loader(tmp_path).load("planner")
    assert profile is not None
    assert profile.description == "project planner"


def test_invalid_toml_raises_profile_error(tmp_path: Path) -> None:
    write_profile(tmp_path / "project", "broken", "this is not toml =")
    with pytest.raises(ProfileError):
        make_loader(tmp_path).load("broken")


def test_unknown_key_raises_profile_error(tmp_path: Path) -> None:
    write_profile(
        tmp_path / "project",
        "extra",
        '[agent]\nsystem_prompt = "x"\nbogus = 1\n',
    )
    with pytest.raises(ProfileError):
        make_loader(tmp_path).load("extra")


def test_empty_system_prompt_raises_profile_error(tmp_path: Path) -> None:
    write_profile(tmp_path / "project", "empty", '[agent]\nsystem_prompt = "   "\n')
    with pytest.raises(ProfileError):
        make_loader(tmp_path).load("empty")


def test_invalid_name_raises_profile_error(tmp_path: Path) -> None:
    with pytest.raises(ProfileError):
        make_loader(tmp_path).load("../etc/passwd")


def test_list_all_skips_bad_files_and_dedupes(tmp_path: Path) -> None:
    write_profile(tmp_path / "project", "planner", _profile_text("project planner"))
    write_profile(tmp_path / "project", "broken", "not = toml =")

    profiles = make_loader(tmp_path).list_all()
    by_name = {profile.name: profile for profile in profiles}
    assert set(_ROLES) <= set(by_name)
    assert by_name["planner"].description == "project planner"
    assert "broken" not in by_name
    assert len(by_name) == len(profiles)

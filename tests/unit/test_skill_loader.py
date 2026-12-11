from pathlib import Path

import pytest

from shiwarcode.core.skills.loader import Skill, SkillError, SkillLoader

_BUILTIN_SKILLS = ["init", "review", "summarize", "orchestrate"]


# 构造隔离的 loader：项目 / 全局目录都在 tmp，内建目录用包内默认值
def make_loader(tmp_path: Path) -> SkillLoader:
    return SkillLoader(
        project_dir=tmp_path / "project",
        global_dir=tmp_path / "global",
    )


# 在指定目录写一个扁平 skill 文件
def write_skill(root: Path, name: str, text: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.md"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", _BUILTIN_SKILLS)
def test_builtin_skills_are_loadable(tmp_path: Path, name: str) -> None:
    skill = make_loader(tmp_path).resolve(name)
    assert skill is not None
    assert skill.name == name
    assert skill.description
    assert skill.system_prompt_template
    assert skill.source == "builtin"


def test_unknown_skill_returns_none(tmp_path: Path) -> None:
    assert make_loader(tmp_path).resolve("nonexistent_skill_xyz") is None


def test_render_substitutes_arguments() -> None:
    skill = Skill(
        name="test",
        description="",
        system_prompt_template="Review this: $ARGUMENTS\nBe thorough.",
    )
    rendered = skill.render("src/foo.py")
    assert "$ARGUMENTS" not in rendered
    assert "src/foo.py" in rendered


def test_no_frontmatter_uses_stem(tmp_path: Path) -> None:
    write_skill(tmp_path / "project", "plain", "你是助手，请处理：$ARGUMENTS\n")
    skill = make_loader(tmp_path).resolve("plain")
    assert skill is not None
    assert skill.name == "plain"
    assert skill.description == ""
    assert skill.allowed_tools == ()
    assert skill.source == "project"
    assert "$ARGUMENTS" in skill.system_prompt_template


def test_frontmatter_inline_values_and_tools(tmp_path: Path) -> None:
    write_skill(
        tmp_path / "project",
        "custom",
        '---\nname: "custom-name"\ndescription: "自定义 skill"\n'
        "allowed_tools:\n  - read_file\n  - bash\n---\n正文 $ARGUMENTS\n",
    )
    skill = make_loader(tmp_path).resolve("custom")
    assert skill is not None
    # frontmatter 里的 name 优先于文件名
    assert skill.name == "custom-name"
    assert skill.description == "自定义 skill"
    assert skill.allowed_tools == ("read_file", "bash")


def test_inline_tool_list(tmp_path: Path) -> None:
    write_skill(
        tmp_path / "project",
        "inline",
        '---\nname: inline\nallowed_tools: [read_file, "list_dir"]\n---\nbody\n',
    )
    skill = make_loader(tmp_path).resolve("inline")
    assert skill is not None
    assert skill.allowed_tools == ("read_file", "list_dir")


def test_folded_description(tmp_path: Path) -> None:
    write_skill(
        tmp_path / "project",
        "folded",
        "---\nname: folded\ndescription: >\n  第一行\n  第二行\n---\nbody\n",
    )
    skill = make_loader(tmp_path).resolve("folded")
    assert skill is not None
    assert skill.description == "第一行 第二行"


def test_literal_description_keeps_newlines(tmp_path: Path) -> None:
    write_skill(
        tmp_path / "project",
        "literal",
        "---\nname: literal\ndescription: |\n  第一行\n  第二行\n---\nbody\n",
    )
    skill = make_loader(tmp_path).resolve("literal")
    assert skill is not None
    assert skill.description == "第一行\n第二行"


def test_directory_style_skill(tmp_path: Path) -> None:
    skill_dir = tmp_path / "project" / "deep"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("目录式正文 $ARGUMENTS\n", encoding="utf-8")

    skill = make_loader(tmp_path).resolve("deep")
    assert skill is not None
    assert skill.name == "deep"
    assert skill.source == "project"
    assert skill.system_prompt_template == "目录式正文 $ARGUMENTS"


def test_project_overrides_builtin(tmp_path: Path) -> None:
    write_skill(
        tmp_path / "project",
        "review",
        "---\nname: review\ndescription: local review\n---\nlocal body\n",
    )
    skill = make_loader(tmp_path).resolve("review")
    assert skill is not None
    assert skill.source == "project"
    assert skill.description == "local review"
    assert skill.system_prompt_template == "local body"


def test_global_fallback(tmp_path: Path) -> None:
    write_skill(
        tmp_path / "global",
        "review",
        "---\nname: review\ndescription: global review\n---\nglobal body\n",
    )
    skill = make_loader(tmp_path).resolve("review")
    assert skill is not None
    assert skill.source == "global"
    assert skill.description == "global review"


def test_invalid_name_raises(tmp_path: Path) -> None:
    with pytest.raises(SkillError):
        make_loader(tmp_path).resolve("../etc/passwd")


def test_empty_body_raises(tmp_path: Path) -> None:
    write_skill(tmp_path / "project", "empty", "---\nname: empty\n---\n\n")
    with pytest.raises(SkillError):
        make_loader(tmp_path).resolve("empty")


def test_invalid_frontmatter_name_raises(tmp_path: Path) -> None:
    write_skill(
        tmp_path / "project",
        "bad",
        '---\nname: "../x"\n---\nbody\n',
    )
    with pytest.raises(SkillError):
        make_loader(tmp_path).resolve("bad")


def test_list_all_dedupes_and_skips_bad(tmp_path: Path) -> None:
    write_skill(
        tmp_path / "project",
        "review",
        "---\nname: review\ndescription: local review\n---\nlocal body\n",
    )
    write_skill(tmp_path / "project", "broken", "---\nname: broken\n---\n")

    skills = make_loader(tmp_path).list_all()
    by_name = {skill.name: skill for skill in skills}
    assert set(_BUILTIN_SKILLS) <= set(by_name)
    assert by_name["review"].description == "local review"
    assert by_name["review"].source == "project"
    assert "broken" not in by_name
    assert len(by_name) == len(skills)

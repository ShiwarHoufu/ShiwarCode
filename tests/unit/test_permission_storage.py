from pathlib import Path

from shiwarcode.core.permissions.storage import load_policy_file, save_policy_file


# 文件不存在时返回空表，core 不因首次启动没有 policy.toml 而失败
def test_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_policy_file(tmp_path / "missing.toml") == {}


# 写入再读取：排序不影响结果
def test_save_then_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    save_policy_file({"write_file": "deny", "bash": "allow"}, path)
    assert load_policy_file(path) == {"bash": "allow", "write_file": "deny"}


# 写入会创建父目录，并且不留下临时文件
def test_save_creates_parent_and_leaves_no_tmp(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "policy.toml"
    save_policy_file({"bash": "allow"}, path)
    assert path.exists()
    assert not path.with_name(path.name + ".tmp").exists()
    assert load_policy_file(path) == {"bash": "allow"}


# 再次写入会整体覆盖 [always] 节
def test_save_overwrites_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    save_policy_file({"bash": "allow", "write_file": "allow"}, path)
    save_policy_file({"bash": "deny"}, path)
    assert load_policy_file(path) == {"bash": "deny"}


# 只接受 allow / deny；拼错的值和非字符串值都忽略，不影响其它条目
def test_invalid_values_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    path.write_text(
        '[always]\nbash = "yes"\nread_file = "allow"\nwrite_file = 1\n',
        encoding="utf-8",
    )
    assert load_policy_file(path) == {"read_file": "allow"}


# 坏 TOML 只记 warning，当作空表处理
def test_malformed_toml_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    path.write_text("[always\n", encoding="utf-8")
    assert load_policy_file(path) == {}


# 没有 [always] 节时返回空表
def test_missing_always_table_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    path.write_text('bash = "allow"\n', encoding="utf-8")
    assert load_policy_file(path) == {}


# 只看 [always] 节，其它 section 的同名键不生效
def test_other_sections_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    path.write_text(
        '[always]\nbash = "allow"\n\n[other]\nbash = "deny"\n',
        encoding="utf-8",
    )
    assert load_policy_file(path) == {"bash": "allow"}

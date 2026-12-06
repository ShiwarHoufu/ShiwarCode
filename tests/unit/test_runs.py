import itertools
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from shiwarcode.core import runs

_RUN_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def test_run_id_format() -> None:
    assert _RUN_ID.match(runs.new_run_id())


# 同一秒内发起的多个 run 靠 uuid 后缀区分；用假的 uuid4 去掉随机性，测试结果才稳定
def test_run_ids_are_unique_within_the_same_second(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = itertools.count()
    tail = "0" * 26  # uuid 的 hex 共 32 位，后 26 位对后缀没影响
    monkeypatch.setattr(
        runs.uuid, "uuid4", lambda: SimpleNamespace(hex=f"{next(counter):06x}{tail}")
    )
    assert len({runs.new_run_id() for _ in range(1000)}) == 1000


def test_paths_use_default_base() -> None:
    assert runs.run_dir("r1") == Path("runs") / "r1"
    assert runs.events_file("r1") == Path("runs") / "r1" / "events.jsonl"


def test_paths_accept_custom_base(tmp_path: Path) -> None:
    assert runs.run_dir("r1", tmp_path) == tmp_path / "r1"
    assert runs.events_file("r1", tmp_path) == tmp_path / "r1" / "events.jsonl"


def test_ensure_run_dir_creates_parents(tmp_path: Path) -> None:
    path = runs.ensure_run_dir("r1", tmp_path / "nested" / "runs")
    assert path == tmp_path / "nested" / "runs" / "r1"
    assert path.is_dir()


def test_ensure_run_dir_is_idempotent(tmp_path: Path) -> None:
    base = tmp_path / "runs"
    first = runs.ensure_run_dir("r1", base)
    (first / "events.jsonl").write_text("x", encoding="utf-8")
    second = runs.ensure_run_dir("r1", base)
    assert second == first
    assert (second / "events.jsonl").read_text(encoding="utf-8") == "x"  # 已有内容不受影响


def test_default_base_is_relative_to_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert runs.ensure_run_dir("r1") == Path("runs") / "r1"
    assert (tmp_path / "runs" / "r1").is_dir()

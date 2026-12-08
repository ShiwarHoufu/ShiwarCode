import sys
from pathlib import Path

import pytest

import shiwarcode
from shiwarcode.cli.main import main

pytestmark = pytest.mark.usefixtures("isolated_env")


def test_version_flag_prints_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["shiwar", "--version"])
    main()
    assert capsys.readouterr().out.strip() == shiwarcode.__version__


def test_no_command_prints_help_and_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["shiwar"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert "usage: shiwar" in out
    assert "trace" in out  # trace 子命令已注册


# trace 子命令：文件不存在时退出码 1（顺带验证 main 的分发和参数解析）
def test_trace_command_without_a_trace_file_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SHIWAR_TRACE_FILE", str(tmp_path / "nope.jsonl"))
    monkeypatch.setattr(sys, "argv", ["shiwar", "trace", "--layer", "llm"])
    # 真的 setup_logging 会给 root logger 挂一个绑在 capsys 流上的 handler；
    # 之后 capsys 恢复，那个 handler 就一直在往关掉的流里写
    monkeypatch.setattr("shiwarcode.cli.main.setup_logging", lambda config: None)
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 1
    assert "trace file not found" in capsys.readouterr().err

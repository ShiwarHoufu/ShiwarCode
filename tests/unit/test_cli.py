import sys

import pytest

import shiwarcode
from shiwarcode.cli.main import main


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
    assert "usage: shiwar" in capsys.readouterr().out

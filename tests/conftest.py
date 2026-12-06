import os
from pathlib import Path

import pytest


# 隔离真实环境：清掉 SHIWAR_* 变量、TOML 路径指向不存在的文件、切到临时目录（避开仓库里的 .env）
@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in list(os.environ):
        if name.startswith("SHIWAR_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("SHIWAR_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.chdir(tmp_path)
    return tmp_path

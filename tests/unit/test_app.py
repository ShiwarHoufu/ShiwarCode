import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.app import CoreApp
from shiwarcode.core.bus.envelope import INVALID_PARAMS, RpcError
from shiwarcode.core.bus.events import StepStartedEvent
from tests.conftest import core_app_config

pytestmark = pytest.mark.usefixtures("isolated_env")


# 假的连接 writer：write 记下来，drain 一直等到 released 被置位
class _GatedWriter:
    def __init__(self) -> None:
        self.written: list[dict[str, Any]] = []
        self.released = asyncio.Event()

    def write(self, data: bytes) -> None:
        self.written.append(json.loads(data))

    async def drain(self) -> None:
        await self.released.wait()


# 在 runs/r1/events.jsonl 里写若干条 step.started 历史事件
def _write_history(tmp_path: Path, *steps: int) -> None:
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "events.jsonl").write_text(
        "".join(
            StepStartedEvent(run_id="r1", step=step).model_dump_json() + "\n" for step in steps
        ),
        encoding="utf-8",
    )


# 回放和实时订阅之间不留空窗：handler 写出回放内容时卡住，这期间产生的事件也必须收到
async def test_event_published_during_replay_is_not_lost(tmp_path: Path) -> None:
    _write_history(tmp_path, 1, 2)
    app = CoreApp(core_app_config(7438))  # 只测 handler，不启动服务器，端口用不上
    writer = _GatedWriter()

    task = asyncio.create_task(
        app._subscribe_handler(
            {"type": "event.subscribe", "topics": ["step.*"], "replay_from_run": "r1"},
            writer,  # type: ignore[arg-type]
        )
    )
    await asyncio.sleep(0)  # handler 一路跑到 drain 才让出控制权
    assert [msg["event"]["step"] for msg in writer.written] == [1, 2]

    publish = asyncio.create_task(app._bus.publish(StepStartedEvent(run_id="r1", step=3)))
    writer.released.set()
    result = await task
    await publish

    assert result.replayed_count == 2
    # 如果先 drain 再注册订阅，step 3 会落进空窗里收不到
    assert [msg["event"]["step"] for msg in writer.written] == [1, 2, 3]


# skill.list 返回内建 skill，并带上项目本地覆盖
async def test_skill_list_returns_builtin_and_project_skills(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".shiwar" / "skills"
    skill_dir.mkdir(parents=True)
    (skill_dir / "local.md").write_text(
        "---\nname: local\ndescription: local skill\n---\nbody\n", encoding="utf-8"
    )

    app = CoreApp(core_app_config(7438))
    result = await app._skill_list_handler(
        {"type": "skill.list"}, None  # type: ignore[arg-type]
    )

    by_name = {skill.name: skill for skill in result.skills}
    assert {"init", "review", "summarize", "orchestrate"} <= set(by_name)
    assert by_name["local"].source == "project"
    assert by_name["local"].description == "local skill"
    assert by_name["review"].source == "builtin"


# skill.list 的 workspace_root 决定项目 skill 目录，和 daemon 的 cwd 无关
async def test_skill_list_uses_command_workspace_root(tmp_path: Path) -> None:
    root = tmp_path / "projA"
    skill_dir = root / ".shiwar" / "skills"
    skill_dir.mkdir(parents=True)
    (skill_dir / "only-a.md").write_text(
        "---\nname: only-a\ndescription: from A\n---\nbody\n", encoding="utf-8"
    )

    app = CoreApp(core_app_config(7438))
    result = await app._skill_list_handler(
        {"type": "skill.list", "workspace_root": str(root)},
        None,  # type: ignore[arg-type]
    )

    by_name = {skill.name: skill for skill in result.skills}
    assert by_name["only-a"].source == "project"


# 非法 root 在抢占 run 槽位之前就返回 INVALID_PARAMS
async def test_agent_run_rejects_invalid_workspace_without_reserving_slot(
    tmp_path: Path,
) -> None:
    app = CoreApp(core_app_config(7438))

    with pytest.raises(RpcError) as exc_info:
        await app._agent_run_handler(
            {"type": "agent.run", "goal": "g", "workspace_root": "relative/path"},
            None,  # type: ignore[arg-type]
        )

    assert exc_info.value.code == INVALID_PARAMS
    assert app._run_active is False
    assert not (tmp_path / "runs").exists()


# 模拟非 loopback 连接：peername 是局域网地址
class _RemoteWriter:
    def get_extra_info(self, name: str) -> tuple[str, int]:
        assert name == "peername"
        return "192.168.1.5", 5000


# 默认配置下，远程连接不能指定 workspace_root；agent.run 也不能占槽位
async def test_remote_workspace_root_is_rejected_by_default(tmp_path: Path) -> None:
    root = tmp_path / "projA"
    root.mkdir()
    app = CoreApp(core_app_config(7438))

    with pytest.raises(RpcError) as exc_info:
        await app._agent_run_handler(
            {"type": "agent.run", "goal": "g", "workspace_root": str(root)},
            _RemoteWriter(),  # type: ignore[arg-type]
        )

    assert exc_info.value.code == INVALID_PARAMS
    assert "loopback" in exc_info.value.message
    assert app._run_active is False


# 显式开启 allow_remote_workspace 后，远程连接可以指定 root
async def test_remote_workspace_root_is_accepted_when_enabled(tmp_path: Path) -> None:
    root = tmp_path / "projA"
    skill_dir = root / ".shiwar" / "skills"
    skill_dir.mkdir(parents=True)
    (skill_dir / "remote.md").write_text(
        "---\nname: remote\ndescription: from A\n---\nbody\n", encoding="utf-8"
    )

    app = CoreApp(core_app_config(7438, allow_remote_workspace=True))
    result = await app._skill_list_handler(
        {"type": "skill.list", "workspace_root": str(root)},
        _RemoteWriter(),  # type: ignore[arg-type]
    )

    by_name = {skill.name: skill for skill in result.skills}
    assert by_name["remote"].source == "project"

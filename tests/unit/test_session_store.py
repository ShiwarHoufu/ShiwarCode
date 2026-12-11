import json
from pathlib import Path

import pytest

from shiwarcode.core.session.model import Session
from shiwarcode.core.session.store import SessionStore


def _session(sid: str = "sess-1") -> Session:
    return Session(
        id=sid,
        mode="chat",
        status="waiting_for_input",
        title="hello",
        created_at="2026-12-09T10:00:00+00:00",
        updated_at="2026-12-09T10:01:00+00:00",
        run_ids=["run-1"],
    )


# 首次构造时自动创建 sessions 根目录，不需要调用方先 mkdir
def test_store_creates_root(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "sessions"
    store = SessionStore(root)
    assert root.is_dir()
    assert store.session_dir("sess-1") == root / "sess-1"


# meta 经过 JSON 文件往返后字段完整
def test_meta_roundtrip(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.write_meta(_session())
    assert store.read_meta("sess-1") == _session()
    assert json.loads((tmp_path / "sess-1" / "meta.json").read_text(encoding="utf-8"))[
        "run_ids"
    ] == ["run-1"]


# thread.jsonl 每行带 ts/run_id 便于排查，但读回时只保留 role/content
def test_append_and_read_messages_strip_metadata(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_message("sess-1", "user", "hello", run_id="run-1")
    store.append_message(
        "sess-1",
        "assistant",
        [{"type": "text", "text": "hi"}],
        run_id="run-1",
    )

    raw = (tmp_path / "sess-1" / "thread.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(raw[0])["run_id"] == "run-1"
    assert "ts" in json.loads(raw[0])
    assert store.read_messages("sess-1") == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
    ]


# 批量追加只写这次 run 的增量，顺序与 messages 一致
def test_append_messages_writes_delta_in_order(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_messages(
        "sess-1",
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "tool_use", "id": "t1", "name": "bash", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
            },
        ],
        run_id="run-2",
    )
    assert store.read_messages("sess-1") == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "a"},
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
        },
    ]


# 还没有 thread.jsonl 时读为空列表，不抛异常
def test_read_messages_missing_file(tmp_path: Path) -> None:
    assert SessionStore(tmp_path).read_messages("sess-1") == []


# 坏行、非 object 行、未知 role、非法 content 都跳过，不影响其余消息
def test_read_messages_skips_malformed_rows(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    path = tmp_path / "sess-1" / "thread.jsonl"
    path.parent.mkdir(parents=True)
    rows = [
        "{not json",
        json.dumps(["not", "an", "object"]),
        json.dumps({"role": "system", "content": "x"}),
        json.dumps({"role": "user", "content": 42}),
        json.dumps({"role": "user", "content": "kept"}),
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    assert store.read_messages("sess-1") == [{"role": "user", "content": "kept"}]


# 未执行的 tool_use 只删 block：同一条 assistant 里的 text 保留
def test_repair_keeps_text_when_tool_use_is_orphan(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_message("sess-1", "user", "first")
    store.append_message(
        "sess-1",
        "assistant",
        [
            {"type": "text", "text": "let me check"},
            {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}},
        ],
        run_id="run-1",
    )
    # 上一轮被取消，t1 没有 tool_result；后面又开始了新的一轮
    store.append_message("sess-1", "user", "second")

    assert store.read_messages("sess-1") == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": [{"type": "text", "text": "let me check"}]},
        {"role": "user", "content": "second"},
    ]


# 只剩孤儿 tool_use 的 assistant 消息整条丢弃，但后面的新消息必须保留（回归对标的裁剪 bug）
def test_repair_drops_empty_assistant_but_keeps_later_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_message("sess-1", "user", "first")
    store.append_message(
        "sess-1",
        "assistant",
        [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}],
        run_id="run-1",
    )
    store.append_message("sess-1", "user", "second")

    assert store.read_messages("sess-1") == [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
    ]


# 配平的 tool_use / tool_result 原样保留
def test_repair_keeps_paired_tool_blocks(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    use = {"type": "tool_use", "id": "t1", "name": "bash", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
    store.append_message("sess-1", "assistant", [use], run_id="run-1")
    store.append_message("sess-1", "user", [result], run_id="run-1")

    assert store.read_messages("sess-1") == [
        {"role": "assistant", "content": [use]},
        {"role": "user", "content": [result]},
    ]


# 指向未知 tool_use 的 tool_result 会被删掉，消息里的其它 block 保留
def test_repair_drops_unknown_tool_result(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_message(
        "sess-1",
        "user",
        [
            {"type": "tool_result", "tool_use_id": "ghost", "content": "x"},
            {"type": "text", "text": "note"},
        ],
        run_id="run-1",
    )

    assert store.read_messages("sess-1") == [
        {"role": "user", "content": [{"type": "text", "text": "note"}]},
    ]


# 读回 thread 时超长 tool_result 被截断，保留前 4000 字符
def test_read_messages_truncates_long_tool_results(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    long = "x" * 10_000
    use = {"type": "tool_use", "id": "t1", "name": "bash", "input": {}}
    store.append_message("sess-1", "assistant", [use], run_id="run-1")
    store.append_message(
        "sess-1",
        "user",
        [{"type": "tool_result", "tool_use_id": "t1", "content": long}],
        run_id="run-1",
    )

    messages = store.read_messages("sess-1")
    content = messages[1]["content"][0]["content"]
    assert len(content) < len(long)
    assert content.startswith("x" * 4_000)
    assert "6000 chars omitted" in content


# 先 repair 再截断：指向未知 tool_use 的结果被删掉，有效结果被截断
def test_repair_happens_before_truncation(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    long = "y" * 10_000
    use = {"type": "tool_use", "id": "t1", "name": "bash", "input": {}}
    store.append_message("sess-1", "assistant", [use], run_id="run-1")
    store.append_message(
        "sess-1",
        "user",
        [
            {"type": "tool_result", "tool_use_id": "ghost", "content": long},
            {"type": "tool_result", "tool_use_id": "t1", "content": long},
        ],
        run_id="run-1",
    )

    messages = store.read_messages("sess-1")
    blocks = messages[1]["content"]
    assert len(blocks) == 1
    assert blocks[0]["tool_use_id"] == "t1"
    assert "chars omitted" in blocks[0]["content"]


# 构造参数可以覆盖截断阈值
def test_store_uses_configured_truncation_limits(tmp_path: Path) -> None:
    store = SessionStore(tmp_path, tool_result_limit=100, tool_result_keep=20)
    long = "z" * 500
    use = {"type": "tool_use", "id": "t1", "name": "bash", "input": {}}
    store.append_message("sess-1", "assistant", [use], run_id="run-1")
    store.append_message(
        "sess-1",
        "user",
        [{"type": "tool_result", "tool_use_id": "t1", "content": long}],
        run_id="run-1",
    )

    messages = store.read_messages("sess-1")
    content = messages[1]["content"][0]["content"]
    assert content.startswith("z" * 20)
    assert "480 chars omitted" in content


# write_compacted 原子重写 thread，并把旧文件复制成 .bak
def test_write_compacted_rewrites_thread_and_keeps_backup(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_message("sess-1", "user", "old question", run_id="run-1")
    store.append_message("sess-1", "assistant", "old answer", run_id="run-1")

    messages = [
        {"role": "user", "content": "summary"},
        {"role": "assistant", "content": "ack"},
    ]
    backup = store.write_compacted("sess-1", messages, run_id="run-2")

    assert backup is not None
    assert backup.exists()
    backup_rows = [
        json.loads(line) for line in backup.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["content"] for row in backup_rows] == ["old question", "old answer"]

    path = tmp_path / "sess-1" / "thread.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["role"] for row in rows] == ["user", "assistant"]
    assert [row["content"] for row in rows] == ["summary", "ack"]
    assert all(row["compacted"] is True for row in rows)
    assert all(row["run_id"] == "run-2" for row in rows)
    assert store.read_messages("sess-1") == messages
    assert not (tmp_path / "sess-1" / "thread.jsonl.tmp").exists()


# session 目录不存在时也能写入
def test_write_compacted_creates_session_dir(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    backup = store.write_compacted(
        "new-sid", [{"role": "user", "content": "summary"}]
    )
    assert backup is None  # 原来没有 thread，无需备份
    assert (tmp_path / "new-sid" / "thread.jsonl").is_file()


# 替换失败时原 thread 保持不变，也不残留临时文件
def test_write_compacted_failure_keeps_original_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path)
    store.append_message("sess-1", "user", "old", run_id="run-1")
    path = tmp_path / "sess-1" / "thread.jsonl"
    before = path.read_text(encoding="utf-8")

    def boom(src: str, dst: str) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("shiwarcode.core.session.store.os.replace", boom)

    with pytest.raises(OSError):
        store.write_compacted("sess-1", [{"role": "user", "content": "new"}])

    assert path.read_text(encoding="utf-8") == before
    assert not (tmp_path / "sess-1" / "thread.jsonl.tmp").exists()


# notes.md 不存在时读为空，追加后能读到内容与 run_id
def test_notes_read_and_append(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    assert store.read_notes("sess-1") == ""

    store.append_note("sess-1", "Python 3.12", "run-1")

    notes = store.read_notes("sess-1")
    assert "## Note (" in notes
    assert "Python 3.12" in notes
    assert "run-1" in notes

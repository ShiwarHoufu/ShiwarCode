from __future__ import annotations

from typing import Any

from shiwarcode.core.compact.budget import truncate_tool_results


def _tool_result_msg(content: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "id1", "content": content}],
    }


# 内容未超过阈值时原文不变
def test_short_tool_result_untouched() -> None:
    text = "x" * 7_999
    msgs = [_tool_result_msg(text)]
    result = truncate_tool_results(msgs, limit=8_000, keep=4_000)
    assert result[0]["content"][0]["content"] == text


# 恰好等于阈值时不截断
def test_exact_limit_untouched() -> None:
    text = "z" * 8_000
    msgs = [_tool_result_msg(text)]
    result = truncate_tool_results(msgs, limit=8_000, keep=4_000)
    assert result[0]["content"][0]["content"] == text


# 超过阈值时保留前 keep 个字符，并附上省略字符数
def test_long_tool_result_truncated() -> None:
    text = "y" * 10_000
    msgs = [_tool_result_msg(text)]
    result = truncate_tool_results(msgs, limit=8_000, keep=4_000)
    truncated = result[0]["content"][0]["content"]
    assert len(truncated) < len(text)
    assert truncated.startswith("y" * 4_000)
    assert "6000 chars omitted" in truncated


# 非 tool_result 的 block（例如 text）不受影响
def test_non_tool_result_block_untouched() -> None:
    long_text = "a" * 20_000
    msgs = [{"role": "user", "content": [{"type": "text", "text": long_text}]}]
    result = truncate_tool_results(msgs, limit=8_000, keep=4_000)
    assert result[0]["content"][0]["text"] == long_text


# 同一条 user 消息里的多个 tool_result 各自独立判断
def test_multiple_tool_results_independent() -> None:
    short = "s" * 100
    long = "l" * 10_000
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": short},
                {"type": "tool_result", "tool_use_id": "b", "content": long},
            ],
        }
    ]
    result = truncate_tool_results(msgs, limit=8_000, keep=4_000)
    blocks = result[0]["content"]
    assert blocks[0]["content"] == short
    assert "chars omitted" in blocks[1]["content"]


# assistant 消息不做截断
def test_assistant_message_untouched() -> None:
    text = "a" * 20_000
    msgs = [{"role": "assistant", "content": text}]
    result = truncate_tool_results(msgs, limit=8_000, keep=4_000)
    assert result[0]["content"] == text


# 返回新对象，不修改入参
def test_does_not_mutate_input() -> None:
    text = "m" * 10_000
    msgs = [_tool_result_msg(text)]
    result = truncate_tool_results(msgs, limit=8_000, keep=4_000)

    assert msgs[0]["content"][0]["content"] == text
    assert result[0] is not msgs[0]
    assert result[0]["content"] is not msgs[0]["content"]
    assert result[0]["content"][0] is not msgs[0]["content"][0]

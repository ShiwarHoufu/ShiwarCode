from typing import Any

from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.registry import ToolRegistry


class _NoopTool(BaseTool):
    def __init__(self, name: str) -> None:
        self.name = name
        self.description = f"{name} does nothing"
        self.input_schema = {"type": "object", "properties": {}, "required": []}

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        return ToolResult(content="")


def test_get_returns_registered_tool() -> None:
    registry = ToolRegistry()
    tool = _NoopTool("alpha")
    registry.register(tool)
    assert registry.get("alpha") is tool


def test_get_unknown_returns_none() -> None:
    assert ToolRegistry().get("alpha") is None


def test_register_same_name_overrides() -> None:
    registry = ToolRegistry()
    first = _NoopTool("alpha")
    second = _NoopTool("alpha")
    registry.register(first)
    registry.register(second)
    assert registry.get("alpha") is second
    assert len(registry.tool_schemas()) == 1


def test_tool_schemas_shape_and_registration_order() -> None:
    registry = ToolRegistry()
    registry.register(_NoopTool("alpha"))
    registry.register(_NoopTool("beta"))
    assert registry.tool_schemas() == [
        {
            "name": "alpha",
            "description": "alpha does nothing",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "beta",
            "description": "beta does nothing",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
    ]


def test_empty_registry_has_no_schemas() -> None:
    assert ToolRegistry().tool_schemas() == []

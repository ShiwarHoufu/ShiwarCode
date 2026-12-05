from shiwarcode.core import bus


def test_all_exports_exist() -> None:
    missing = [name for name in bus.__all__ if not hasattr(bus, name)]
    assert missing == []

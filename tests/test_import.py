"""Check that the library imports from this tree."""

import geodive


def test_import() -> None:
    assert geodive.__name__ == "geodive"

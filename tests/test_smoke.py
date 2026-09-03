"""Smoke-test the installed shareable library."""

import geodive


def test_import() -> None:
    assert geodive.__name__ == "geodive"

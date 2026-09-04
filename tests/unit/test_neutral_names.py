"""Test evaluation-set positional field order."""

from __future__ import annotations

from geodive.data.gallery import EvalSet


def test_evalset_positional_field_order() -> None:
    value = EvalSet(
        [],
        [],
        [],
        lambda _row: None,
        {},
        None,
        0,
        0,
        None,
        32,
        "disabled",
    )
    assert value.gallery_ids == []
    assert value.categories_source == "disabled"

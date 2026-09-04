"""Test neutral evaluation-set and cache-store compatibility names."""

from __future__ import annotations

from geodive.cache import image, store
from geodive.data import evalset, gallery


def test_historical_and_neutral_names_are_identical() -> None:
    assert evalset.Dense20KEvalSet is gallery.EvalSet
    assert evalset.build_dense20k_evalset is gallery.build_evalset
    assert evalset.load_dense20k_imagery is gallery.load_tiled_imagery
    assert image.load_bound_cache is store.load_bound_cache
    assert image.write_bound_cache is store.write_bound_cache


def test_historical_evalset_keeps_positional_field_order() -> None:
    value = evalset.Dense20KEvalSet(
        [], [], [], lambda _row: None, {}, None, 0, 0, None, 32, "disabled",
    )
    assert value.gallery_ids == []
    assert value.categories_source == "disabled"

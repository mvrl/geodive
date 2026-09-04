"""Test preferred and compatibility names for fitted-head randomness."""

from __future__ import annotations

from geodive import rng


def test_seed_fit_is_reset_fit_rngs() -> None:
    assert rng.seed_fit is rng.reset_fit_rngs


def test_reset_fit_rngs_returns_derived_seed() -> None:
    assert rng.reset_fit_rngs(3, 1, "sizeaware") == rng.fit_seed(3, 1, "sizeaware")


def test_reset_fit_rngs_invokes_hooks_in_order() -> None:
    calls: list[str] = []
    rng.reset_fit_rngs(
        3,
        1,
        "sizeaware",
        reset_hooks=(lambda: calls.append("first"), lambda: calls.append("second")),
    )
    assert calls == ["first", "second"]

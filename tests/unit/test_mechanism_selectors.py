"""Test the explicit registry of public mechanism selectors."""

import numpy as np
import pytest

from geodive.comparisons import mechanisms
from geodive.comparisons.mechanisms import MECHANISM_SELECTORS
from geodive.descent.search import (
    AttentionSamplingSearch,
    GreedyPathSearch,
    LevelSyncTopKSearch,
    ZoomSearchTransplantSearch,
)


def test_mechanism_selector_order_and_classes() -> None:
    assert tuple(MECHANISM_SELECTORS) == (
        "attention_sampling",
        "greedy_path",
        "levelsync_topk",
        "zoomsearch",
    )
    parameters = {
        "attention_temperature": 0.1,
        "attention_level": 1,
        "levelsync_topk": 2,
        "zoom_max_branches": 3,
    }
    selected = {"threshold": 0.5, "depth_bias": 0.3}
    expected = {
        "attention_sampling": AttentionSamplingSearch,
        "greedy_path": GreedyPathSearch,
        "levelsync_topk": LevelSyncTopKSearch,
        "zoomsearch": ZoomSearchTransplantSearch,
    }
    for name, strategy_type in expected.items():
        strategy = MECHANISM_SELECTORS[name](parameters, 0, 4, selected)
        assert isinstance(strategy, strategy_type)


def test_zoomsearch_class_label_is_descriptive_only() -> None:
    assert "zoomsearch_transplant" not in MECHANISM_SELECTORS
    assert ZoomSearchTransplantSearch.name == "zoomsearch_transplant"


def test_mechanism_arm_order_is_frozen() -> None:
    assert mechanisms._arm_names({"beam_widths": [1]}) == (
        "sizeaware",
        "beam_w1",
        "beam_w1_bestfirst",
        "attention_sampling",
        "attention_sampling_bestfirst",
        "greedy_path",
        "greedy_path_bestfirst",
        "levelsync_topk",
        "levelsync_topk_bestfirst",
        "zoomsearch",
        "zoomsearch_bestfirst",
    )


def test_search_visit_rejects_an_unregistered_selector() -> None:
    with pytest.raises(ValueError, match="mechanism: expected registered name, got"):
        mechanisms._search_visit(
            "missing",
            np.empty(0),
            np.empty(0),
            None,
            1,
            0,
            0,
            {},
        )

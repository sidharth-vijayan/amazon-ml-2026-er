"""Checks for the optional calibrated EF decision rule."""
import numpy as np
import pandas as pd
import pytest

from ber.decide_v2 import apply_v2


def test_apply_v2_selects_only_scored_pairs_and_enforces_unique_candidate():
    """Even when two S1s score the same candidate, it is emitted once."""
    scores = pd.DataFrame({"s1_rid": [11, 11, 12, 12],
                           "cand_rid": [21, 22, 21, 23],
                           "prob": [0.99, 0.99, 0.6, 0.99]})
    source = scores.copy(deep=True)
    selected = apply_v2(scores, n_samples=64)
    assert list(selected.columns) == ["s1_rid", "cand_rid"]
    assert selected.cand_rid.is_unique
    assert set(map(tuple, selected.to_numpy())).issubset(
        set(map(tuple, scores[["s1_rid", "cand_rid"]].to_numpy())))
    pd.testing.assert_frame_equal(scores, source)


def test_apply_v2_rejects_invalid_probability_scale():
    """Scale validation catches nonfinite and nonpositive values."""
    scores = pd.DataFrame({"s1_rid": [11], "cand_rid": [21], "prob": [0.9]})
    for scale in (0, -1, np.nan):
        with pytest.raises(ValueError):
            apply_v2(scores, prob_scale=scale)

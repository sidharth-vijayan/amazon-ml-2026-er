"""Checks for cheap stage-0 signals and two-sided candidate caps."""
import numpy as np
import pandas as pd

from ber.pruner import cheap_features, model_path, select_candidates


def test_cheap_features_capture_name_and_number_evidence():
    """Stage 0 distinguishes an exact number set from a contradictory address."""
    s1, c1, c2 = 10_000_000_001, 20_000_000_001, 20_000_000_002
    norm = pd.DataFrame({
        "rid": [s1, c1, c2],
        "name_core": ["cedar dental", "cedar dental", "cedar clinic"],
        "addr_numbers": ["53 7", "7 53", "99"],
    })
    cands = pd.DataFrame({"s1_rid": [s1, s1], "cand_rid": [c1, c2],
                          "p_core": [1, 0], "block_score": [95.0, 70.0]})
    feats = cheap_features(cands, norm, step=1)
    assert feats.loc[0, "num_exact"] == 1
    assert feats.loc[0, "num_jaccard"] == 1
    assert feats.loc[1, "num_jaccard"] == 0
    assert feats.loc[0, "name_ratio"] > feats.loc[1, "name_ratio"]
    assert all(np.issubdtype(feats[col].dtype, np.number) for col in feats)


def test_two_sided_caps_and_model_path():
    """A candidate shared by two S1 records stays with its best-scored S1."""
    rows = pd.DataFrame({"s1_rid": [11, 11, 12], "cand_rid": [21, 22, 21],
                         "p_core": [1, 0, 1], "block_score": [90, 80, 95]})
    selected = select_candidates(rows, np.array([0.9, 0.8, 0.95]), top_k=2, top_m=1)
    assert set(zip(selected.s1_rid, selected.cand_rid)) == {(11, 22), (12, 21)}
    assert model_path("dev_v1").name == "pruner_dev_v1.txt"

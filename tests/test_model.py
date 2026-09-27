"""Checks for two-stage competition context and probability calibration bins."""
import numpy as np
import pandas as pd

from ber.model import _predict_booster, calibration_bins, context_features
from scripts.error_analysis import worst_errors


def test_context_competition_and_sibling_support():
    """Ranks compare both directions and the top other sibling supplies text evidence."""
    s1, s2 = 10_000_000_001, 10_000_000_002
    a, b, c = 20_000_000_001, 20_000_000_002, 20_000_000_003
    feats = pd.DataFrame({"s1_rid": [s1, s1, s2, s2],
                          "cand_rid": [a, b, b, c]})
    p = np.array([0.9, 0.8, 0.4, 0.7], np.float32)
    norm = pd.DataFrame({"rid": [a, b, c],
                         "name_core": ["alpha bakery", "alpha bakery", "other shop"],
                         "addr_norm": ["53 main rd", "53 main rd", "99 other st"]})
    ctx = context_features(feats, p, norm)
    assert ctx["f_ctx_s1_rank"].tolist() == [1, 2, 2, 1]
    assert ctx["f_ctx_cand_rank"].tolist() == [1, 1, 2, 1]
    assert ctx.loc[1, "f_ctx_cand_margin"] == np.float32(0.8 - 0.4)
    assert ctx.loc[0, "f_ctx_sibling_name"] == 100
    assert ctx.loc[0, "f_ctx_sibling_addr"] == 100


def test_same_address_context_counts_other_strong_candidates():
    """Only other scored records at a nonempty address support the pair."""
    s1, a, b, c = 10_000_000_001, 20_000_000_001, 20_000_000_002, 20_000_000_003
    feats = pd.DataFrame({"s1_rid": [s1] * 3, "cand_rid": [a, b, c]})
    norm = pd.DataFrame({"rid": [a, b, c],
                         "addr_norm": ["53 main road", "53 main road", ""],
                         "name_core": ["a", "b", "c"]})
    ctx = context_features(feats, np.array([0.9, 0.7, 0.99], np.float32),
                           norm, with_addr_support=True)
    assert ctx["f_ctx_same_addr_siblings"].tolist() == [1, 1, 0]
    assert ctx["f_ctx_same_addr_strong"].tolist() == [1, 1, 0]


def test_calibration_bins():
    """Twenty bins retain the observed and predicted rates for nonempty bins."""
    bins = calibration_bins(np.array([0.01, 0.02, 0.99], np.float32),
                            np.array([0, 1, 1], np.int8))
    assert bins.loc[0, "n"] == 2
    assert bins.loc[0, "actual"] == 0.5
    assert bins.loc[19, "n"] == 1


def test_prediction_tree_limit_reaches_lightgbm():
    """The optional fast inference cap is passed to each prediction chunk."""
    class RecordingBooster:
        """Minimal predictor recording iteration limits."""

        def __init__(self):
            self.rounds = []

        def feature_name(self):
            """Return the single synthetic model input."""
            return ["f_x"]

        def predict(self, frame, num_threads, num_iteration):
            """Record the tree limit and return aligned probabilities."""
            self.rounds.append(num_iteration)
            return np.full(len(frame), 0.75, np.float32)

    booster = RecordingBooster()
    out = _predict_booster(booster, pd.DataFrame({"f_x": [1, 2, 3]}),
                           chunk=2, num_iteration=500)
    assert out.tolist() == [0.75, 0.75, 0.75]
    assert booster.rounds == [500, 500]


def test_worst_errors_uses_raw_record_text():
    """Error rows retain both raw names and addresses for inspection."""
    from ber.split import fold_of

    rid = next(10_000_000_000 + i for i in range(1, 100)
               if fold_of([10_000_000_000 + i])[0] == 0)
    c1, c2 = 20_000_000_001, 20_000_000_002
    scores = pd.DataFrame({"s1_rid": [rid, rid], "cand_rid": [c1, c2],
                           "prob": [0.9, 0.1]})
    truth = pd.DataFrame({"s1_rid": [rid], "cand_rid": [c2]})
    norm = pd.DataFrame({"rid": [rid, c1, c2], "country": ["France"] * 3,
                         "name_raw": ["Maison", "Other", "Maison SARL"],
                         "addr_raw": ["12 Rue", "14 Rue", "12 Rue"]})
    fp, fn = worst_errors(scores, truth, norm, 40)
    assert fp.iloc[0]["cand_name"] == "Other"
    assert fn.iloc[0]["cand_address"] == "12 Rue"

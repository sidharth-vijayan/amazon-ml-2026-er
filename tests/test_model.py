"""Checks for two-stage competition context and probability calibration bins."""
import numpy as np
import pandas as pd

from ber.model import _predict_booster, calibration_bins, context_features, orphan_keep, predict, sibling_evidence, train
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


def test_orphan_drop_removes_whole_s1_entities_from_stage_two(monkeypatch):
    """BER_ORPHAN_DROP removes about that share of S1 entities, with all their pairs, from fold 0 too."""
    rng = np.random.default_rng(0)
    s1 = np.repeat(10_000_000_000 + np.arange(3000), 3)
    label = np.tile([1, 0, 0], 3000).astype(np.int8)
    df = pd.DataFrame({"s1_rid": s1, "cand_rid": 20_000_000_000 + np.arange(len(s1)),
                       "f_x": label + rng.normal(0, 0.3, len(s1)), "label": label})
    monkeypatch.setenv("BER_ORPHAN_DROP", "0.2")
    model = train(df, rounds=20)
    keep = orphan_keep(np.unique(s1), 0.2)
    assert 0.75 < keep.mean() < 0.85
    gone = set(np.unique(s1)[~keep])
    scored = model.validation_scores["s1_rid"]
    assert len(scored) and not scored.isin(gone).any()
    assert (scored.value_counts() == 3).all()


def test_cand_trim_returns_only_pairs_passing_stage_one():
    """With cand_trim, predict returns just the pairs whose stage-1 mean probability reaches the trim."""
    rng = np.random.default_rng(1)
    s1 = np.repeat(10_000_000_000 + np.arange(2000), 3)
    label = np.tile([1, 0, 0], 2000).astype(np.int8)
    df = pd.DataFrame({"s1_rid": s1, "cand_rid": 20_000_000_000 + np.arange(len(s1)),
                       "f_x": label + rng.normal(0, 0.3, len(s1)), "label": label})
    model = train(df, rounds=20)
    feats = df.drop(columns="label")
    full = predict(model, feats, cand_trim=0)
    p1 = np.mean([b.predict(feats[["f_x"]]) for b in model.stage1], axis=0)
    trimmed = predict(model, feats, cand_trim=0.5)
    assert len(full) == len(feats)
    assert len(trimmed) == int((p1 >= 0.5).sum()) < len(feats)
    assert set(trimmed["cand_rid"]) == set(feats.loc[p1 >= 0.5, "cand_rid"])


def test_stage1_reuse_reports_the_reused_model_on_the_same_pairs(monkeypatch, tmp_path):
    """BER_STAGE1_FROM keeps the saved stage-1 models and scores the old stage 2 on the same validation pairs."""
    from ber import config
    rng = np.random.default_rng(2)
    s1 = np.repeat(10_000_000_000 + np.arange(2000), 3)
    label = np.tile([1, 0, 0], 2000).astype(np.int8)
    df = pd.DataFrame({"s1_rid": s1, "cand_rid": 20_000_000_000 + np.arange(len(s1)),
                       "f_x": label + rng.normal(0, 0.3, len(s1)), "label": label})
    monkeypatch.setattr(config, "MODELS", tmp_path)
    first = train(df, rounds=20)
    first.save_model(str(tmp_path / "old" / "model.json"))
    monkeypatch.setenv("BER_STAGE1_FROM", "old")
    second = train(df, rounds=20)
    assert [b.model_to_string() for b in second.stage1] == [b.model_to_string() for b in first.stage1]
    old = second.reused_validation_scores
    assert old is not None and len(old) == len(second.validation_scores)
    # same pairs and context; only the calibration differs (saved full curve vs the cross-fit display curve)
    assert ((old["prob"] > 0.5) == (first.validation_scores["prob"] > 0.5)).mean() > 0.99


def test_sibling_evidence_uses_confident_same_source_copies():
    """A record sharing a confident same-source sibling's corrupted address scores high; others do not."""
    s1 = 10_000_000_001
    good, sib, other_src, bad = 20_000_000_001, 20_000_000_002, 30_000_000_003, 20_000_000_004
    feats = pd.DataFrame({"s1_rid": [s1] * 4, "cand_rid": [good, sib, other_src, bad]})
    p = np.array([0.3, 0.9, 0.9, 0.3], np.float32)
    norm = pd.DataFrame({"rid": [good, sib, other_src, bad],
                         "addr_norm": ["252 riverfront dr", "252 riverfront dr", "2520 riverfront dr", "9 elm st"],
                         "name_norm": ["jhcnn ray llc", "johnson ray llc", "johnson ray llc", "ray llc"],
                         "addr_numbers": ["252", "252", "2520", "9"]})
    ev = sibling_evidence(feats, p, norm)
    assert ev.loc[0, "f_ctx2_nums_same"] == 100 and ev.loc[0, "f_ctx2_addr_same"] == 100
    assert ev.loc[0, "f_ctx2_n_same"] == 1 and ev.loc[0, "f_ctx2_n_any"] == 2
    assert ev.loc[3, "f_ctx2_nums_any"] == 0 and ev.loc[3, "f_ctx2_addr_same"] < 50
    assert ev.loc[1, "f_ctx2_n_same"] == 0 and ev.loc[1, "f_ctx2_n_any"] == 1   # itself is not its own sibling


def test_blend_scores_averages_logits_on_matching_pairs():
    """Blending aligns pairs by id (any row order) and averages in logit space."""
    import pytest
    from ber.pipeline import blend_scores
    a = pd.DataFrame({"s1_rid": [1, 1], "cand_rid": [2, 3], "prob": [0.9, 0.2]})
    b = pd.DataFrame({"s1_rid": [1, 1], "cand_rid": [3, 2], "prob": [0.2, 0.5]})
    out = blend_scores([a, b])
    assert out["cand_rid"].tolist() == [2, 3]
    assert abs(out["prob"].iloc[0] - 0.75) < 1e-3 and abs(out["prob"].iloc[1] - 0.2) < 1e-3
    with pytest.raises(ValueError):
        blend_scores([a, b.iloc[:1]])
    w = blend_scores([a, b], [3, 1])["prob"].iloc[0]   # logit 0.75*logit(0.9) + 0.25*logit(0.5)
    assert abs(w - 1 / (1 + np.exp(-0.75 * np.log(9)))) < 1e-4


def test_also_stage2_scores_the_same_pairs(monkeypatch, tmp_path):
    """BER_ALSO_STAGE2 adds a second model's stage-2 probability for exactly the scored pairs."""
    from ber import config
    rng = np.random.default_rng(3)
    s1 = np.repeat(10_000_000_000 + np.arange(1500), 3)
    label = np.tile([1, 0, 0], 1500).astype(np.int8)
    df = pd.DataFrame({"s1_rid": s1, "cand_rid": 20_000_000_000 + np.arange(len(s1)),
                       "f_x": label + rng.normal(0, 0.3, len(s1)), "label": label})
    monkeypatch.setattr(config, "MODELS", tmp_path)
    m = train(df, rounds=20)
    m.save_model(str(tmp_path / "other" / "model.json"))
    monkeypatch.setenv("BER_ALSO_STAGE2", "other")
    out = predict(m, df.drop(columns="label"), cand_trim=0.2)
    assert "prob_also" in out and np.allclose(out["prob_also"], out["prob"], atol=1e-5)

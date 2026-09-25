"""The official metric and blocking diagnostics. Always score with these, never a home-made metric.

Per S1 entity: F0.5 = 1.25*TP / (k + 0.25*G), k = predicted count, G = true count;
an entity with k = 0 and G = 0 scores 1.0. The score is the mean over ALL S1 entities evaluated.
"""
import numpy as np
import pandas as pd


def _counts(pairs: pd.DataFrame, name: str) -> pd.Series:
    return pairs.groupby("s1_rid").size().rename(name)


def per_entity_f05(pred: pd.DataFrame, truth: pd.DataFrame, s1_rids: np.ndarray) -> pd.DataFrame:
    """F0.5 for every S1 rid in s1_rids. pred/truth are (s1_rid, cand_rid) pairs."""
    s1_rids = np.asarray(s1_rids)
    pred = pred[["s1_rid", "cand_rid"]].drop_duplicates()
    truth = truth[["s1_rid", "cand_rid"]].drop_duplicates()
    pred, truth = pred[pred["s1_rid"].isin(s1_rids)], truth[truth["s1_rid"].isin(s1_rids)]
    tp = _counts(pred.merge(truth, on=["s1_rid", "cand_rid"]), "tp")
    df = pd.DataFrame(index=pd.Index(s1_rids, name="s1_rid"))
    df = df.join(_counts(pred, "k")).join(_counts(truth, "g")).join(tp).fillna(0)
    denom = df["k"] + 0.25 * df["g"]
    df["f05"] = np.where(denom == 0, 1.0, 1.25 * df["tp"] / denom.where(denom > 0, 1))
    return df


def macro_f05(pred: pd.DataFrame, truth: pd.DataFrame, s1_rids: np.ndarray) -> float:
    """The leaderboard metric on the given S1 entities."""
    return float(per_entity_f05(pred, truth, s1_rids)["f05"].mean())


def report(pred: pd.DataFrame, truth: pd.DataFrame, s1: pd.DataFrame, test_mix=None) -> dict:
    """Macro F0.5 overall and per country. s1 needs rid, country for the evaluated S1 entities.

    test_mix: optional {country: share} to reweight per-country scores to the test set's mix,
    e.g. {"India": 0.47, "US": 0.38, "France": 0.15} (missing countries are dropped and renormalised).
    """
    df = per_entity_f05(pred, truth, s1["rid"].to_numpy())
    df["country"] = s1.set_index("rid").loc[df.index, "country"].astype(str).to_numpy()
    out = {"f05": float(df["f05"].mean()), "n": len(df)}
    by = df.groupby("country")["f05"].mean()
    out.update({f"f05_{c}": float(v) for c, v in by.items()})
    single = df["g"] == 0
    out["f05_singletons"] = float(df.loc[single, "f05"].mean()) if single.any() else float("nan")
    out["precision_micro"] = float(df["tp"].sum() / max(df["k"].sum(), 1))
    out["recall_micro"] = float(df["tp"].sum() / max(df["g"].sum(), 1))
    if test_mix:
        w = {c: s for c, s in test_mix.items() if c in by.index}
        out["f05_test_mix"] = float(sum(by[c] * s for c, s in w.items()) / sum(w.values()))
    return out


def blocking_report(cands: pd.DataFrame, truth: pd.DataFrame, s1_rids: np.ndarray) -> dict:
    """How good is the candidate set? The ceiling is the F0.5 of a perfect matcher on these candidates."""
    s1_rids = np.asarray(s1_rids)
    cands = cands[cands["s1_rid"].isin(s1_rids)][["s1_rid", "cand_rid"]].drop_duplicates()
    truth = truth[truth["s1_rid"].isin(s1_rids)][["s1_rid", "cand_rid"]].drop_duplicates()
    hit = cands.merge(truth, on=["s1_rid", "cand_rid"])
    per = per_entity_f05(hit, truth, s1_rids)          # predicting exactly the true pairs we found
    n_c = cands.groupby("s1_rid").size().reindex(s1_rids, fill_value=0)
    full = per["tp"] == per["g"]
    return {
        "pair_recall": len(hit) / max(len(truth), 1),
        "entities_fully_covered": float(full.mean()),
        "ceiling_f05": float(per["f05"].mean()),
        "cands_per_s1_mean": float(n_c.mean()),
        "cands_per_s1_p95": float(n_c.quantile(0.95)),
        "cands_per_s1_max": int(n_c.max()),
        "n_pairs": len(cands),
    }

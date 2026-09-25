"""Turn pair probabilities into the final match list per S1 entity (owner: Sidharth).

Methods (compare them on the validation fold, keep the best):
    threshold(scores, t)      keep pairs with prob >= t
    one_to_one(scores)        each S2/S3 record keeps only its best S1 (only if EDA confirms that
                              every S2/S3 record belongs to at most one S1 entity)
    expected_f05(scores)      per entity, pick the k that maximises EXPECTED F0.5 given the
                              probabilities (k = 0 means "predict empty"; this is what handles
                              singletons). Needs calibrated probabilities.
"""
import numpy as np
import pandas as pd

from . import config


def threshold(scores: pd.DataFrame, t: float) -> pd.DataFrame:
    """Pairs whose probability is at least t."""
    return scores[scores["prob"] >= t]


def one_to_one(scores: pd.DataFrame) -> pd.DataFrame:
    """For every candidate record keep only the S1 entity it scores highest with."""
    return scores.sort_values("prob", ascending=False, kind="stable").drop_duplicates("cand_rid")


def expected_f05(scores: pd.DataFrame, max_k: int = 16, n_samples: int = 256, min_prob: float = 0.005,
                 chunk: int = 10_000, seed: int = config.SEED) -> pd.DataFrame:
    """Per S1 entity, predict its top-k candidates by prob, with k chosen to maximise expected F0.5.

    Treats each candidate as an independent Bernoulli(prob) and estimates E[F0.5] for k = 0..max_k
    by Monte Carlo. For a fixed k, taking the k most probable candidates is optimal, so only k is searched.
    Entities with no candidate above min_prob are predicted empty.
    """
    s = scores[scores["prob"] >= min_prob].sort_values(["s1_rid", "prob"], ascending=[True, False])
    s = s.groupby("s1_rid", sort=False).head(max_k)
    if s.empty:
        return s
    codes, uniq = pd.factorize(s["s1_rid"])
    pos = s.groupby("s1_rid", sort=False).cumcount().to_numpy()
    P = np.zeros((len(uniq), max_k), dtype=np.float32)
    P[codes, pos] = s["prob"].to_numpy()

    rng = np.random.default_rng(seed)
    ks = np.arange(1, max_k + 1, dtype=np.float32)
    best_k = np.empty(len(uniq), dtype=np.int64)
    for i in range(0, len(uniq), chunk):
        p = P[i:i + chunk]
        lab = rng.random((len(p), n_samples, max_k), dtype=np.float32) < p[:, None, :]
        g = lab.sum(-1, dtype=np.int16)                                  # true matches per draw
        tp = np.cumsum(lab, axis=-1, dtype=np.int16)                      # TP if we predict top-k
        ef = (1.25 * tp / (ks + 0.25 * g[..., None])).mean(1)             # E[F] for k = 1..max_k
        ef0 = (g == 0).mean(1)                                            # E[F] for k = 0
        best_k[i:i + chunk] = np.concatenate([ef0[:, None], ef], 1).argmax(1)
    return s[pos < best_k[codes]]


def apply(scores: pd.DataFrame, spec: str) -> pd.DataFrame:
    """Apply a decision recipe such as 't:0.5', 'o2o+t:0.4', 'ef' or 'o2o+ef' (steps run left to right)."""
    s = scores
    for step in spec.split("+"):
        if step == "o2o":
            s = one_to_one(s)
        elif step == "ef":
            s = expected_f05(s)
        elif step.startswith("t:"):
            s = threshold(s, float(step[2:]))
        else:
            raise ValueError(f"unknown decision step {step!r}")
    return s

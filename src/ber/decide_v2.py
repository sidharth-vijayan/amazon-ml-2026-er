"""Validated variant of the expected-F0.5 decision rule.

Run EF on all scored pairs with a small probability shrinkage, then enforce the
one-S1-per-candidate constraint. Keeping the competing S1 pairs available to EF
preserves its per-S1 choice; uniqueness is applied to the resulting matches.
The default probability scale was selected on even S1 IDs in the full_v2 error
pack and evaluated once on odd S1 IDs. It is a small, pack-specific gain.
"""

import numpy as np
import pandas as pd

from . import config, decide


def apply_v2(scores: pd.DataFrame, *, prob_scale: float = 0.98,
             max_k: int = 16, n_samples: int = 256,
             min_prob: float = 0.005, seed: int = config.SEED) -> pd.DataFrame:
    """Return unique (s1_rid, cand_rid) matches after scaled expected F0.5.

    Inputs use the same pair-score contract as ``decide.apply``. The score
    adjustment changes the EF choice, not candidate generation or ranking.
    """
    if not np.isfinite(prob_scale) or prob_scale <= 0:
        raise ValueError("prob_scale must be a positive finite number")
    adjusted = scores[["s1_rid", "cand_rid", "prob"]].copy()
    adjusted["prob"] = np.clip(adjusted["prob"].to_numpy(np.float32) * prob_scale,
                               0.0, 1.0)
    picked = decide.expected_f05(adjusted, max_k=max_k, n_samples=n_samples,
                                 min_prob=min_prob, seed=seed)
    return decide.one_to_one(picked)[["s1_rid", "cand_rid"]].reset_index(drop=True)

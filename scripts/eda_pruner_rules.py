"""Compare stage-0 pruner selection rules on a labelled split's validation fold (recall vs candidates per S1).

Rule AND(k, m): keep pairs ranked <= k among their S1's candidates AND <= m among their S2/S3's candidates
(the current ber.pruner.select_candidates). Rule OR(k, m, k2): additionally keep an S2/S3 record's single best
S1 if that pair ranks <= k2 for the S1, so crowded S1 lists (many near-copy distractors) cannot push out a
record's clear best match.
Run: python scripts/eda_pruner_rules.py --split mid --tag stage0_v4
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from ber.evaluate import blocking_report
from ber.io_utils import load
from ber.pruner import cheap_features, model_path, score_pruner
from ber.split import is_val

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mid")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cands", default="", help="optional candidates parquet (default: {split}_candidates)")
    a = ap.parse_args()

    cands = pd.read_parquet(a.cands) if a.cands else load(a.split, "candidates")
    norm, truth = load(a.split, "norm"), load(a.split, "gt")
    booster = lgb.Booster(model_file=str(model_path(a.tag)))
    p = pd.Series(score_pruner(booster, cheap_features(cands, norm)))
    s_rank = p.groupby(cands["s1_rid"].to_numpy(), sort=False).rank(ascending=False, method="first").to_numpy()
    c_rank = p.groupby(cands["cand_rid"].to_numpy(), sort=False).rank(ascending=False, method="first").to_numpy()
    val = norm.loc[(norm["src"] == 1) & is_val(norm["rid"].to_numpy()), "rid"].to_numpy()
    base = blocking_report(cands, truth, val)
    print(f"no pruning: recall {base['pair_recall']:.5f}, cands/S1 {base['cands_per_s1_mean']:.2f}")
    rules = [("AND", 10, 3, 0), ("AND", 12, 3, 0), ("AND", 15, 4, 0),
             ("OR", 10, 3, 15), ("OR", 10, 3, 25), ("OR", 12, 3, 25), ("OR", 8, 2, 25)]
    for name, k, m, k2 in rules:
        keep = (s_rank <= k) & (c_rank <= m)
        if name == "OR":
            keep |= (c_rank <= 1) & (s_rank <= k2)
        r = blocking_report(cands[keep], truth, val)
        print(f"{name}(k={k}, m={m}{', k2=' + str(k2) if k2 else ''}): recall {r['pair_recall']:.5f} "
              f"(loss {base['pair_recall'] - r['pair_recall']:.5f}), cands/S1 {r['cands_per_s1_mean']:.2f}, "
              f"p95 {r['cands_per_s1_p95']:.0f}")

"""What do false matches look like? Prints records the model is most tempted to match wrongly.

A. 30 unmatched S2/S3 records (distractors) next to their highest-scored S1 candidate.
B. 30 singleton S1 entities (no true match) next to their highest-scored candidate.
Validation fold only. Both are sorted by model probability, highest first: the top rows are the errors that cost us.
Run after a train run: python scripts/eda_distractors.py --split dev --tag v0
"""
import argparse
import sys

import lightgbm as lgb
import pandas as pd

from ber import config
from ber.io_utils import load
from ber.model import predict
from ber.split import is_val


def show(pairs: pd.DataFrame, look: pd.DataFrame, title: str) -> None:
    """Print each (s1_rid, cand_rid, prob) row as two aligned record lines."""
    print("=" * 110 + f"\n{title}\n" + "=" * 110)
    for p in pairs.itertuples():
        print(f"prob {p.prob:.3f}")
        for rid in (p.s1_rid, p.cand_rid):
            x = look.loc[rid]
            print(f"  {x.entity_id:14} | {x.name_raw[:40]:40} | {x.addr_raw[:60]:60} | {x.country}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()

    booster = lgb.Booster(model_file=str(config.MODELS / f"lgbm_{a.tag}.txt"))
    feats = load(a.split, "features")
    scores = predict(booster, feats[is_val(feats["s1_rid"].to_numpy())])   # fold 0 only: out-of-sample probs
    gt = load(a.split, "gt")
    look = load(a.split, "records").set_index("rid")

    top_cand = scores.sort_values("prob", ascending=False).drop_duplicates("cand_rid")
    distractors = top_cand[~top_cand["cand_rid"].isin(gt["cand_rid"])]
    show(distractors.head(a.n), look, f"A. unmatched S2/S3 vs best S1 ({len(distractors):,} distractors scored)")

    top_s1 = scores.sort_values("prob", ascending=False).drop_duplicates("s1_rid")
    singles = top_s1[~top_s1["s1_rid"].isin(gt["s1_rid"])]
    show(singles.head(a.n), look, f"B. singleton S1 vs best candidate ({len(singles):,} singletons with candidates)")

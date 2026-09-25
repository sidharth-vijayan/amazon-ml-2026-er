"""Day-1 EDA checks on full train (run after `python -m ber.io_utils build --split train`).

1. Does every S2/S3 record belong to at most one S1 entity?  (decides whether one_to_one is safe)
2. Do matched records always carry the same country label?     (decides whether blocking may stay within country)
3. 12 real matched groups side by side.
Run: python scripts/eda_checks.py
"""
import pandas as pd

from ber.io_utils import load

rec, gt = load("train", "records"), load("train", "gt")
per_cand = gt.groupby("cand_rid").size()
print(f"true pairs {len(gt):,} | distinct S2/S3 in truth {len(per_cand):,} | "
      f"S2/S3 matched to >1 S1: {(per_cand > 1).sum():,}")

c = rec.set_index("rid")["country"].astype(str)
same = (c.loc[gt["s1_rid"]].to_numpy() == c.loc[gt["cand_rid"]].to_numpy())
print(f"matched pairs with the same country: {same.mean():.4%}")

look = rec.set_index("rid")
for s1 in gt["s1_rid"].drop_duplicates().sample(12, random_state=1):
    print("-" * 100)
    for rid in [s1, *gt.loc[gt["s1_rid"] == s1, "cand_rid"]]:
        x = look.loc[rid]
        print(f"{x.entity_id:14} | {x.name_raw[:45]:45} | {x.addr_raw[:70]:70} | {x.country}")

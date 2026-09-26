"""Unlabelled test diagnostics per country, from a predict run's saved test scores.

For each country: mean predicted matches per S1, share of S1 with none, probability histogram of the
accepted pairs; then prints the lowest-probability accepted pairs of one country so a human can judge
whether they are true matches or near-copy distractors (e.g. a shifted house number).
Run: python scripts/eda_test_country.py --tag full_v3 --country France --n 25
"""
import argparse
import sys

import numpy as np
import pandas as pd

from ber import config, decide
from ber.io_utils import load

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--recipe", default="o2o+ef")
    ap.add_argument("--country", default="France")
    ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()

    scores = pd.read_parquet(config.MODELS / a.tag / "test_scores.parquet")
    matches = decide.apply(scores, a.recipe)
    rec = load("test", "records", ["rid", "entity_id", "src", "country", "name_raw", "addr_raw"]).set_index("rid")
    cty = rec["country"].astype(str)
    s1 = rec.index[rec["src"] == 1]
    k = matches.groupby("s1_rid").size().reindex(s1, fill_value=0)
    k.index = cty.reindex(k.index).to_numpy()
    print("mean predicted matches per S1:", k.groupby(level=0).mean().round(3).to_dict())
    print("share of S1 with none:", (k == 0).groupby(level=0).mean().round(4).to_dict())
    acc = matches.merge(scores, on=["s1_rid", "cand_rid"], how="left", suffixes=("", "_s"))
    pcol = "prob" if "prob" in acc else "prob_s"
    acc["country"] = cty.reindex(acc["s1_rid"]).to_numpy()
    bins = pd.cut(acc[pcol], [0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0])
    print("accepted-pair probability mix by country:")
    print(pd.crosstab(acc["country"], bins, normalize="index").round(3))

    low = acc[acc["country"] == a.country].nsmallest(a.n, pcol)
    for s, c, p in zip(low["s1_rid"], low["cand_rid"], low[pcol]):
        x, y = rec.loc[s], rec.loc[c]
        print(f"prob {p:.3f}\n  S1 {x.name_raw[:40]:40} | {x.addr_raw[:60]}\n  {y.entity_id[:2]} {y.name_raw[:40]:40} | {y.addr_raw[:60]}")

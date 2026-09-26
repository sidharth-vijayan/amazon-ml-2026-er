"""Print the worst scored validation false positives and negatives by country.

Usage: python scripts/error_analysis.py --split dev --tag model_v2
Only pairs returned by blocking have a model probability; blocked-out true pairs
are counted by the separate blocking report, not ranked here.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from ber import config
from ber.io_utils import load
from ber.model import load_model, predict
from ber.split import is_val


def worst_errors(scores: pd.DataFrame, truth: pd.DataFrame, norm: pd.DataFrame,
                 count: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return highest-probability false pairs and lowest-probability true pairs."""
    val = scores.loc[is_val(scores["s1_rid"].to_numpy())].copy()
    hit = truth[["s1_rid", "cand_rid"]].assign(label=np.int8(1))
    val = val.merge(hit, on=["s1_rid", "cand_rid"], how="left")
    val["label"] = val["label"].fillna(0).astype(np.int8)
    rec = norm.set_index("rid")
    sids, cids = val["s1_rid"].to_numpy(), val["cand_rid"].to_numpy()
    for prefix, ids in (("s1", sids), ("cand", cids)):
        for source_col, target_col in (("name_raw", "name"), ("addr_raw", "address")):
            val[f"{prefix}_{target_col}"] = rec[source_col].reindex(ids).fillna("").to_numpy()
    val["country"] = rec["country"].reindex(sids).astype(str).to_numpy()
    cols = ["country", "s1_rid", "cand_rid", "prob", "s1_name", "cand_name",
            "s1_address", "cand_address"]
    fp = val.loc[val["label"] == 0].nlargest(count, "prob")[cols]
    fn = val.loc[val["label"] == 1].nsmallest(count, "prob")[cols]
    return fp, fn


def print_grouped(title: str, rows: pd.DataFrame) -> None:
    """Print selected error rows grouped by S1 country with visible raw text."""
    print(f"\n{title} ({len(rows)} scored pairs)")
    for country, group in rows.groupby("country", sort=True):
        print(f"\n{country} ({len(group)})")
        print(group.drop(columns="country").to_string(index=False, max_colwidth=80))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--count", type=int, default=40)
    args = parser.parse_args()
    norm, feats, truth = (load(args.split, stage) for stage in ("norm", "features", "gt"))
    model = load_model(str(config.MODELS / args.tag / "model.json"))
    scores = predict(model, feats, norm=norm)
    fp, fn = worst_errors(scores, truth, norm, args.count)
    print_grouped("Worst false positives", fp)
    print_grouped("Worst false negatives", fn)

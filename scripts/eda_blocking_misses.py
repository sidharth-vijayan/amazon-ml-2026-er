"""Why does blocking miss true pairs? Full-train validation fold, run after blocking.

For each true (S1, S2/S3) pair NOT in the candidates, check: would a v0 key have matched it (then the
top-k cap cut it), do the names/addresses look alike at all, and is it a special form (non-Latin script,
website/handle name, empty address). Run: python scripts/eda_blocking_misses.py --split train
"""
import argparse
import sys

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from ber.io_utils import load
from ber.split import is_val

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    a = ap.parse_args()

    cols = ["rid", "name_raw", "addr_raw", "name_norm", "name_core", "addr_norm", "addr_numbers", "script"]
    norm = load(a.split, "norm", cols).set_index("rid")
    gt = load(a.split, "gt")
    gt = gt[is_val(gt["s1_rid"].to_numpy())]
    cands = load(a.split, "candidates", ["s1_rid", "cand_rid"])
    cands = cands[is_val(cands["s1_rid"].to_numpy())]
    n_per_s1 = cands.groupby("s1_rid").size()
    m = gt.merge(cands.assign(hit=1), how="left", on=["s1_rid", "cand_rid"])
    miss = m[m["hit"].isna()][["s1_rid", "cand_rid"]].reset_index(drop=True)
    print(f"val true pairs {len(gt):,} | missed {len(miss):,} ({len(miss) / len(gt):.1%})")

    s, c = norm.loc[miss["s1_rid"]].reset_index(drop=True), norm.loc[miss["cand_rid"]].reset_index(drop=True)
    sw = lambda x: x.map(lambda v: " ".join(sorted(v.split())))
    ndig = s["addr_numbers"].str.replace(" ", "", regex=False).str.len()
    f = pd.DataFrame({
        "key_core": (sw(s["name_core"]) == sw(c["name_core"])) & (s["name_core"] != ""),
        "key_addr": (s["addr_numbers"] == c["addr_numbers"]) & (ndig >= 4),
        "share_word": [bool(set(w for w in x.split() if len(w) >= 3) & set(y.split()))
                       for x, y in zip(s["name_core"], c["name_core"])],
        "s1_at_cap": n_per_s1.reindex(miss["s1_rid"]).fillna(0).to_numpy() >= 50,
        "name_sim": process.cpdist(s["name_norm"].tolist(), c["name_norm"].tolist(), scorer=fuzz.token_set_ratio, workers=-1),
        "addr_sim": process.cpdist(s["addr_norm"].tolist(), c["addr_norm"].tolist(), scorer=fuzz.token_set_ratio, workers=-1),
        "num_nested": [bool(x.split()) and bool(y.split()) and (set(x.split()) <= set(y.split()) or set(y.split()) <= set(x.split()))
                       for x, y in zip(s["addr_numbers"], c["addr_numbers"])],
        "cand_nonlatin": c["script"].astype(str).str.lower().ne("latin").to_numpy(),
        "cand_web": c["name_raw"].str.contains(r"\.(?:com|in|net|org|co)\b|^@", case=False, regex=True).to_numpy(),
        "cand_addr_empty": c["addr_norm"].str.strip().eq("").to_numpy(),
    })
    print("\nshare of missed pairs with each property:")
    print(f.drop(columns=["name_sim", "addr_sim"]).mean().round(3).to_string())
    print(f"\nname_sim median {np.median(f.name_sim):.0f} | addr_sim median {np.median(f.addr_sim):.0f}")
    any_key = f.key_core | f.key_addr | f.share_word
    cat = np.select(
        [any_key & f.s1_at_cap, any_key, f.cand_nonlatin, f.cand_web, (f.addr_sim >= 80) | f.num_nested, f.name_sim >= 80],
        ["retrieved but cut by top-50 cap", "key match but dropped (max_block/max_df)", "non-Latin script name",
         "website/handle name", "address alike, name not", "name alike, no key"], "neither alike")
    print("\nmain reason (first rule that applies):")
    print(pd.Series(cat).value_counts(normalize=True).round(3).to_string())
    print("\nscript values of missed candidates:", c["script"].astype(str).value_counts().head(6).to_dict())
    for k in ["address alike, name not", "neither alike", "name alike, no key"]:
        print(f"\n--- examples: {k}")
        for i in np.flatnonzero(cat == k)[:6]:
            print(f"  {s.name_raw[i][:38]:38} | {s.addr_raw[i][:48]:48}\n  {c.name_raw[i][:38]:38} | {c.addr_raw[i][:48]:48}\n")

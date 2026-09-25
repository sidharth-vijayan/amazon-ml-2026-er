"""Pair features (v0 baseline; owner: Harshvardhan).

Contract: compute_features(cands, norm) -> DataFrame with s1_rid, cand_rid and feature columns
named f_*. Every f_* column is numeric (float32 or int8). No country one-hot: France is test-only,
so features must mean the same thing in any country.

CLI: python -m ber.features --split dev
"""
import argparse

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

from . import config
from .io_utils import load

_STR_COLS = ["name_norm", "name_core", "legal_form", "addr_norm", "addr_numbers", "postcode", "script"]


def _sim(a, b, scorer) -> np.ndarray:
    """Element-wise similarity of two equal-length string lists, 0-100, multithreaded."""
    return process.cpdist(a, b, scorer=scorer, workers=-1).astype(np.float32)


def _block(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Features for aligned rows a[i] (S1) and b[i] (candidate)."""
    f = {}
    for col in ["name_norm", "name_core"]:
        x, y = a[col].tolist(), b[col].tolist()
        f[f"f_{col}_tset"] = _sim(x, y, fuzz.token_set_ratio)
        f[f"f_{col}_tsort"] = _sim(x, y, fuzz.token_sort_ratio)
        f[f"f_{col}_ratio"] = _sim(x, y, fuzz.ratio)
        f[f"f_{col}_partial"] = _sim(x, y, fuzz.partial_ratio)
        f[f"f_{col}_jw"] = _sim(x, y, JaroWinkler.normalized_similarity) * 100
    x, y = a["addr_norm"].tolist(), b["addr_norm"].tolist()
    f["f_addr_tset"] = _sim(x, y, fuzz.token_set_ratio)
    f["f_addr_tsort"] = _sim(x, y, fuzz.token_sort_ratio)
    f["f_addr_partial"] = _sim(x, y, fuzz.partial_ratio)
    f["f_num_tset"] = _sim(a["addr_numbers"].tolist(), b["addr_numbers"].tolist(), fuzz.token_set_ratio)

    av, bv = a.to_dict("series"), b.to_dict("series")
    def both(col):
        return (av[col].to_numpy() != "") & (bv[col].to_numpy() != "")
    def same(col):
        return av[col].to_numpy() == bv[col].to_numpy()
    f["f_legal_same"] = (both("legal_form") & same("legal_form")).astype(np.int8)
    f["f_legal_conflict"] = (both("legal_form") & ~same("legal_form")).astype(np.int8)
    f["f_post_same"] = (both("postcode") & same("postcode")).astype(np.int8)
    f["f_post_conflict"] = (both("postcode") & ~same("postcode")).astype(np.int8)
    f["f_num_same"] = (both("addr_numbers") & same("addr_numbers")).astype(np.int8)
    f["f_addr_missing"] = ((av["addr_norm"].to_numpy() == "") | (bv["addr_norm"].to_numpy() == "")).astype(np.int8)
    f["f_script_diff"] = (~same("script")).astype(np.int8)
    la, lb = av["name_norm"].str.len().to_numpy(), bv["name_norm"].str.len().to_numpy()
    f["f_name_len_ratio"] = (np.minimum(la, lb) / np.maximum(np.maximum(la, lb), 1)).astype(np.float32)
    return f


def compute_features(cands: pd.DataFrame, norm: pd.DataFrame, step: int = 1_000_000) -> pd.DataFrame:
    """Features for every candidate pair, computed in chunks to bound memory."""
    look = norm.set_index("rid")[_STR_COLS]
    out = []
    for i in range(0, len(cands), step):
        c = cands.iloc[i:i + step]
        a, b = look.loc[c["s1_rid"]], look.loc[c["cand_rid"]]
        out.append(pd.DataFrame(_block(a, b), index=c.index))
    f = pd.concat(out) if out else pd.DataFrame(index=cands.index)
    base = cands[["s1_rid", "cand_rid"]].copy()
    base["f_cand_src"] = (cands["cand_rid"] // config.RID_BASE).astype(np.int8)
    for p in [c for c in cands.columns if c.startswith("p_")]:
        base[f"f_{p}"] = cands[p].astype(np.int8)
    base["f_block_score"] = cands["block_score"].astype(np.float32)
    g = cands.groupby("s1_rid")["block_score"]
    base["f_block_rank"] = g.rank(ascending=False, method="first").astype(np.float32)
    base["f_n_cands"] = g.transform("size").astype(np.float32)
    base["f_block_gap"] = (g.transform("max") - cands["block_score"]).astype(np.float32)
    return pd.concat([base, f], axis=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    feats = compute_features(load(a.split, "candidates"), load(a.split, "norm"))
    feats.to_parquet(config.interim(a.split, "features"), index=False)
    print(f"{a.split}_features: {feats.shape}")

"""Country independent, chunked pair features. CLI: python -m ber.features --split dev."""
import argparse
import math
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

from . import config
from .io_utils import load

WEB = re.compile(r"(?:^@|\bwww\.|\.[a-z]{2,}(?:\b|/))", re.I)


def _get(look, col, ids):
    """Retrieve optional string values for record IDs."""
    return (look[col].reindex(ids).fillna("").astype(str).to_numpy() if col in look
            else np.full(len(ids), "", dtype=object))


def _sim(a, b, scorer, scale=1):
    """Calculate aligned RapidFuzz scores, treating missing text as no evidence."""
    v = process.cpdist(a.tolist(), b.tolist(), scorer=scorer,
                       workers=-1, dtype=np.float32) * scale
    v[(a == "") | (b == "")] = 0
    return v.astype(np.float32, copy=False)


def _status(a, b):
    """Encode missing, conflict and same as -1, 0 and 1."""
    return np.where((a == "") | (b == ""), -1, np.where(a == b, 1, 0)).astype(np.int8)


def _idf(norm, col=None):
    """Count each S1 name word once per record to get split-level IDF."""
    col = col or ("name_core" if "name_core" in norm else "name_norm")
    if col not in norm:
        return {}
    names = norm.loc[norm["src"] == 1, col].fillna("").astype(str)
    counts = Counter(w for name in names for w in set(name.split()))
    return {w: math.log1p((len(names) + 1) / (n + 1)) for w, n in counts.items()}


def _rarity(names, idf):
    """Mean S1 inverse-document-frequency of each record's distinct name words."""
    return np.fromiter((sum(idf.get(w, 0.0) for w in set(name.split())) /
                        max(len(set(name.split())), 1) for name in names),
                       dtype=np.float32, count=len(names))


def _sets(a, b, idf, prefix):
    """Compute set overlap for aligned strings within one bounded chunk."""
    n = len(a)
    x = [set(v.split()) for v in a]
    y = [set(v.split()) for v in b]
    jac = np.zeros(n, np.float32)
    cand_share = np.zeros(n, np.float32)
    s1_share = np.zeros(n, np.float32)
    weighted = np.zeros(n, np.float32)
    common_n = np.zeros(n, np.float32)
    longest = np.zeros(n, np.float32)
    exact = np.zeros(n, np.int8)
    nested = np.zeros(n, np.int8)
    min_diff = np.full(n, -1, np.float32)
    for i, (left, right) in enumerate(zip(x, y)):
        if not left or not right:
            continue
        both = left & right
        union = left | right
        jac[i] = len(both) / len(union)
        cand_share[i] = len(both) / len(right)
        s1_share[i] = len(both) / len(left)
        common_n[i] = len(both)
        longest[i] = max(map(len, both), default=0)
        if prefix == "num":
            exact[i] = left == right
            nested[i] = left <= right or right <= left
            if left != right:
                left_diff, right_diff = left - right, right - left
                left_pool = left_diff if left_diff else left
                right_pool = right_diff if right_diff else right
                min_diff[i] = min(abs(int(u) - int(v)) for u in left_pool
                                  for v in right_pool)
        if idf:
            denom = sum(idf.get(w, 1.0) for w in union)
            weighted[i] = sum(idf.get(w, 1.0) for w in both) / denom if denom else 0
    if prefix == "word":
        first = np.fromiter((bool(u and v and u.split()[0] == v.split()[0])
                             for u, v in zip(a, b)), dtype=np.int8, count=n)
        return {"f_word_jaccard": jac, "f_cand_words_in_s1": cand_share,
                "f_s1_words_in_cand": s1_share, "f_word_idf_overlap": weighted,
                "f_first_word_equal": first}
    return {"f_num_jaccard": jac, "f_num_shared": common_n,
            "f_num_s1_share": s1_share, "f_num_longest": longest,
            "f_num_exact": exact, "f_num_nested": nested,
            "f_num_min_diff": min_diff}


def _first_token_only(a, b):
    """Flag names with different first tokens and identical nonempty remaining tokens."""
    return np.fromiter((len(x.split()) >= 2 and len(y.split()) >= 2
                        and x.split()[0] != y.split()[0]
                        and x.split()[1:] == y.split()[1:]
                        for x, y in zip(a, b)), dtype=np.int8, count=len(a))


def _one_token_small_edit(a, b):
    """Flag equal-length token lists differing in one token by 1 or 2 edits."""
    def close(x, y):
        left, right = x.split(), y.split()
        if len(left) != len(right) or not left:
            return False
        differing = [(u, v) for u, v in zip(left, right) if u != v]
        return len(differing) == 1 and 1 <= Levenshtein.distance(
            differing[0][0], differing[0][1], score_cutoff=2) <= 2

    return np.fromiter((close(x, y) for x, y in zip(a, b)),
                       dtype=np.int8, count=len(a))


def _chunk(look, sids, cids, idf, phon_idf=None, with_name_rarity=False):
    """Calculate all available text features for one aligned pair chunk."""
    out = {}
    for col in ("name_norm", "name_core", "name_compact", "name_phon"):   # name_phon: script-independent key
        if col not in look:
            continue
        a, b = _get(look, col, sids), _get(look, col, cids)
        aa = _get(look, "name_alt", sids) if "name_alt" in look else None
        bb = _get(look, "name_alt", cids) if "name_alt" in look else None
        for suffix, scorer, scale in (
            ("ratio", fuzz.ratio, 1), ("tset", fuzz.token_set_ratio, 1),
            ("tsort", fuzz.token_sort_ratio, 1), ("partial", fuzz.partial_ratio, 1),
            ("jw", JaroWinkler.normalized_similarity, 100),
            ("lev", Levenshtein.normalized_similarity, 100),
        ):
            val = _sim(a, b, scorer, scale)
            if aa is not None:
                np.maximum(val, _sim(aa, b, scorer, scale), out=val)
                np.maximum(val, _sim(a, bb, scorer, scale), out=val)
                np.maximum(val, _sim(aa, bb, scorer, scale), out=val)
            out[f"f_{col}_{suffix}"] = val
    name_col = "name_core" if "name_core" in look else "name_norm"
    if name_col in look:
        a, b = _get(look, name_col, sids), _get(look, name_col, cids)
        out.update(_sets(a, b, idf, "word"))
        la = np.fromiter(map(len, a), dtype=np.float32, count=len(a))
        lb = np.fromiter(map(len, b), dtype=np.float32, count=len(b))
        out["f_name_len_ratio"] = np.minimum(la, lb) / np.maximum(np.maximum(la, lb), 1)
        out["f_name_word_count_diff"] = np.fromiter(
            (abs(len(x.split()) - len(y.split())) for x, y in zip(a, b)),
            dtype=np.float32, count=len(a))
        out["f_name_first_token_only_diff"] = _first_token_only(a, b)
        out["f_name_one_token_edit_1_2"] = _one_token_small_edit(a, b)
        if with_name_rarity:
            out["f_s1_name_rarity"] = _rarity(a, idf)
            out["f_s1_name_chars"] = la
            out["f_cand_name_chars"] = lb
    if with_name_rarity and "name_phon" in look:
        a, b = _get(look, "name_phon", sids), _get(look, "name_phon", cids)
        out["f_phon_exact"] = ((a != "") & (b != "") & (a == b)).astype(np.int8)
        out["f_s1_phon_rarity"] = _rarity(a, phon_idf or {})
    if "legal_form" in look:
        out["f_legal_status"] = _status(_get(look, "legal_form", sids),
                                         _get(look, "legal_form", cids))
    web_col = "name_raw" if "name_raw" in look else "name_norm"
    if web_col in look:
        a, b = _get(look, web_col, sids), _get(look, web_col, cids)
        out["f_is_web"] = (pd.Series(a).str.contains(WEB).to_numpy() |
                           pd.Series(b).str.contains(WEB).to_numpy()).astype(np.int8)
    if "script" in look:
        a, b = _get(look, "script", sids), _get(look, "script", cids)
        out["f_script_diff"] = ((a != "") & (b != "") & (a != b)).astype(np.int8)
    for col in ("addr_norm", "addr_street"):
        if col not in look:
            continue
        a, b = _get(look, col, sids), _get(look, col, cids)
        for suffix, scorer in (("tset", fuzz.token_set_ratio),
                               ("tsort", fuzz.token_sort_ratio),
                               ("partial", fuzz.partial_ratio)):
            out[f"f_{col}_{suffix}"] = _sim(a, b, scorer)
    if "addr_numbers" in look:
        out.update(_sets(_get(look, "addr_numbers", sids),
                         _get(look, "addr_numbers", cids), {}, "num"))
    for col in ("postcode", "state"):
        if col in look:
            out[f"f_{col}_status"] = _status(_get(look, col, sids), _get(look, col, cids))
    if "places" in look:
        a, b = _get(look, "places", sids), _get(look, "places", cids)
        out["f_places_jaccard"] = _sets(a, b, {}, "places")["f_num_jaccard"]
    if "addr_norm" in look:
        out["f_s1_addr_empty"] = (_get(look, "addr_norm", sids) == "").astype(np.int8)
        out["f_cand_addr_empty"] = (_get(look, "addr_norm", cids) == "").astype(np.int8)
    return out


def compute_features(cands: pd.DataFrame, norm: pd.DataFrame,
                     step: int = 50_000,
                     with_name_rarity: bool | None = None,
                     with_addr_context: bool | None = None) -> pd.DataFrame:
    """Build numeric pair and blocking features in preallocated chunked arrays.

    BER_FEATURE_NAME_RARITY enables the optional name-rarity experiment from
    the unchanged pipeline CLI.
    """
    if with_name_rarity is None:
        with_name_rarity = os.environ.get("BER_FEATURE_NAME_RARITY", "0") == "1"
    if with_addr_context is None:
        with_addr_context = os.environ.get("BER_FEATURE_ADDR_CONTEXT", "0") == "1"
    lookup_cols = [col for col in ("name_norm", "name_core", "name_compact", "name_phon",
                   "name_alt", "name_raw", "legal_form", "script", "addr_norm",
                   "addr_street", "addr_numbers", "postcode", "state", "places")
                   if col in norm]
    look = norm.set_index("rid")[lookup_cols]
    if not look.index.is_unique:
        raise ValueError("norm contains duplicate rid values")
    idf = _idf(norm)
    phon_idf = _idf(norm, "name_phon") if with_name_rarity else None
    s1_pop = (norm.loc[norm["src"] == 1, "name_core"].value_counts()
              if "name_core" in norm else None)
    addr_pop = (norm.loc[norm["src"] != 1, "addr_norm"].value_counts()
                if "addr_norm" in norm else None)
    s1_addr_pop = (norm.loc[(norm["src"] == 1) & norm["addr_norm"].ne(""),
                            "addr_norm"].value_counts()
                   if with_addr_context and "addr_norm" in norm else None)
    if cands.empty:
        return cands[["s1_rid", "cand_rid"]].copy()
    buffers = {"s1_rid": cands["s1_rid"].to_numpy(np.int64, copy=False),
               "cand_rid": cands["cand_rid"].to_numpy(np.int64, copy=False)}
    for start in range(0, len(cands), step):
        c = cands.iloc[start:start + step]
        sids = c["s1_rid"].to_numpy(np.int64)
        cids = c["cand_rid"].to_numpy(np.int64)
        part = _chunk(look, sids, cids, idf, phon_idf, with_name_rarity)
        if s1_pop is not None:
            part["f_s1_name_popularity"] = pd.Series(_get(look, "name_core", sids)).map(s1_pop).fillna(0).to_numpy(np.float32)
        if addr_pop is not None:
            part["f_cand_addr_popularity"] = pd.Series(_get(look, "addr_norm", cids)).map(addr_pop).fillna(0).to_numpy(np.float32)
        if s1_addr_pop is not None:
            part["f_s1_addr_s1_count"] = pd.Series(_get(look, "addr_norm", sids)).map(s1_addr_pop).fillna(0).to_numpy(np.float32)
            part["f_cand_addr_s1_count"] = pd.Series(_get(look, "addr_norm", cids)).map(s1_addr_pop).fillna(0).to_numpy(np.float32)
        part["f_cand_src"] = (cids // config.RID_BASE).astype(np.int8)
        for col in (p for p in c if p.startswith("p_")):
            part[f"f_{col}"] = c[col].to_numpy(np.int8)
        if "block_score" in c:
            part["f_block_score"] = c["block_score"].to_numpy(np.float32)
        for key, value in part.items():
            if key not in buffers:
                buffers[key] = np.empty(len(cands), dtype=value.dtype)
        end = start + len(c)
        for key, value in part.items():
            buffers[key][start:end] = value
    result = pd.DataFrame(buffers, copy=False)
    if "block_score" in cands:
        grouped = result.groupby("s1_rid", sort=False)["f_block_score"]
        result["f_block_rank"] = grouped.rank(ascending=False, method="first").to_numpy(np.float32)
        result["f_n_cands"] = grouped.transform("size").to_numpy(np.float32)
        result["f_block_gap"] = (grouped.transform("max") - result["f_block_score"]).to_numpy(np.float32)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    features = compute_features(load(args.split, "candidates"), load(args.split, "norm"))
    features.to_parquet(config.interim(args.split, "features"), index=False)
    seconds = time.perf_counter() - started
    print(f"{args.split}_features: {features.shape}, {seconds:.1f}s, "
          f"{seconds * 1_000_000 / max(len(features), 1):.1f}s/million pairs")

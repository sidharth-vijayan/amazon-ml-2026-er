"""Candidate generation (v0 baseline; owner: Shubham).

Contract: generate_candidates(norm) -> DataFrame with one row per (s1_rid, cand_rid) and columns
    s1_rid, cand_rid      int64
    p_<pass>              int8 0/1, one column per blocking pass that proposed the pair
    block_score           float, higher = more likely; used to cap candidates per S1
This table IS candidate_pairs.tsv: the model scores exactly these pairs, nothing else.

v0 passes (all within the same country label):
    p_core   identical name_core after sorting its words (handles word-order shuffles)
    p_tok    shares one of the S1 name's two rarest words (df <= max_df on the S2/S3 side)
    p_addr   identical set of address numbers with at least 4 digits in total (catches trade names)
Additional address passes:
    p_addr_word  shared address number and long word (partial or reordered address)
    p_addr_words shared pair of long address words (missing or changed number)

CLI: python -m ber.blocking --split dev
"""
import argparse
import os
import time
from itertools import combinations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from . import config
from .io_utils import load

PASSES = ["p_core", "p_tok", "p_addr", "p_addr_word", "p_addr_words"]


def _sorted_words(s: pd.Series) -> pd.Series:
    return s.map(lambda x: " ".join(sorted(x.split())))


def _tokens(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (rid, distinct word of name_core with >= 3 characters)."""
    t = df[["rid", "country", "name_core"]].assign(tok=df["name_core"].str.split()).explode("tok")
    t = t[t["tok"].notna() & (t["tok"].str.len() >= 3)]
    return t.drop_duplicates(["rid", "tok"])[["rid", "country", "tok"]]


def _address_keys(df: pd.DataFrame, with_number: bool, step: int = 100_000) -> pd.DataFrame:
    """Make bounded address anchors from long words, optionally paired with numbers."""
    parts = []
    for start in range(0, len(df), step):
        part = df.iloc[start:start + step]
        keys = []
        for rid, nums, addr in zip(part["rid"], part["addr_numbers"], part["addr_norm"]):
            words = sorted({w for w in addr.split() if len(w) >= 4 and w.isalpha()},
                           key=lambda x: (-len(x), x))[:4]
            anchors = ((num, word) for num in sorted(set(nums.split()),
                       key=lambda x: (-len(x), x))[:2] for word in words) if with_number else combinations(words, 2)
            keys.extend((int(rid), hash(anchor) & 0x7fff_ffff_ffff_ffff)
                        for anchor in anchors)
        if keys:
            parts.append(pd.DataFrame(keys, columns=["rid", "key"]).drop_duplicates())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["rid", "key"])


def _address_join(s1: pd.DataFrame, oth: pd.DataFrame, with_number: bool,
                  max_block: int) -> pd.DataFrame:
    """Join one address-anchor pass while discarding over-common candidate keys."""
    sa = _address_keys(s1, with_number)
    oa = _address_keys(oth, with_number)
    anchor_size = oa.groupby("key", sort=False).size()
    oa = oa.loc[oa["key"].isin(anchor_size.index[anchor_size <= max_block])]
    joined = sa.merge(oa, on="key", suffixes=("_s1", "_c"))
    return joined[["rid_s1", "rid_c"]].set_axis(
        ["s1_rid", "cand_rid"], axis=1).drop_duplicates()


def _key_join(s1: pd.DataFrame, oth: pd.DataFrame, key: str, max_block: int) -> pd.DataFrame:
    """Pairs of S1 x S2/S3 rows sharing `key`, skipping keys shared by more than max_block S2/S3 rows."""
    o = oth[oth[key] != ""]
    size = o.groupby(key).size()
    o = o[o[key].isin(size.index[size <= max_block])]
    m = s1[s1[key] != ""][["rid", key]].merge(o[["rid", key]], on=key, suffixes=("_s1", "_c"))
    return pd.DataFrame({"s1_rid": m["rid_s1"].to_numpy(), "cand_rid": m["rid_c"].to_numpy()})


def generate_candidates(norm: pd.DataFrame, **kw) -> pd.DataFrame:
    """Candidates for every S1 record. Runs one country label at a time to keep peak memory low
    (records never match across country labels). BER_PRUNER_TAG enables learned stage 0."""
    pruner_tag = kw.pop("pruner_tag", None) or os.environ.get("BER_PRUNER_TAG", "")
    cols = ["rid", "src", "country", "name_norm", "name_core", "addr_norm", "addr_numbers"]
    country = norm["country"].astype(str)
    parts = [_generate_country(norm.loc[country == c, cols], **kw) for c in sorted(country.unique())]
    candidates = (pd.concat(parts, ignore_index=True) if parts else
                  pd.DataFrame(columns=["s1_rid", "cand_rid", *PASSES, "block_score"]))
    if pruner_tag:
        from .pruner import cheap_features, model_path, score_pruner, select_candidates
        import lightgbm as lgb

        started = time.perf_counter()
        booster = lgb.Booster(model_file=str(model_path(pruner_tag)))
        features = cheap_features(candidates, norm)
        scores = score_pruner(booster, features)
        before = len(candidates)
        candidates = select_candidates(candidates, scores,
                                       int(os.environ.get("BER_PRUNER_K", "10")),
                                       int(os.environ.get("BER_PRUNER_M", "3")))
        seconds = time.perf_counter() - started
        print(f"stage-0 prune: {before:,} -> {len(candidates):,} pairs in {seconds:.1f}s, "
              f"{seconds * 1_000_000 / max(before, 1):.2f}s/million")
    return candidates


def _generate_country(df: pd.DataFrame, max_block: int = 200, max_df: int = 50,
                      top_k: int = 25, step: int = 1_000_000) -> pd.DataFrame:
    """Union of all passes for one country, scored with a cheap string similarity, capped at top_k per S1."""
    df = df.copy()
    df["country"] = df["country"].astype(str)
    df["k_core"] = np.where(df["name_core"] != "", df["country"] + "|" + _sorted_words(df["name_core"]), "")
    ndig = df["addr_numbers"].str.replace(" ", "", regex=False).str.len()
    df["k_addr"] = np.where(ndig >= 4, df["country"] + "|" + df["addr_numbers"], "")
    s1, oth = df[df["src"] == 1], df[df["src"] > 1]

    passes = {"p_core": _key_join(s1, oth, "k_core", max_block),
              "p_addr": _key_join(s1, oth, "k_addr", max_block)}

    passes["p_addr_word"] = _address_join(s1, oth, True, max_block)
    passes["p_addr_words"] = _address_join(s1, oth, False, max_block)

    ot = _tokens(oth)
    dfreq = ot.groupby(["country", "tok"]).size().rename("df")
    ot = ot.join(dfreq, on=["country", "tok"])
    ot = ot[ot["df"] <= max_df]
    st = _tokens(s1).join(dfreq, on=["country", "tok"])
    st = st[st["df"].notna()].sort_values(["rid", "df"]).groupby("rid").head(2)
    passes["p_tok"] = st.merge(ot, on=["country", "tok"], suffixes=("_s1", "_c"))[["rid_s1", "rid_c"]] \
        .set_axis(["s1_rid", "cand_rid"], axis=1)

    allp = pd.concat([p.assign(**{name: np.int8(1)}) for name, p in passes.items()], ignore_index=True)
    allp = allp.groupby(["s1_rid", "cand_rid"], as_index=False)[PASSES].max().fillna(0)
    allp[PASSES] = allp[PASSES].astype(np.int8)

    look = df.set_index("rid")[["name_norm", "addr_norm"]]     # only what scoring needs
    del ot, st, passes
    scores = []
    for i in range(0, len(allp), step):
        part = allp.iloc[i:i + step]
        a, b = look.loc[part["s1_rid"]], look.loc[part["cand_rid"]]
        name = process.cpdist(a["name_norm"].tolist(), b["name_norm"].tolist(), scorer=fuzz.token_set_ratio, workers=-1)
        addr = process.cpdist(a["addr_norm"].tolist(), b["addr_norm"].tolist(), scorer=fuzz.token_set_ratio, workers=-1)
        scores.append(0.6 * name + 0.4 * addr)
    allp["block_score"] = np.concatenate(scores) if scores else np.array([], dtype=float)
    allp = allp.sort_values(["s1_rid", "block_score"], ascending=[True, False])
    return allp.groupby("s1_rid").head(top_k).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    a = ap.parse_args()
    c = generate_candidates(load(a.split, "norm"))
    c.to_parquet(config.interim(a.split, "candidates"), index=False)
    print(f"{a.split}_candidates: {len(c):,} pairs")
    if a.split in ("dev", "train"):
        from .evaluate import blocking_report
        s1 = load(a.split, "records", ["rid", "src"])
        print(blocking_report(c, load(a.split, "gt"), s1.loc[s1["src"] == 1, "rid"].to_numpy()))

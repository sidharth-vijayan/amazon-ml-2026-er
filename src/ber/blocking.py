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
    p_name_num   shared name word + address number (common name words made rare by the number)
S2/S3-side key tables are built once per country; S1 is processed in chunks to bound memory.

CLI: python -m ber.blocking --split dev
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from . import config
from .io_utils import load

PASSES = ["p_core", "p_tok", "p_addr", "p_addr_word", "p_addr_words", "p_name_num"]


def _sorted_words(s: pd.Series) -> pd.Series:
    return s.map(lambda x: " ".join(sorted(x.split())))


def _tokens(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (rid, distinct word of name_core with >= 3 characters)."""
    t = df[["rid", "country", "name_core"]].assign(tok=df["name_core"].str.split()).explode("tok")
    t = t[t["tok"].notna() & (t["tok"].str.len() >= 3)]
    return t.drop_duplicates(["rid", "tok"])[["rid", "country", "tok"]]


def _anchor_keys(df: pd.DataFrame, mode: str, step: int = 100_000) -> pd.DataFrame:
    """Hashed (rid, key) anchors that stay rare even when their parts are common words.

    mode "num_word":  one of the 2 longest address numbers x one of the 4 longest address words
    mode "word_pair": a pair of the 4 longest address words (address with a missing or changed number)
    mode "name_num":  a name_core word (>= 3 chars) x one of the 2 longest address numbers
                      (a common name word such as "services" becomes rare once tied to a house number)
    Keys are only compared within one process run, so Python's per-process string hash is fine here.
    """
    parts = []
    for start in range(0, len(df), step):
        part = df.iloc[start:start + step]
        keys = []
        for rid, nums, addr, name in zip(part["rid"], part["addr_numbers"], part["addr_norm"], part["name_core"]):
            top_nums = sorted(set(nums.split()), key=lambda x: (-len(x), x))[:2]
            if mode == "name_num":
                anchors = ((w, n) for w in {w for w in name.split() if len(w) >= 3} for n in top_nums)
            else:
                words = sorted({w for w in addr.split() if len(w) >= 4 and w.isalpha()},
                               key=lambda x: (-len(x), x))[:4]
                anchors = ((n, w) for n in top_nums for w in words) if mode == "num_word" else combinations(words, 2)
            keys.extend((int(rid), hash(a) & 0x7fff_ffff_ffff_ffff) for a in anchors)
        if keys:
            parts.append(pd.DataFrame(keys, columns=["rid", "key"]).drop_duplicates())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"rid": [], "key": []}, dtype=np.int64)


def _col_keys(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """(rid, key) rows from a precomputed string key column, dropping empty keys."""
    k = df[["rid", col]].rename(columns={col: "key"})
    return k[k["key"] != ""]


def _rare(keys: pd.DataFrame, max_block: int) -> pd.DataFrame:
    """Drop keys shared by more than max_block S2/S3 records (they would add many useless pairs)."""
    size = keys.groupby("key", sort=False).size()
    return keys[keys["key"].isin(size.index[size <= max_block])]


def _join(s1_keys: pd.DataFrame, oth_keys: pd.DataFrame) -> pd.DataFrame:
    """All (s1_rid, cand_rid) pairs sharing a key."""
    m = s1_keys.merge(oth_keys, on="key", suffixes=("_s1", "_c"))
    return pd.DataFrame({"s1_rid": m["rid_s1"].to_numpy(), "cand_rid": m["rid_c"].to_numpy()}).drop_duplicates()


def generate_candidates(norm: pd.DataFrame, **kw) -> pd.DataFrame:
    """Candidates for every S1 record. Runs one country label at a time to keep peak memory low
    (records never match across country labels)."""
    cols = ["rid", "src", "country", "name_norm", "name_core", "addr_norm", "addr_numbers"]
    country = norm["country"].astype(str)
    parts = [_generate_country(norm.loc[country == c, cols], **kw) for c in sorted(country.unique())]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["s1_rid", "cand_rid", *PASSES, "block_score"])


def _generate_country(df: pd.DataFrame, max_block: int = 200, max_df: int = 50,
                      top_k: int = 25, step: int = 1_000_000, s1_chunk: int = 200_000) -> pd.DataFrame:
    """Union of all passes for one country, scored with a cheap string similarity, capped at top_k per S1.

    The S2/S3-side key tables are built once; S1 records are then processed s1_chunk at a time
    (join, score, cap), so peak memory is one chunk's uncapped pairs rather than the whole country's.
    """
    df = df.copy()
    df["country"] = df["country"].astype(str)
    df["k_core"] = np.where(df["name_core"] != "", df["country"] + "|" + _sorted_words(df["name_core"]), "")
    ndig = df["addr_numbers"].str.replace(" ", "", regex=False).str.len()
    df["k_addr"] = np.where(ndig >= 4, df["country"] + "|" + df["addr_numbers"], "")
    s1, oth = df[df["src"] == 1], df[df["src"] > 1]

    key_fns = {"p_core": lambda d: _col_keys(d, "k_core"),
               "p_addr": lambda d: _col_keys(d, "k_addr"),
               "p_addr_word": lambda d: _anchor_keys(d, "num_word"),
               "p_addr_words": lambda d: _anchor_keys(d, "word_pair"),
               "p_name_num": lambda d: _anchor_keys(d, "name_num")}
    oth_keys = {p: _rare(fn(oth), max_block) for p, fn in key_fns.items()}
    ot = _tokens(oth)
    dfreq = ot.groupby(["country", "tok"]).size().rename("df")
    ot = ot.join(dfreq, on=["country", "tok"])
    ot = ot[ot["df"] <= max_df]
    look = df.set_index("rid")[["name_norm", "addr_norm"]]     # only what scoring needs

    out = []
    for c0 in range(0, len(s1), s1_chunk):
        chunk = s1.iloc[c0:c0 + s1_chunk]
        passes = {p: _join(fn(chunk), oth_keys[p]) for p, fn in key_fns.items()}
        st = _tokens(chunk).join(dfreq, on=["country", "tok"])
        st = st[st["df"].notna()].sort_values(["rid", "df"]).groupby("rid").head(2)
        passes["p_tok"] = st.merge(ot, on=["country", "tok"], suffixes=("_s1", "_c"))[["rid_s1", "rid_c"]]             .set_axis(["s1_rid", "cand_rid"], axis=1)
        out.append(_score_and_cap(passes, look, top_k, step))
        del passes, st
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["s1_rid", "cand_rid", *PASSES, "block_score"])


def _score_and_cap(passes: dict, look: pd.DataFrame, top_k: int, step: int) -> pd.DataFrame:
    """Union the pass pairs, score each with 0.6 * name + 0.4 * address token_set_ratio, keep top_k per S1."""
    allp = pd.concat([p.assign(**{name: np.int8(1)}) for name, p in passes.items()], ignore_index=True)
    allp = allp.groupby(["s1_rid", "cand_rid"], as_index=False)[PASSES].max().fillna(0)
    allp[PASSES] = allp[PASSES].astype(np.int8)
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
    if config.interim(a.split, "gt").exists():          # any labelled split: dev, mid, train
        from .evaluate import blocking_report
        s1 = load(a.split, "records", ["rid", "src"])
        print(blocking_report(c, load(a.split, "gt"), s1.loc[s1["src"] == 1, "rid"].to_numpy()))

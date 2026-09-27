"""Candidate generation (blocking v3; owners: Shubham, Harshvardhan, Sidharth).

Contract: generate_candidates(norm) -> DataFrame with one row per (s1_rid, cand_rid) and columns
    s1_rid, cand_rid      int64
    p_<pass>              int8 0/1, one column per blocking pass that proposed the pair
    block_score           float, higher = more likely; used to cap candidates per S1
This table IS candidate_pairs.tsv: the model scores exactly these pairs, nothing else.

Passes (all within the same country label; every key pass drops keys shared by > max_block S2/S3 records):
    p_core       identical name_core after sorting its words (word-order shuffles)
    p_tok        shares one of the S1 name's two rarest words (df <= max_df on the S2/S3 side)
    p_addr       identical set of address numbers with at least 4 digits in total
    p_compact    identical name_core with spaces removed (website / handle forms)
    p_addr_word  shared address number + long address word (partial or reordered address)
    p_addr_words shared pair of long address words (missing or changed number, invented trade names)
    p_addr_tfidf reverse search: each S2/S3 address keeps its 3 nearest S1 addresses by character 3-gram
                 TF-IDF cosine, ignoring patterns in > 1% of S1 addresses (they dominate the cost)
    p_phon       identical phonetic name key after sorting its words (ber.translit: catches Indian-script
                 names such as "बेस्ट इंफोटेक" = "Best Infotech")
    p_name_tfidf reverse search on the phonetic name without spaces (typos, glued website names,
                 records with empty addresses): each S2/S3 keeps its 3 nearest S1 names
Address anchors use each record's rarest address words (document frequency >= 2), not its longest ones,
so common region/state words ("Nouvelle-Aquitaine", "Maharashtra") no longer crowd out street names.
Scaling: key passes are hash joins (linear); the TF-IDF search is one sparse top-k product per country.
S2/S3-side tables are built once per country and S1 is processed in chunks, so memory stays bounded.
The union is scored with a cheap string similarity and capped at top_k candidates per S1.

Mid-pack (1/3 of train, real density) union recall before the cap, US: 0.972 (v0: 0.746).
CLI: python -m ber.blocking --split dev
"""
import argparse
import json
import os
import time
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn

from . import config
from .io_utils import load

PASSES = ["p_core", "p_tok", "p_addr", "p_compact", "p_addr_word", "p_addr_words", "p_addr_tfidf",
          "p_phon", "p_name_tfidf"]


def _sorted_words(s: pd.Series) -> pd.Series:
    """Sort a name's words so word-order permutations share one key."""
    return s.map(lambda x: " ".join(sorted(x.split())))


def _tokens(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (rid, distinct word of name_core with >= 3 characters)."""
    t = df[["rid", "country", "name_core"]].assign(tok=df["name_core"].str.split()).explode("tok")
    t = t[t["tok"].notna() & (t["tok"].str.len() >= 3)]
    return t.drop_duplicates(["rid", "tok"])[["rid", "country", "tok"]]


def _anchor_keys(df: pd.DataFrame, mode: str, step: int = 100_000, word_df: dict | None = None) -> pd.DataFrame:
    """Hashed (rid, key) address anchors that stay rare even when their parts are common words.

    Words are the record's 4 rarest address words by word_df (words seen only once cannot link anything
    and are skipped); without word_df, its 4 longest words.
    mode "num_word":  one of the 2 longest address numbers x one of the 4 chosen address words
    mode "word_pair": a pair of the 4 longest address words (address with a missing or changed number)
    Keys are only compared within one process run, so Python's per-process string hash is fine here.
    """
    parts = []
    for start in range(0, len(df), step):
        part = df.iloc[start:start + step]
        keys = []
        for rid, nums, addr in zip(part["rid"], part["addr_numbers"], part["addr_norm"]):
            cands = {w for w in addr.split() if len(w) >= 4 and w.isalpha()}
            if word_df is None:
                words = sorted(cands, key=lambda x: (-len(x), x))[:4]
            else:
                words = sorted((w for w in cands if word_df.get(w, 0) >= 2),
                               key=lambda x: (word_df[x], -len(x), x))[:4]
            if mode == "num_word":
                top_nums = sorted(set(nums.split()), key=lambda x: (-len(x), x))[:2]
                anchors = ((n, w) for n in top_nums for w in words)
            else:
                anchors = combinations(words, 2)
            keys.extend((int(rid), hash(a) & 0x7fff_ffff_ffff_ffff) for a in anchors)
        if keys:
            parts.append(pd.DataFrame(keys, columns=["rid", "key"]).drop_duplicates())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"rid": [], "key": []}, dtype=np.int64)


def _sparse_topk(ts: pd.Series, to: pd.Series, s1_rids: np.ndarray, oth_rids: np.ndarray, analyzer: str,
                 max_df: float, top_k: int, query_chunk: int = 1_000_000) -> pd.DataFrame:
    """Each non-empty query text (S2/S3) keeps its top_k base texts (S1) by character 3-gram TF-IDF cosine.

    Patterns found in more than max_df of the base texts are ignored; they dominate the product's cost.
    """
    empty = pd.DataFrame({"s1_rid": [], "cand_rid": []}, dtype=np.int64)
    ks, ko = (ts != "").to_numpy(), (to != "").to_numpy()
    if not ks.any() or not ko.any():
        return empty
    try:
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=(3, 3), min_df=2, max_df=max_df,
                              dtype=np.float32).fit(ts[ks])
    except ValueError:                      # tiny corpus: no pattern survives min_df / max_df
        return empty
    base_t = vec.transform(ts[ks]).T.tocsr()
    s1_rids, oth_rids, to = s1_rids[ks], oth_rids[ko], to[ko]
    out = []
    for q0 in range(0, len(to), query_chunk):
        prod = sp_matmul_topn(vec.transform(to.iloc[q0:q0 + query_chunk]), base_t, top_n=top_k,
                              threshold=0.0, n_threads=os.cpu_count() or 1).tocsr()
        qi = np.repeat(np.arange(prod.shape[0]), np.diff(prod.indptr))
        out.append(pd.DataFrame({"s1_rid": s1_rids[prod.indices], "cand_rid": oth_rids[q0:q0 + query_chunk][qi]}))
    return pd.concat(out, ignore_index=True)


def _name_tfidf_pairs(s1: pd.DataFrame, oth: pd.DataFrame, max_df: float = 0.01, top_k: int = 3) -> pd.DataFrame:
    """Reverse search on phonetic names with spaces removed (glued website names, typos, empty addresses)."""
    return _sparse_topk(s1["phon_c"], oth["phon_c"], s1["rid"].to_numpy(), oth["rid"].to_numpy(),
                        "char", max_df, top_k)


def _addr_tfidf_pairs(s1: pd.DataFrame, oth: pd.DataFrame, max_df: float = 0.01, top_k: int = 3,
                      query_chunk: int = 1_000_000) -> pd.DataFrame:
    """Reverse search: each S2/S3 address keeps its top_k S1 addresses by character 3-gram TF-IDF cosine.

    Patterns found in more than max_df of S1 addresses (" st", "rd ", state names) are ignored: they carry
    little signal and dominate the sparse product's cost (on the mid pack, max_df 0.01 cut the US search
    from ~30 min to ~100 s while the union recall of all passes stayed at 0.97).
    """
    text = lambda d: (d["addr_norm"].str.strip() + " " + d["addr_numbers"].str.strip()).str.strip()
    return _sparse_topk(text(s1), text(oth), s1["rid"].to_numpy(), oth["rid"].to_numpy(), "char_wb",
                        max_df, top_k, query_chunk)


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
    return pd.DataFrame({"s1_rid": m["rid_s1"].to_numpy(), "cand_rid": m["rid_c"].to_numpy()})   # union dedups


def generate_candidates(norm: pd.DataFrame, **kw) -> pd.DataFrame:
    """Candidates for every S1 record. Runs one country label at a time to keep peak memory low
    (records never match across country labels).

    Stage 0 (optional, Harshvardhan's ber.pruner): with BER_PRUNER_TAG set, a tiny LightGBM on cheap
    blocking signals keeps pairs in both the S1's top BER_PRUNER_K (10) and the candidate's top
    BER_PRUNER_M (3). On the mid pack this cut 22.7 -> 7.0 candidates per S1 for 0.0008 recall.
    With BER_PRUNER_INLINE=1 the pruner already scores each S1 chunk inside blocking, so the per-S1
    cap (top_k, by the cheap block_score) can be large (e.g. 100) without holding every pair in
    memory: each chunk keeps its S1s' top BER_PRUNER_INLINE_KEEP (15) pairs by pruner score, and the
    final top-k / top-m selection runs on those. The cheap cap caused ~90% of the remaining misses.
    """
    pruner_tag = kw.pop("pruner_tag", None) or os.environ.get("BER_PRUNER_TAG", "")
    # BER_BLOCK_KW, e.g. {"top_k": 40, "tfidf_top_k": 5}, overrides _generate_country defaults (recall vs size)
    kw = {**json.loads(os.environ.get("BER_BLOCK_KW", "{}")), **kw}
    cols = ["rid", "src", "country", "name_norm", "name_core", "addr_norm", "addr_numbers"]
    norm = norm.assign(script=norm["script"].astype(str)) if "script" in norm else norm.assign(script="")
    cols.append("script")
    norm = norm if "name_phon" in norm else norm.assign(name_phon="")
    cols.append("name_phon")
    country = norm["country"].astype(str)
    booster = None
    if pruner_tag:
        import lightgbm as lgb

        from .pruner import cheap_features, model_path, score_pruner, select_candidates
        booster = lgb.Booster(model_file=str(model_path(pruner_tag)))
    inline = booster is not None and os.environ.get("BER_PRUNER_INLINE", "") == "1"
    if inline:
        kw["prune"] = (booster, int(os.environ.get("BER_PRUNER_INLINE_KEEP", "15")))
    parts = [_generate_country(norm.loc[country == c, cols], **kw) for c in sorted(country.unique())]
    candidates = (pd.concat(parts, ignore_index=True) if parts else
                  pd.DataFrame(columns=["s1_rid", "cand_rid", *PASSES, "block_score"]))
    if pruner_tag:
        started = time.perf_counter()
        scores = (candidates.pop("prune_score").to_numpy() if inline and "prune_score" in candidates
                  else score_pruner(booster, cheap_features(candidates, norm)))
        before = len(candidates)
        pre = os.environ.get("BER_PRESELECT_OUT", "")
        if pre:   # pairs before the top-k / top-m cut, so the cut can be re-chosen without re-blocking
            candidates.assign(prune_score=np.asarray(scores, np.float32)).to_parquet(pre, index=False)
        candidates = select_candidates(candidates, scores, int(os.environ.get("BER_PRUNER_K", "10")),
                                       int(os.environ.get("BER_PRUNER_M", "3")))
        seconds = time.perf_counter() - started
        print(f"stage-0 prune: {before:,} -> {len(candidates):,} pairs in {seconds:.1f}s")
    return candidates


def _generate_country(df: pd.DataFrame, max_block: int = 200, max_df: int = 50, top_k: int = 25,
                      step: int = 1_000_000, s1_chunk: int = 50_000, tfidf_max_df: float = 0.01,
                      tfidf_top_k: int = 3, name_tfidf_max_df: float = 0.01, name_tfidf_top_k: int = 3,
                      prune: tuple | None = None) -> pd.DataFrame:
    """Union of all passes for one country, scored with a cheap string similarity, capped at top_k per S1.

    The S2/S3-side key tables and the TF-IDF search run once; S1 records are then processed s1_chunk at a
    time (join, score, cap), so peak memory is one chunk's uncapped pairs rather than the whole country's.
    """
    df = df.copy()
    df["country"] = df["country"].astype(str)
    df["k_core"] = np.where(df["name_core"] != "", df["country"] + "|" + _sorted_words(df["name_core"]), "")
    compact = df["name_core"].str.replace(r"\s+", "", regex=True)
    df["k_compact"] = np.where(compact.str.len() >= 4, df["country"] + "|" + compact, "")
    ndig = df["addr_numbers"].str.replace(" ", "", regex=False).str.len()
    df["k_addr"] = np.where(ndig >= 4, df["country"] + "|" + df["addr_numbers"], "")
    df["phon_c"] = df["name_phon"].str.replace(" ", "", regex=False)
    df["k_phon"] = np.where(df["phon_c"].str.len() >= 4, df["country"] + "|" + _sorted_words(df["name_phon"]), "")
    word_df = Counter()
    for addr in df["addr_norm"]:
        word_df.update({w for w in addr.split() if len(w) >= 4 and w.isalpha()})
    s1, oth = df[df["src"] == 1], df[df["src"] > 1]

    key_fns = {"p_core": lambda d: _col_keys(d, "k_core"),
               "p_addr": lambda d: _col_keys(d, "k_addr"),
               "p_compact": lambda d: _col_keys(d, "k_compact"),
               "p_phon": lambda d: _col_keys(d, "k_phon"),
               "p_addr_word": lambda d: _anchor_keys(d, "num_word", word_df=word_df),
               "p_addr_words": lambda d: _anchor_keys(d, "word_pair", word_df=word_df)}
    oth_keys = {p: _rare(fn(oth), max_block) for p, fn in key_fns.items()}
    ot = _tokens(oth)
    dfreq = ot.groupby(["country", "tok"]).size().rename("df")
    ot = ot.join(dfreq, on=["country", "tok"])
    ot = ot[ot["df"] <= max_df]
    tfidf = _addr_tfidf_pairs(s1, oth, tfidf_max_df, tfidf_top_k)
    name_tfidf = _name_tfidf_pairs(s1, oth, name_tfidf_max_df, name_tfidf_top_k)
    look = df.set_index("rid")[["name_norm", "addr_norm", "script", "phon_c"]]     # only what scoring needs

    out = []
    for c0 in range(0, len(s1), s1_chunk):
        chunk = s1.iloc[c0:c0 + s1_chunk]
        passes = {p: _join(fn(chunk), oth_keys[p]) for p, fn in key_fns.items()}
        st = _tokens(chunk).join(dfreq, on=["country", "tok"])
        st = st[st["df"].notna()].sort_values(["rid", "df"]).groupby("rid").head(2)
        passes["p_tok"] = (st.merge(ot, on=["country", "tok"], suffixes=("_s1", "_c"))[["rid_s1", "rid_c"]]
                           .set_axis(["s1_rid", "cand_rid"], axis=1))
        passes["p_addr_tfidf"] = tfidf[tfidf["s1_rid"].isin(chunk["rid"])]
        passes["p_name_tfidf"] = name_tfidf[name_tfidf["s1_rid"].isin(chunk["rid"])]
        part = _score_and_cap(passes, look, top_k, step)
        if prune is not None:                          # stage-0 pruner inside the chunk loop
            part = _prune_chunk(part, df, *prune)
        out.append(part)
        del passes, st
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["s1_rid", "cand_rid", *PASSES, "block_score"])


def _prune_chunk(part: pd.DataFrame, df: pd.DataFrame, booster, keep: int) -> pd.DataFrame:
    """Score one chunk's capped pairs with the stage-0 pruner and keep each S1's best `keep` pairs.

    The pruner score is kept in a prune_score column for the final top-k / top-m selection.
    """
    from .pruner import cheap_features, score_pruner
    if part.empty:
        return part.assign(prune_score=np.float32([]))
    rids = np.union1d(part["s1_rid"].to_numpy(), part["cand_rid"].to_numpy())
    sub = df[df["rid"].isin(rids)]
    score = score_pruner(booster, cheap_features(part, sub))
    part = part.assign(prune_score=score)
    rank = part.groupby("s1_rid", sort=False)["prune_score"].rank(ascending=False, method="first")
    return part[rank.to_numpy() <= keep].reset_index(drop=True)


def _score_and_cap(passes: dict, look: pd.DataFrame, top_k: int, step: int) -> pd.DataFrame:
    """Union the pass pairs, score each with 0.6 * name + 0.4 * address token_set_ratio, keep top_k per S1.

    The name similarity is the better of token_set_ratio on name_norm and ratio on the phonetic key. When
    the two names are written in different scripts (e.g. Devanagari vs Latin) the raw similarity is
    meaningless, so the pair is ranked by max(address, 0.6 * phonetic + 0.4 * address); otherwise true
    matches with identical addresses fall below Latin look-alikes and the top_k cap drops them.
    """
    allp = pd.concat([p.assign(**{name: np.int8(1)}) for name, p in passes.items()], ignore_index=True)
    allp = allp.groupby(["s1_rid", "cand_rid"], as_index=False)[PASSES].max().fillna(0)
    allp[PASSES] = allp[PASSES].astype(np.int8)
    scores = []
    for i in range(0, len(allp), step):
        part = allp.iloc[i:i + step]
        a, b = look.loc[part["s1_rid"]], look.loc[part["cand_rid"]]
        name = process.cpdist(a["name_norm"].tolist(), b["name_norm"].tolist(), scorer=fuzz.token_set_ratio, workers=-1)
        addr = process.cpdist(a["addr_norm"].tolist(), b["addr_norm"].tolist(), scorer=fuzz.token_set_ratio, workers=-1)
        pa, pb = a["phon_c"].tolist(), b["phon_c"].tolist()
        phon = process.cpdist(pa, pb, scorer=fuzz.ratio, workers=-1)
        phon[(np.array(pa) == "") | (np.array(pb) == "")] = 0
        cross_script = a["script"].to_numpy() != b["script"].to_numpy()
        scores.append(np.where(cross_script, np.maximum(addr, 0.6 * phon + 0.4 * addr),
                               0.6 * np.maximum(name, phon) + 0.4 * addr))
    allp["block_score"] = np.concatenate(scores) if scores else np.array([], dtype=float)
    allp = allp.sort_values(["s1_rid", "block_score"], ascending=[True, False])
    return allp.groupby("s1_rid").head(top_k).reset_index(drop=True)


def two_hop_names(cands: pd.DataFrame, norm: pd.DataFrame, n_anchor: int = 5, max_group: int = 20) -> pd.DataFrame:
    """Add empty-address records whose exact normalised name equals that of a same-source record already
    among the S1's top n_anchor candidates (by block_score); new pairs are flagged p_two_hop_name.

    Inside one source the records of a business are near-copies of one corrupted name ("Eidson Insight
    L.L.C." twice in S2 while S1 says "LLC"), and the address is dropped per record. The cheap score counts a
    missing address as 0, so such records lose their S1 slot to records that share the S1's address; the
    exact name twin of a record that did get a slot brings them back. Names shared by more than max_group
    records of one source and country are skipped as too generic.
    """
    out = cands if "p_two_hop_name" in cands else cands.assign(p_two_hop_name=np.int8(0))
    oth = norm[(norm["src"].to_numpy() > 1) & (norm["name_norm"].astype(str).to_numpy() != "")]
    key = (oth["country"].astype(str).to_numpy() + "|" + oth["src"].astype(str).to_numpy() + "|"
           + oth["name_norm"].astype(str).to_numpy())
    g = pd.DataFrame({"rid": oth["rid"].to_numpy(np.int64), "key": key,
                      "empty": oth["addr_norm"].astype(str).to_numpy() == ""})
    size = g.groupby("key")["rid"].transform("size").to_numpy()
    g = g[(size > 1) & (size <= max_group)]
    top = cands.sort_values(["s1_rid", "block_score"], ascending=[True, False]).groupby("s1_rid").head(n_anchor)
    anchors = (top[["s1_rid", "cand_rid"]].merge(g[["rid", "key"]], left_on="cand_rid", right_on="rid")
               [["s1_rid", "key"]].drop_duplicates())
    new = (anchors.merge(g.loc[g["empty"].to_numpy(), ["rid", "key"]], on="key")[["s1_rid", "rid"]]
           .rename(columns={"rid": "cand_rid"}).drop_duplicates())
    new = new.merge(cands[["s1_rid", "cand_rid"]].assign(have=True), on=["s1_rid", "cand_rid"], how="left")
    new = new[new["have"].isna()].drop(columns="have").reset_index(drop=True)
    print(f"two-hop names: {len(anchors):,} anchor keys -> {len(new):,} new pairs")
    if new.empty:
        return out
    rids = np.union1d(new["s1_rid"].to_numpy(), new["cand_rid"].to_numpy())
    look = norm[norm["rid"].isin(rids)].set_index("rid")
    a, b = look.loc[new["s1_rid"]], look.loc[new["cand_rid"]]
    name = process.cpdist(a["name_norm"].astype(str).tolist(), b["name_norm"].astype(str).tolist(),
                          scorer=fuzz.token_set_ratio, workers=-1)
    pa = a["name_phon"].astype(str).str.replace(" ", "", regex=False).tolist()
    pb = b["name_phon"].astype(str).str.replace(" ", "", regex=False).tolist()
    phon = process.cpdist(pa, pb, scorer=fuzz.ratio, workers=-1)
    phon[(np.array(pa) == "") | (np.array(pb) == "")] = 0
    cross = a["script"].astype(str).to_numpy() != b["script"].astype(str).to_numpy()
    new["block_score"] = np.where(cross, 0.6 * phon, 0.6 * np.maximum(name, phon)).astype(out["block_score"].dtype)
    for col in out.columns:
        if col not in new:
            new[col] = np.int8(1) if col == "p_two_hop_name" else np.int8(0)
    new = new[out.columns].astype(out.dtypes.to_dict())
    return pd.concat([out, new], ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--reselect", nargs=3, metavar=("PRESELECT", "K", "M"),
                    help="re-cut saved BER_PRESELECT_OUT pairs (comma-separated files, e.g. one per country) "
                         "to top-K per S1 / top-M per record, without re-blocking")
    ap.add_argument("--country", help="block one country label only; records never match across countries, so "
                                      "per-country runs on different machines give the same pairs as one run. "
                                      "Writes {split}_candidates_<country> and {split}_candidates_pre_<country>")
    ap.add_argument("--two-hop-names", action="store_true",
                    help="add empty-address exact-name twins of same-source candidates to the cached candidates")
    a = ap.parse_args()
    if a.two_hop_names:
        c = two_hop_names(load(a.split, "candidates"), load(a.split, "norm"))
    elif a.reselect:
        from .pruner import select_candidates
        pre = pd.concat([pd.read_parquet(f) for f in a.reselect[0].split(",")], ignore_index=True)
        c = select_candidates(pre, pre.pop("prune_score").to_numpy(), int(a.reselect[1]), int(a.reselect[2]))
    else:
        norm = load(a.split, "norm")
        if a.country:
            norm = norm[norm["country"].astype(str) == a.country]
            os.environ.setdefault("BER_PRESELECT_OUT", str(config.interim(a.split, f"candidates_pre_{a.country}")))
        c = generate_candidates(norm)
    c.to_parquet(config.interim(a.split, "candidates" + (f"_{a.country}" if a.country else "")), index=False)
    print(f"{a.split}_candidates: {len(c):,} pairs")
    if config.interim(a.split, "gt").exists():          # any labelled split: dev, mid, train
        from .evaluate import blocking_report
        s1 = load(a.split, "records", ["rid", "src"])
        print(blocking_report(c, load(a.split, "gt"), s1.loc[s1["src"] == 1, "rid"].to_numpy()))

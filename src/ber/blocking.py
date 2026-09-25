"""Candidate generation / blocking for Amazon ML Challenge 2026.

Owner: Shubham.

The public contract is intentionally compatible with the v0 implementation:
    generate_candidates(norm) -> DataFrame

Returned columns:
    s1_rid, cand_rid
    p_<pass>  int8 flags
    block_score  float32

The candidate table contains exactly the pairs that downstream features/model code
will score.  All matching is country-scoped.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .io_utils import load


PASSES = [
    "p_core",
    "p_tok",
    "p_addr",
    "p_name_tfidf",
    "p_compact",
    "p_addr_tfidf",
    "p_emb",
]

_LAST_PROFILE: dict = {}


def _now() -> float:
    """Return a monotonic timestamp for stage timing."""
    return time.perf_counter()


def _rss_bytes() -> int:
    """Return current process RSS in bytes; return 0 if psutil is unavailable."""
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return 0


def _as_text(series: pd.Series) -> pd.Series:
    """Convert a pandas Series to strings while turning missing values into empty strings."""
    return series.fillna("").astype(str)


def _ensure_norm_columns(norm: pd.DataFrame) -> pd.DataFrame:
    """Return a compact normalized frame with optional v1 columns filled by safe fallbacks."""
    required = ["rid", "src", "country"]
    missing = [c for c in required if c not in norm.columns]
    if missing:
        raise KeyError(f"normalize output is missing required columns: {missing}")

    df = norm.copy()
    df["rid"] = df["rid"].astype(np.int64)
    df["src"] = pd.to_numeric(df["src"], errors="raise").astype(np.int8)
    df["country"] = _as_text(df["country"])

    for col in ("name_core", "name_norm", "addr_norm", "addr_numbers"):
        if col not in df.columns:
            df[col] = ""
        df[col] = _as_text(df[col])

    if "name_compact" not in df.columns:
        df["name_compact"] = (
            df["name_core"]
            .str.replace(r"\s+", "", regex=True)
            .astype(str)
        )
    else:
        df["name_compact"] = _as_text(df["name_compact"])

    if "addr_street" not in df.columns:
        df["addr_street"] = df["addr_norm"]
    else:
        df["addr_street"] = _as_text(df["addr_street"])

    return df


def _sorted_words(s: pd.Series) -> pd.Series:
    """Sort name_core words so word-order permutations share the same blocking key."""
    return s.map(lambda x: " ".join(sorted(x.split())) if x else "")


def _tokens(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per record and distinct name_core word of at least three characters."""
    t = (
        df[["rid", "country", "name_core"]]
        .assign(tok=df["name_core"].str.split())
        .explode("tok")
    )
    t = t[t["tok"].notna() & (t["tok"].str.len() >= 3)]
    return t.drop_duplicates(["rid", "tok"])[["rid", "country", "tok"]]


def _key_join(
    s1: pd.DataFrame,
    oth: pd.DataFrame,
    key: str,
    max_block: int,
) -> pd.DataFrame:
    """Generate S1/candidate pairs sharing key, suppressing oversized candidate blocks."""
    o = oth[oth[key] != ""]
    if o.empty:
        return pd.DataFrame(columns=["s1_rid", "cand_rid"], dtype=np.int64)

    size = o.groupby(key, sort=False).size()
    allowed = size.index[size <= int(max_block)]
    o = o[o[key].isin(allowed)]
    s = s1[s1[key] != ""][["rid", key]]
    if o.empty or s.empty:
        return pd.DataFrame(columns=["s1_rid", "cand_rid"], dtype=np.int64)

    m = s.merge(
        o[["rid", key]],
        on=key,
        how="inner",
        suffixes=("_s1", "_c"),
    )
    return pd.DataFrame(
        {
            "s1_rid": m["rid_s1"].to_numpy(dtype=np.int64, copy=False),
            "cand_rid": m["rid_c"].to_numpy(dtype=np.int64, copy=False),
        }
    )


def _address_key(series: pd.Series, country: pd.Series) -> pd.Series:
    """Build the v0 address-number key for values containing at least four digits."""
    cleaned = _as_text(series).str.strip()
    n_digits = cleaned.str.replace(r"\D", "", regex=True).str.len()
    return np.where(
        n_digits >= 4,
        country.astype(str) + "|" + cleaned,
        "",
    )


def _tag_pairs(pairs: pd.DataFrame, flag: str, score_col: str | None = None) -> pd.DataFrame:
    """Attach a blocking-pass flag and optional internal similarity score."""
    out = pairs[["s1_rid", "cand_rid"]].copy()
    out[flag] = np.int8(1)
    if score_col and score_col in pairs.columns:
        out["_score"] = pairs[score_col].astype(np.float32)
    elif score_col:
        out["_score"] = np.float32(0.0)
    return out


def _empty_pairs() -> pd.DataFrame:
    """Return an empty internal pair table."""
    return pd.DataFrame(
        {
            "s1_rid": pd.Series(dtype=np.int64),
            "cand_rid": pd.Series(dtype=np.int64),
        }
    )


def _union_passes(
    passes: dict[str, pd.DataFrame],
    *,
    pair_score_cols: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Union pass outputs into one row per pair while preserving one flag per pass."""
    pair_score_cols = pair_score_cols or {}
    pieces: list[pd.DataFrame] = []

    for name in PASSES:
        p = passes.get(name)
        if p is None or p.empty:
            continue
        q = p[["s1_rid", "cand_rid"]].drop_duplicates().copy()
        q[name] = np.int8(1)
        if name in pair_score_cols and pair_score_cols[name] in p.columns:
            score_col = pair_score_cols[name]
            q[f"_{name}_score"] = (
                p.drop_duplicates(["s1_rid", "cand_rid"])
                .set_index(["s1_rid", "cand_rid"])[score_col]
                .reindex(pd.MultiIndex.from_frame(q[["s1_rid", "cand_rid"]]))
                .to_numpy()
                .astype(np.float32, copy=False)
            )
        pieces.append(q)

    if not pieces:
        return pd.DataFrame(
            {
                "s1_rid": pd.Series(dtype=np.int64),
                "cand_rid": pd.Series(dtype=np.int64),
                **{p: pd.Series(dtype=np.int8) for p in PASSES},
            }
        )

    allp = pd.concat(pieces, ignore_index=True, sort=False)
    flag_cols = [p for p in PASSES if p in allp.columns]
    score_cols = [c for c in allp.columns if c.startswith("_") and c.endswith("_score")]

    agg: dict[str, str] = {c: "max" for c in flag_cols + score_cols}
    allp = allp.groupby(["s1_rid", "cand_rid"], as_index=False, sort=False).agg(agg)

    for p in PASSES:
        if p not in allp.columns:
            allp[p] = np.int8(0)
        else:
            allp[p] = allp[p].fillna(0).astype(np.int8)

    for c in score_cols:
        allp[c] = allp[c].fillna(0).astype(np.float32)

    return allp


def _sparse_topk_rows(
    query,
    base,
    base_rids: np.ndarray,
    query_rids: np.ndarray,
    top_k: int,
    *,
    query_chunk: int = 4096,
) -> pd.DataFrame:
    """Find top-k sparse cosine matches for each query row.

    If sparse_dot_topn is installed it is used for efficient sparse top-k multiplication.
    Otherwise, a chunked SciPy sparse multiplication fallback is used.
    """
    if top_k <= 0 or query.shape[0] == 0 or base.shape[0] == 0:
        return _empty_pairs().assign(_cos=np.float32([]))

    base_t = base.T.tocsc()
    rows_s1: list[np.ndarray] = []
    rows_c: list[np.ndarray] = []
    rows_score: list[np.ndarray] = []

    # Prefer sparse_dot_topn where available.  The package is optional in order to keep
    # this module installable with the existing requirements; the fallback follows the
    # brief's SciPy chunking approach.
    sparse_topn = None
    try:
        from sparse_dot_topn import sp_matmul_topn as sparse_topn
    except Exception:
        try:
            from sparse_dot_topn.api import sp_matmul_topn as sparse_topn
        except Exception:
            sparse_topn = None

    if sparse_topn is not None:
        try:
            prod = sparse_topn(
                query.tocsr(),
                base_t,
                top_n=int(top_k),
                threshold=0.0,
                sort=True,
                n_threads=max(1, os.cpu_count() or 1),
            ).tocsr()
            for i in range(prod.shape[0]):
                start, end = prod.indptr[i], prod.indptr[i + 1]
                if end <= start:
                    continue
                idx = prod.indices[start:end]
                val = prod.data[start:end]
                rows_s1.append(np.full(len(idx), query_rids[i], dtype=np.int64))
                rows_c.append(base_rids[idx].astype(np.int64, copy=False))
                rows_score.append(val.astype(np.float32, copy=False))
        except Exception:
            # Some sparse_dot_topn releases expose slightly different call signatures.
            # Fall through to the portable SciPy implementation rather than failing.
            sparse_topn = None

    if sparse_topn is None:
        query = query.tocsr()
        for start in range(0, query.shape[0], max(1, query_chunk)):
            stop = min(start + max(1, query_chunk), query.shape[0])
            prod = (query[start:stop] @ base_t).tocsr()
            for local_i in range(prod.shape[0]):
                p0, p1 = prod.indptr[local_i], prod.indptr[local_i + 1]
                if p1 <= p0:
                    continue
                idx = prod.indices[p0:p1]
                val = prod.data[p0:p1]
                k = min(int(top_k), len(val))
                if k < len(val):
                    keep = np.argpartition(val, -k)[-k:]
                else:
                    keep = np.arange(len(val))
                keep = keep[np.argsort(val[keep])[::-1]]
                rows_s1.append(
                    np.full(k, query_rids[start + local_i], dtype=np.int64)
                )
                rows_c.append(base_rids[idx[keep]].astype(np.int64, copy=False))
                rows_score.append(val[keep].astype(np.float32, copy=False))

    if not rows_s1:
        return _empty_pairs().assign(_cos=np.float32([]))

    return pd.DataFrame(
        {
            "s1_rid": np.concatenate(rows_s1),
            "cand_rid": np.concatenate(rows_c),
            "_cos": np.concatenate(rows_score),
        }
    )


def _make_tfidf(
    s1_text: pd.Series,
    *,
    ngram_range: tuple[int, int] = (3, 3),
    min_df: int = 2,
) -> TfidfVectorizer | None:
    """Fit the required character TF-IDF vectorizer on S1 text."""
    valid = s1_text[s1_text != ""]
    if valid.empty:
        return None
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        min_df=min_df,
        dtype=np.float32,
    )
    try:
        vectorizer.fit(valid.tolist())
    except ValueError:
        # Handles pathological tiny/empty corpora without changing the configured
        # min_df requirement.
        return None
    return vectorizer


def _transform_tfidf(
    vectorizer: TfidfVectorizer,
    text: pd.Series,
    *,
    chunk_size: int,
):
    """Transform text in chunks to limit temporary peak memory."""
    from scipy import sparse

    parts = []
    values = text.tolist()
    for start in range(0, len(values), max(1, int(chunk_size))):
        parts.append(vectorizer.transform(values[start : start + max(1, int(chunk_size))]))
    if not parts:
        return sparse.csr_matrix((0, len(vectorizer.vocabulary_)), dtype=np.float32)
    return sparse.vstack(parts, format="csr")


def _tfidf_pass(
    s1: pd.DataFrame,
    oth: pd.DataFrame,
    text_col: str,
    *,
    reverse_k: int,
    forward_k: int,
    vectorizer: TfidfVectorizer | None = None,
    transform_chunk: int = 100_000,
    sparse_query_chunk: int = 4096,
) -> pd.DataFrame:
    """Generate reverse top-k and forward top-k character TF-IDF candidate pairs."""
    if vectorizer is None:
        vectorizer = _make_tfidf(s1[text_col])
    if vectorizer is None or s1.empty or oth.empty:
        return _empty_pairs().assign(_cos=np.float32([]))

    s1_valid = s1[text_col] != ""
    oth_valid = oth[text_col] != ""
    if not s1_valid.any() or not oth_valid.any():
        return _empty_pairs().assign(_cos=np.float32([]))

    s1_sub = s1.loc[s1_valid]
    oth_sub = oth.loc[oth_valid]

    X_s1 = _transform_tfidf(
        vectorizer,
        s1_sub[text_col],
        chunk_size=transform_chunk,
    )
    X_oth = _transform_tfidf(
        vectorizer,
        oth_sub[text_col],
        chunk_size=transform_chunk,
    )

    reverse = _sparse_topk_rows(
        X_oth,
        X_s1,
        s1_sub["rid"].to_numpy(dtype=np.int64),
        oth_sub["rid"].to_numpy(dtype=np.int64),
        int(reverse_k),
        query_chunk=sparse_query_chunk,
    )
    forward = _sparse_topk_rows(
        X_s1,
        X_oth,
        oth_sub["rid"].to_numpy(dtype=np.int64),
        s1_sub["rid"].to_numpy(dtype=np.int64),
        int(forward_k),
        query_chunk=sparse_query_chunk,
    )

    # reverse has query=other and base=S1, so swap the IDs into the common S1/candidate order.
    if not reverse.empty:
        reverse = reverse.rename(
            columns={"s1_rid": "cand_rid", "cand_rid": "s1_rid"}
        )
    frames = [x for x in (reverse, forward) if not x.empty]
    if not frames:
        return _empty_pairs().assign(_cos=np.float32([]))
    out = pd.concat(frames, ignore_index=True)
    return (
        out.groupby(["s1_rid", "cand_rid"], as_index=False, sort=False)["_cos"]
        .max()
    )


def _address_text(df: pd.DataFrame) -> pd.Series:
    """Build the v1 address TF-IDF text from addr_street + addr_numbers with fallback."""
    street = _as_text(df["addr_street"])
    nums = _as_text(df["addr_numbers"])
    combined = (street.str.strip() + " " + nums.str.strip()).str.strip()
    return combined.where(combined != "", _as_text(df["addr_norm"]))


def _load_embedding_pass(path: str | os.PathLike | None) -> pd.DataFrame:
    """Load optional embedding blocking pairs with the expected v2 columns."""
    if not path:
        return _empty_pairs().assign(_cos=np.float32([]))
    p = Path(path)
    if not p.exists():
        return _empty_pairs().assign(_cos=np.float32([]))
    emb = pd.read_parquet(p)
    needed = {"s1_rid", "cand_rid", "emb_cos"}
    missing = needed - set(emb.columns)
    if missing:
        raise ValueError(f"embedding candidate file missing columns: {sorted(missing)}")
    out = emb[["s1_rid", "cand_rid", "emb_cos"]].copy()
    out["s1_rid"] = out["s1_rid"].astype(np.int64)
    out["cand_rid"] = out["cand_rid"].astype(np.int64)
    out["_cos"] = pd.to_numeric(out["emb_cos"], errors="coerce").fillna(0).astype(np.float32)
    return out[["s1_rid", "cand_rid", "_cos"]].drop_duplicates(
        ["s1_rid", "cand_rid"],
        keep="first",
    )


def _legacy_passes(
    s1: pd.DataFrame,
    oth: pd.DataFrame,
    *,
    max_block: int,
    max_df: int,
) -> dict[str, pd.DataFrame]:
    """Run the three v0 blocking passes unchanged in spirit."""
    s1 = s1.copy()
    oth = oth.copy()

    s1["k_core"] = np.where(
        s1["name_core"] != "",
        s1["country"] + "|" + _sorted_words(s1["name_core"]),
        "",
    )
    oth["k_core"] = np.where(
        oth["name_core"] != "",
        oth["country"] + "|" + _sorted_words(oth["name_core"]),
        "",
    )
    s1["k_addr"] = _address_key(s1["addr_numbers"], s1["country"])
    oth["k_addr"] = _address_key(oth["addr_numbers"], oth["country"])

    passes: dict[str, pd.DataFrame] = {
        "p_core": _key_join(s1, oth, "k_core", max_block),
        "p_addr": _key_join(s1, oth, "k_addr", max_block),
    }

    ot = _tokens(oth)
    if ot.empty:
        passes["p_tok"] = _empty_pairs()
        return passes

    dfreq = ot.groupby(["country", "tok"], sort=False).size().rename("df")
    ot = ot.join(dfreq, on=["country", "tok"])
    ot = ot[ot["df"] <= int(max_df)]

    st = _tokens(s1).join(dfreq, on=["country", "tok"])
    st = st[st["df"].notna()].sort_values(["rid", "df"]).groupby("rid", sort=False).head(2)

    if st.empty or ot.empty:
        passes["p_tok"] = _empty_pairs()
    else:
        passes["p_tok"] = (
            st.merge(
                ot,
                on=["country", "tok"],
                suffixes=("_s1", "_c"),
            )[["rid_s1", "rid_c"]]
            .drop_duplicates()
            .set_axis(["s1_rid", "cand_rid"], axis=1)
        )
    return passes


def _generate_country(
    df: pd.DataFrame,
    *,
    max_block: int = 200,
    max_df: int = 50,
    name_top_k: int = 5,
    name_forward_k: int = 20,
    addr_top_k: int = 3,
    compact_max_block: int = 200,
    top_k: int = 40,
    step: int = 1_000_000,
    transform_chunk: int = 100_000,
    sparse_query_chunk: int = 4096,
    tfidf_vectorizers: dict[str, TfidfVectorizer | None] | None = None,
    emb_pairs: pd.DataFrame | None = None,
    timings: dict[str, float] | None = None,
    truth: pd.DataFrame | None = None,
    pass_reports: list[pd.DataFrame] | None = None,
    miss_diagnostics: list[pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Generate the complete union of blocking passes for one country."""
    if df.empty:
        return pd.DataFrame(columns=["s1_rid", "cand_rid", *PASSES, "block_score"])

    df = df.copy()
    df["country"] = _as_text(df["country"])
    s1 = df[df["src"] == 1].copy()
    oth = df[df["src"] > 1].copy()
    if s1.empty or oth.empty:
        return pd.DataFrame(columns=["s1_rid", "cand_rid", *PASSES, "block_score"])

    if timings is None:
        timings = {}

    def timed(name: str, fn):
        t0 = _now()
        result = fn()
        timings[name] = timings.get(name, 0.0) + (_now() - t0)
        return result

    legacy = timed(
        "v0_legacy",
        lambda: _legacy_passes(s1, oth, max_block=max_block, max_df=max_df),
    )

    passes: dict[str, pd.DataFrame] = {
        "p_core": legacy["p_core"],
        "p_tok": legacy["p_tok"],
        "p_addr": legacy["p_addr"],
    }

    # Compact exact-name pass. Default cap 200 keeps common compact web/handle names
    # useful without allowing a single frequent string to explode candidate volume.
    s1c = s1[["rid", "name_compact"]].copy()
    othc = oth[["rid", "name_compact"]].copy()
    passes["p_compact"] = timed(
        "p_compact",
        lambda: _key_join(s1.assign(name_compact=s1["name_compact"]),
                           oth.assign(name_compact=oth["name_compact"]),
                           "name_compact",
                           compact_max_block),
    )

    vecs = tfidf_vectorizers or {}
    name_vec = vecs.get("name")
    addr_vec = vecs.get("addr")

    passes["p_name_tfidf"] = timed(
        "p_name_tfidf",
        lambda: _tfidf_pass(
            s1,
            oth,
            "name_core",
            reverse_k=name_top_k,
            forward_k=name_forward_k,
            vectorizer=name_vec,
            transform_chunk=transform_chunk,
            sparse_query_chunk=sparse_query_chunk,
        ),
    )

    s1_addr = s1.copy()
    oth_addr = oth.copy()
    s1_addr["_addr_tfidf"] = _address_text(s1_addr)
    oth_addr["_addr_tfidf"] = _address_text(oth_addr)
    passes["p_addr_tfidf"] = timed(
        "p_addr_tfidf",
        lambda: _tfidf_pass(
            s1_addr.rename(columns={"_addr_tfidf": "addr_tfidf"}),
            oth_addr.rename(columns={"_addr_tfidf": "addr_tfidf"}),
            "addr_tfidf",
            reverse_k=addr_top_k,
            forward_k=0,
            vectorizer=addr_vec,
            transform_chunk=transform_chunk,
            sparse_query_chunk=sparse_query_chunk,
        ),
    )

    if emb_pairs is not None and not emb_pairs.empty:
        # The embedding file is already candidate-sized; filtering it to this country
        # avoids accidental cross-country pairs and keeps the pass country-scoped.
        e = emb_pairs[
            emb_pairs["s1_rid"].isin(s1["rid"])
            & emb_pairs["cand_rid"].isin(oth["rid"])
        ].copy()
        passes["p_emb"] = e[["s1_rid", "cand_rid", "_cos"]].drop_duplicates(
            ["s1_rid", "cand_rid"],
            keep="first",
        )
    else:
        passes["p_emb"] = _empty_pairs()

    pair_score_cols = {
        "p_name_tfidf": "_cos",
        "p_addr_tfidf": "_cos",
        "p_emb": "_cos",
    }
    raw_union = _union_passes(passes, pair_score_cols=pair_score_cols)

    # Compute the requested per-pass diagnostics before the final per-S1 cap. This
    # measures each pass as a proposal generator, which is what we want for recall
    # analysis; pairs removed by the final cap remain visible in this table.
    if truth is not None and pass_reports is not None and not raw_union.empty:
        truth_country = truth[
            truth["s1_rid"].isin(s1["rid"])
            & truth["cand_rid"].isin(oth["rid"])
        ][["s1_rid", "cand_rid"]].drop_duplicates()
        if not truth_country.empty:
            pass_reports.append(
                _pass_diagnostics(
                    raw_union,
                    truth_country,
                    pass_names=PASSES,
                )
            )

    # Save the pre-final-cap union size for profiling. The final candidate set
    # is capped by the same block_score logic used downstream.
    if timings is not None:
        timings["_union_pre_cap_pairs"] = float(len(raw_union))

    if raw_union.empty:
        raw_union["block_score"] = np.float32([])
        return raw_union[["s1_rid", "cand_rid", *PASSES, "block_score"]]

    look = df.set_index("rid")[["name_norm", "addr_norm"]]
    score_chunks: list[np.ndarray] = []

    for i in range(0, len(raw_union), max(1, int(step))):
        part = raw_union.iloc[i : i + max(1, int(step))]
        a = look.reindex(part["s1_rid"])
        b = look.reindex(part["cand_rid"])
        name = process.cpdist(
            a["name_norm"].tolist(),
            b["name_norm"].tolist(),
            scorer=fuzz.token_set_ratio,
            workers=-1,
        ).astype(np.float32)
        addr = process.cpdist(
            a["addr_norm"].tolist(),
            b["addr_norm"].tolist(),
            scorer=fuzz.token_set_ratio,
            workers=-1,
        ).astype(np.float32)
        score_chunks.append((0.6 * name + 0.4 * addr) / 100.0)

    cheap = np.concatenate(score_chunks)
    raw_union["block_score"] = cheap.astype(np.float32)

    # TF-IDF / embedding similarities are already cosine-like [0, 1]. Max is simple,
    # monotonic, and avoids making country-specific calibration assumptions.
    for col in ("_p_name_tfidf_score", "_p_addr_tfidf_score", "_p_emb_score"):
        if col in raw_union.columns:
            raw_union["block_score"] = np.maximum(
                raw_union["block_score"].to_numpy(dtype=np.float32),
                raw_union[col].fillna(0).to_numpy(dtype=np.float32),
            )

    raw_union = raw_union.sort_values(
        ["s1_rid", "block_score", "cand_rid"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    out = raw_union.groupby("s1_rid", sort=False).head(int(top_k)).copy()

    if truth is not None and miss_diagnostics is not None:
        truth_country = truth[
            truth["s1_rid"].isin(s1["rid"])
            & truth["cand_rid"].isin(oth["rid"])
        ][["s1_rid", "cand_rid"]].drop_duplicates()
        if not truth_country.empty:
            classified = _classify_truth_coverage(
                raw_union,
                out,
                truth_country,
                pass_names=PASSES,
            )
            miss_diagnostics.append(classified)

    cols = ["s1_rid", "cand_rid", *PASSES, "block_score"]
    out = out[cols]
    out["s1_rid"] = out["s1_rid"].astype(np.int64)
    out["cand_rid"] = out["cand_rid"].astype(np.int64)
    out[PASSES] = out[PASSES].fillna(0).astype(np.int8)
    out["block_score"] = out["block_score"].astype(np.float32)
    return out.reset_index(drop=True)


def _pass_diagnostics(
    raw_union: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    pass_names: Iterable[str],
) -> pd.DataFrame:
    """Compute proposed pairs, true pairs found, and true pairs unique to each pass."""
    truth_pairs = truth[["s1_rid", "cand_rid"]].drop_duplicates()
    rows = []
    for name in pass_names:
        subset = raw_union.loc[raw_union[name] == 1, ["s1_rid", "cand_rid"]].drop_duplicates()
        found = subset.merge(truth_pairs, on=["s1_rid", "cand_rid"], how="inner")
        # A true pair is unique to this pass if it has exactly one positive pass flag.
        all_flags = raw_union.reindex(columns=list(pass_names), fill_value=0)
        unique_keys = raw_union.loc[
            (raw_union[name] == 1)
            & (all_flags.sum(axis=1) == 1),
            ["s1_rid", "cand_rid"],
        ].drop_duplicates()
        unique_found = unique_keys.merge(
            truth_pairs,
            on=["s1_rid", "cand_rid"],
            how="inner",
        )
        rows.append(
            {
                "pass": name,
                "pairs_proposed": int(len(subset)),
                "true_pairs_found": int(len(found)),
                "true_pairs_found_only_by_this_pass": int(len(unique_found)),
            }
        )
    return pd.DataFrame(rows)


def _classify_truth_coverage(
    raw_union: pd.DataFrame,
    final_candidates: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    pass_names: Iterable[str],
) -> pd.DataFrame:
    """Classify each truth pair as recovered, cap-removed, or missed by all passes.

    The classification must be made against the pre-final-cap union.  A pair is
    ``no_pass`` when it never appeared in that union, ``cap_removed`` when it was
    proposed by at least one pass but removed by the final per-S1 cap, and
    ``recovered`` when it survived into the final candidate table.
    """
    truth_pairs = truth[["s1_rid", "cand_rid"]].drop_duplicates().copy()
    if truth_pairs.empty:
        return truth_pairs.assign(miss_reason=pd.Series(dtype="string"))

    raw_cols = ["s1_rid", "cand_rid", *pass_names]
    raw = raw_union.reindex(columns=raw_cols, fill_value=0).drop_duplicates(
        ["s1_rid", "cand_rid"]
    )
    # The merge indicator cleanly distinguishes a pair absent from the pre-cap union
    # from a pair present with zero on some individual pass flag.
    covered = truth_pairs.merge(
        raw,
        on=["s1_rid", "cand_rid"],
        how="left",
        indicator=True,
    )
    covered["pre_cap_found"] = covered["_merge"].eq("both")
    covered = covered.drop(columns="_merge")

    final_keys = final_candidates[["s1_rid", "cand_rid"]].drop_duplicates().assign(
        final_found=True
    )
    covered = covered.merge(
        final_keys,
        on=["s1_rid", "cand_rid"],
        how="left",
    )
    covered["final_found"] = covered["final_found"].eq(True)
    covered["miss_reason"] = np.select(
        [covered["final_found"], ~covered["pre_cap_found"]],
        ["recovered", "no_pass"],
        default="cap_removed",
    )
    for name in pass_names:
        covered[name] = (
            pd.to_numeric(covered[name], errors="coerce")
            .fillna(0)
            .astype(np.int8)
        )
    return covered


def _diagnostic_summary(classified: pd.DataFrame, pass_names: Iterable[str]) -> dict:
    """Summarize recovered, cap-removed, and no-pass truth-pair counts."""
    if classified.empty:
        return {
            "truth_pairs": 0,
            "recovered": 0,
            "cap_removed": 0,
            "no_pass": 0,
            "cap_removed_by_pass": {},
        }
    counts = classified["miss_reason"].value_counts()
    cap = classified[classified["miss_reason"] == "cap_removed"]
    by_pass = {
        name: int(cap[name].sum()) for name in pass_names
    }
    return {
        "truth_pairs": int(len(classified)),
        "recovered": int(counts.get("recovered", 0)),
        "cap_removed": int(counts.get("cap_removed", 0)),
        "no_pass": int(counts.get("no_pass", 0)),
        "cap_removed_by_pass": by_pass,
    }


def _print_misses(
    cands: pd.DataFrame,
    truth: pd.DataFrame,
    norm: pd.DataFrame,
    *,
    limit: int = 30,
) -> None:
    """Print up to 30 missed true pairs with S1/candidate name and address, grouped by country."""
    truth = truth[["s1_rid", "cand_rid"]].drop_duplicates()
    miss = truth.merge(
        cands[["s1_rid", "cand_rid"]].drop_duplicates(),
        on=["s1_rid", "cand_rid"],
        how="left",
        indicator=True,
    )
    miss = miss[miss["_merge"] == "left_only"].drop(columns="_merge")
    if miss.empty:
        print("MISSED_TRUE_PAIRS: 0")
        return

    info = norm.set_index("rid")
    rows = []
    for _, r in miss.head(int(limit)).iterrows():
        s = info.loc[r["s1_rid"]]
        c = info.loc[r["cand_rid"]]
        rows.append(
            {
                "country": s["country"],
                "s1_rid": int(r["s1_rid"]),
                "cand_rid": int(r["cand_rid"]),
                "s1_name": s["name_norm"],
                "s1_addr": s["addr_norm"],
                "cand_name": c["name_norm"],
                "cand_addr": c["addr_norm"],
            }
        )
    out = pd.DataFrame(rows).sort_values(["country", "s1_rid", "cand_rid"])
    print(f"MISSED_TRUE_PAIRS: {len(out):,} shown (limit={limit})")
    print(out.to_string(index=False))


def generate_candidates(norm: pd.DataFrame, **kw) -> pd.DataFrame:
    """Generate country-scoped S1/candidate pairs from all configured blocking passes.

    Parameters are keyword arguments so the team can tune caps without changing the
    stable function signature.  Useful defaults are the v1 brief values:
    name reverse 5, name forward 20, address reverse 3, final cap 40.
    """
    global _LAST_PROFILE

    t_total = _now()
    norm = _ensure_norm_columns(norm)

    max_block = int(kw.get("max_block", 200))
    max_df = int(kw.get("max_df", 50))
    name_top_k = int(kw.get("name_top_k", kw.get("top_k_name", 5)))
    name_forward_k = int(kw.get("name_forward_k", 20))
    addr_top_k = int(kw.get("addr_top_k", 3))
    compact_max_block = int(kw.get("compact_max_block", max_block))
    top_k = int(kw.get("top_k", 40))
    step = int(kw.get("step", 1_000_000))
    transform_chunk = int(kw.get("transform_chunk", 100_000))
    sparse_query_chunk = int(kw.get("sparse_query_chunk", 4096))
    emb_path = kw.get("emb_path")
    truth_arg = kw.get("truth")
    truth = None
    if truth_arg is not None:
        truth = truth_arg[["s1_rid", "cand_rid"]].drop_duplicates().copy()
        truth["s1_rid"] = truth["s1_rid"].astype(np.int64)
        truth["cand_rid"] = truth["cand_rid"].astype(np.int64)
    pass_reports: list[pd.DataFrame] = []
    miss_diagnostics: list[pd.DataFrame] = []

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if name_top_k < 0 or name_forward_k < 0 or addr_top_k < 0:
        raise ValueError("TF-IDF top-k values must be non-negative")
    if max_block <= 0 or compact_max_block <= 0:
        raise ValueError("block caps must be positive")

    # Keep only columns consumed by blocking; normalize.py may expose additional columns.
    needed_cols = [
        "rid",
        "src",
        "country",
        "name_core",
        "name_norm",
        "addr_norm",
        "addr_numbers",
        "name_compact",
        "addr_street",
    ]
    norm = norm[needed_cols].copy()

    process_obj = None
    try:
        import psutil

        process_obj = psutil.Process(os.getpid())
    except Exception:
        process_obj = None

    # Fit each TF-IDF vectorizer on S1 rows of the split, exactly as requested.
    s1_all = norm[norm["src"] == 1]
    t0 = _now()
    name_vec = _make_tfidf(s1_all["name_core"])
    name_fit_time = _now() - t0

    address_text_all = _address_text(s1_all)
    t0 = _now()
    addr_vec = _make_tfidf(address_text_all)
    addr_fit_time = _now() - t0

    vectorizers = {"name": name_vec, "addr": addr_vec}

    emb_all = _load_embedding_pass(emb_path)

    profile_rows = []
    country_parts = []
    unique_countries = sorted(norm["country"].astype(str).unique())

    for country in unique_countries:
        mask = norm["country"] == country
        cdf = norm.loc[mask].copy()

        timings: dict[str, float] = {}
        country_t0 = _now()
        part = _generate_country(
            cdf,
            max_block=max_block,
            max_df=max_df,
            name_top_k=name_top_k,
            name_forward_k=name_forward_k,
            addr_top_k=addr_top_k,
            compact_max_block=compact_max_block,
            top_k=top_k,
            step=step,
            transform_chunk=transform_chunk,
            sparse_query_chunk=sparse_query_chunk,
            tfidf_vectorizers=vectorizers,
            emb_pairs=emb_all,
            timings=timings,
            truth=truth,
            pass_reports=pass_reports,
            miss_diagnostics=miss_diagnostics,
        )
        country_elapsed = _now() - country_t0
        country_parts.append(part)

        profile_rows.append(
            {
                "country": country,
                "seconds": country_elapsed,
                "pairs_after_cap": len(part),
                "rss_bytes_after": _rss_bytes(),
            }
        )

        del cdf, part
        gc.collect()

    out = (
        pd.concat(country_parts, ignore_index=True)
        if country_parts
        else pd.DataFrame(
            {
                "s1_rid": pd.Series(dtype=np.int64),
                "cand_rid": pd.Series(dtype=np.int64),
                **{p: pd.Series(dtype=np.int8) for p in PASSES},
                "block_score": pd.Series(dtype=np.float32),
            }
        )
    )
    if not out.empty:
        out["s1_rid"] = out["s1_rid"].astype(np.int64)
        out["cand_rid"] = out["cand_rid"].astype(np.int64)
        out[PASSES] = out[PASSES].fillna(0).astype(np.int8)
        out["block_score"] = out["block_score"].astype(np.float32)

    rss_peak = process_obj.memory_info().rss if process_obj else 0
    _LAST_PROFILE = {
        "total_seconds": _now() - t_total,
        "name_tfidf_fit_seconds": name_fit_time,
        "addr_tfidf_fit_seconds": addr_fit_time,
        "peak_rss_bytes": int(rss_peak),
        "countries": pd.DataFrame(profile_rows),
        "pass_report": (
            pd.concat(pass_reports, ignore_index=True)
            .groupby("pass", as_index=False)[
                ["pairs_proposed", "true_pairs_found", "true_pairs_found_only_by_this_pass"]
            ]
            .sum()
            if pass_reports
            else pd.DataFrame(
                columns=[
                    "pass",
                    "pairs_proposed",
                    "true_pairs_found",
                    "true_pairs_found_only_by_this_pass",
                ]
            )
        ),
        "miss_diagnostics": (
            pd.concat(miss_diagnostics, ignore_index=True)
            if miss_diagnostics
            else pd.DataFrame(
                columns=["s1_rid", "cand_rid", *PASSES, "final_found", "miss_reason"]
            )
        ),
        "tfidf_name_enabled": bool(name_vec is not None),
        "tfidf_addr_enabled": bool(addr_vec is not None),
        "emb_enabled": bool(emb_path and Path(emb_path).exists()),
        "caps": {
            "max_block": max_block,
            "max_df": max_df,
            "name_top_k": name_top_k,
            "name_forward_k": name_forward_k,
            "addr_top_k": addr_top_k,
            "compact_max_block": compact_max_block,
            "top_k": top_k,
        },
        "full_test_record_reference": 12_000_000,
        "input_records": int(len(norm)),
        "full_test_record_multiplier": 12_000_000 / max(len(norm), 1),
    }
    return out


def _print_profile() -> None:
    """Print timing, memory, caps, and full-test scaling information."""
    if not _LAST_PROFILE:
        return
    p = _LAST_PROFILE
    print(f"PROFILE total_seconds={p['total_seconds']:.2f}")
    print(
        f"PROFILE name_tfidf_fit_seconds={p['name_tfidf_fit_seconds']:.2f} "
        f"addr_tfidf_fit_seconds={p['addr_tfidf_fit_seconds']:.2f}"
    )
    print(f"PROFILE peak_rss_gb={p['peak_rss_bytes'] / (1024**3):.3f}")
    print(f"PROFILE input_records={p['input_records']:,}")
    print(
        "PROFILE full_test_record_multiplier="
        f"{p['full_test_record_multiplier']:.2f} "
        f"(reference={p['full_test_record_reference']:,} records)"
    )
    print(
        "PROFILE caps="
        + ", ".join(f"{k}={v}" for k, v in p["caps"].items())
    )
    if isinstance(p.get("countries"), pd.DataFrame):
        print("PROFILE countries")
        print(p["countries"].to_string(index=False))

    diag = p.get("miss_diagnostics")
    if isinstance(diag, pd.DataFrame) and not diag.empty:
        summary = _diagnostic_summary(diag, PASSES)
        print("MISS_DIAGNOSIS")
        print(
            "truth_pairs={truth_pairs} recovered={recovered} "
            "cap_removed={cap_removed} no_pass={no_pass}".format(**summary)
        )
        print("MISS_DIAGNOSIS cap_removed_by_pass")
        print(summary["cap_removed_by_pass"])


def _truth_pass_table(
    cands: pd.DataFrame,
    truth: pd.DataFrame,
    pass_names: Iterable[str],
) -> pd.DataFrame:
    """Compute a pass-level diagnostic table from a candidate union."""
    return _pass_diagnostics(cands, truth, pass_names=pass_names)


def _print_classified_misses(
    diagnostics: pd.DataFrame,
    norm: pd.DataFrame,
    *,
    limit: int = 30,
) -> None:
    """Print up to `limit` missed truth pairs grouped by why blocking missed them."""
    if diagnostics.empty:
        print("CLASSIFIED_MISSED_TRUE_PAIRS: 0")
        return
    miss = diagnostics[diagnostics["miss_reason"] != "recovered"].copy()
    if miss.empty:
        print("CLASSIFIED_MISSED_TRUE_PAIRS: 0")
        return
    info = norm.set_index("rid")
    rows = []
    for _, r in miss.head(int(limit)).iterrows():
        s = info.loc[r["s1_rid"]]
        c = info.loc[r["cand_rid"]]
        active = [p for p in PASSES if int(r.get(p, 0)) == 1]
        rows.append(
            {
                "country": s["country"],
                "miss_reason": r["miss_reason"],
                "passes_that_proposed": ",".join(active),
                "s1_rid": int(r["s1_rid"]),
                "cand_rid": int(r["cand_rid"]),
                "s1_name": s["name_norm"],
                "s1_addr": s["addr_norm"],
                "cand_name": c["name_norm"],
                "cand_addr": c["addr_norm"],
            }
        )
    out = pd.DataFrame(rows).sort_values(
        ["miss_reason", "country", "s1_rid", "cand_rid"]
    )
    print(f"CLASSIFIED_MISSED_TRUE_PAIRS: {len(out):,} shown (limit={limit})")
    print(out.to_string(index=False))


def _find_ground_truth_path(split: str):
    """Return the project-standard ground-truth path handled by config.interim."""
    return config.interim(split, "gt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate BER blocking candidates.")
    ap.add_argument("--split", required=True)

    # Caps are CLI-tunable so Saturday hand-off does not require code edits.
    ap.add_argument("--max-block", type=int, default=200)
    ap.add_argument("--max-df", type=int, default=50)
    ap.add_argument("--name-top-k", type=int, default=5)
    ap.add_argument("--name-forward-k", type=int, default=20)
    ap.add_argument("--addr-top-k", type=int, default=3)
    ap.add_argument("--compact-max-block", type=int, default=200)
    ap.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Final candidates retained per S1 (default 40; lowering reduces size but may lose recall).",
    )
    ap.add_argument("--step", type=int, default=1_000_000)
    ap.add_argument("--transform-chunk", type=int, default=100_000)
    ap.add_argument("--sparse-query-chunk", type=int, default=4096)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument(
        "--diagnose-existing",
        action="store_true",
        help=(
            "Report final missed truth pairs from existing candidates without rerunning blocking. "
            "Exact cap-vs-no-pass classification requires an audit generated by a prior run."
        ),
    )
    ap.add_argument("--diagnostic-limit", type=int, default=30)
    ap.add_argument(
        "--emb-path",
        default=None,
        help="Optional embedding candidate parquet; CLI defaults to data/interim/{split}_cand_emb.parquet.",
    )
    a = ap.parse_args()

    if a.diagnose_existing:
        from .evaluate import blocking_report

        existing = Path(config.interim(a.split, "candidates"))
        if not existing.exists():
            raise FileNotFoundError(f"Existing candidate file not found: {existing}")
        if a.split not in ("dev", "train"):
            raise ValueError("--diagnose-existing requires --split dev or --split train")
        cand = pd.read_parquet(existing)
        truth = load(a.split, "gt")
        s1_records = load(a.split, "records", ["rid", "src", "country"])
        s1_rids = s1_records.loc[s1_records["src"] == 1, "rid"].to_numpy(dtype=np.int64)
        print("EXISTING_CANDIDATE_REPORT")
        print(blocking_report(cand, truth, s1_rids))
        print(
            "EXACT_CAUSE_CLASSIFICATION: unavailable from the existing post-cap "
            "candidate file; rerun once with this version to record pre-cap pass coverage."
        )
        raise SystemExit(0)

    emb_path = a.emb_path
    if emb_path is None:
        candidate = config.interim(a.split, "cand_emb")
        if Path(candidate).exists():
            emb_path = str(candidate)

    norm = load(a.split, "norm")
    cli_truth = load(a.split, "gt") if a.split in ("dev", "train") else None

    c = generate_candidates(
        norm,
        max_block=a.max_block,
        max_df=a.max_df,
        name_top_k=a.name_top_k,
        name_forward_k=a.name_forward_k,
        addr_top_k=a.addr_top_k,
        compact_max_block=a.compact_max_block,
        top_k=a.top_k,
        step=a.step,
        transform_chunk=a.transform_chunk,
        sparse_query_chunk=a.sparse_query_chunk,
        emb_path=emb_path,
        truth=cli_truth,
    )
    out_path = config.interim(a.split, "candidates")
    c.to_parquet(out_path, index=False)
    print(f"{a.split}_candidates: {len(c):,} pairs")
    if a.profile:
        _print_profile()

    if a.split in ("dev", "train"):
        from .evaluate import blocking_report

        truth = load(a.split, "gt")
        s1_records = load(a.split, "records", ["rid", "src", "country"])
        s1_rids = s1_records.loc[s1_records["src"] == 1, "rid"].to_numpy()

        print("BLOCKING_REPORT")
        print(blocking_report(c, truth, s1_rids))

        print("PER_PASS_REPORT")
        report_table = _LAST_PROFILE.get("pass_report")
        if isinstance(report_table, pd.DataFrame):
            print(report_table.to_string(index=False))
        else:
            print("No pre-cap pass report available.")

        diag = _LAST_PROFILE.get("miss_diagnostics")
        if isinstance(diag, pd.DataFrame) and not diag.empty:
            diag_path = Path(config.interim(a.split, "candidates")).with_name(
                f"{a.split}_blocking_miss_audit.parquet"
            )
            diag.to_parquet(diag_path, index=False)
            print(f"MISS_AUDIT: {diag_path}")
            _print_classified_misses(
                diag,
                norm,
                limit=a.diagnostic_limit,
            )
        else:
            # Fallback for empty truth/dev cases.
            norm_for_misses = load(
                a.split,
                "norm",
                [
                    "rid",
                    "country",
                    "name_norm",
                    "addr_norm",
                ],
            )
            _print_misses(c, truth, norm_for_misses, limit=a.diagnostic_limit)

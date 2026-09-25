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
_SPARSE_TOPK_PATH_PRINTED = False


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
    query_chunk: int = 65_536,
) -> pd.DataFrame:
    """Find top-k sparse cosine matches for each query row.

    ``sparse_dot_topn`` is a required runtime dependency for the optimized
    blocker. It performs sparse matrix multiplication and top-k selection in
    compiled, parallel code. Results are unpacked with vectorized NumPy using
    CSR ``indptr``/``indices``/``data`` arrays; there is no Python loop over
    query rows.

    The old SciPy per-row fallback is intentionally removed. ``requirements.txt``
    pins sparse_dot_topn for the competition environment, and silently falling
    back to the very slow implementation makes a benchmark look successful while
    violating the runtime budget.
    """
    if top_k <= 0 or query.shape[0] == 0 or base.shape[0] == 0:
        return _empty_pairs().assign(_cos=np.float32([]))

    global _SPARSE_TOPK_PATH_PRINTED

    try:
        from sparse_dot_topn import sp_matmul_topn
    except Exception as exc:
        raise RuntimeError(
            "sparse_dot_topn==1.2.0 is required for TF-IDF blocking. "
            "Install it with: pip install sparse_dot_topn==1.2.0"
        ) from exc

    if not _SPARSE_TOPK_PATH_PRINTED:
        print("SPARSE_TOPK_PATH=sparse_dot_topn")
        _SPARSE_TOPK_PATH_PRINTED = True

    query = query.tocsr()
    # sparse_dot_topn accepts CSR directly. Keeping B as CSR avoids the extra
    # CSC->CSR conversion noted in the library documentation.
    base_t = base.transpose().tocsr()

    q_chunk = max(1, int(query_chunk))
    rows_s1: list[np.ndarray] = []
    rows_c: list[np.ndarray] = []
    rows_score: list[np.ndarray] = []
    n_threads = max(1, os.cpu_count() or 1)

    n_chunks = (query.shape[0] + q_chunk - 1) // q_chunk
    sparse_t0 = _now()
    print(
        "[SPARSE-TIMER] START "
        f"query_rows={query.shape[0]:,} base_rows={base.shape[0]:,} "
        f"features={base.shape[1]:,} top_k={top_k} "
        f"chunk={q_chunk:,} chunks={n_chunks:,} threads={n_threads}",
        flush=True,
    )

    for start_row in range(0, query.shape[0], q_chunk):
        stop_row = min(start_row + q_chunk, query.shape[0])
        q = query[start_row:stop_row]

        prod = sp_matmul_topn(
            q,
            base_t,
            top_n=int(top_k),
            threshold=0.0,
            sort=True,
            n_threads=n_threads,
        ).tocsr()

        nnz_per_row = np.diff(prod.indptr)
        total_nnz = int(prod.nnz)
        if total_nnz == 0:
            continue

        # Vectorized mapping from flattened CSR entries back to query rows.
        row_idx = np.repeat(
            np.arange(prod.shape[0], dtype=np.int32),
            nnz_per_row,
        )
        idx = prod.indices.astype(np.int64, copy=False)
        val = prod.data.astype(np.float32, copy=False)

        rows_s1.append(query_rids[start_row:stop_row][row_idx].astype(np.int64, copy=False))
        rows_c.append(base_rids[idx].astype(np.int64, copy=False))
        rows_score.append(val)

        del prod, row_idx, idx, val

    sparse_elapsed = _now() - sparse_t0
    produced_pairs = int(sum(arr.size for arr in rows_s1))
    print(
        "[SPARSE-TIMER] END   "
        f"elapsed={sparse_elapsed:.2f}s chunks={n_chunks:,} "
        f"produced={produced_pairs:,}",
        flush=True,
    )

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

    print(
        "[TFIDF-TIMER] TRANSFORM-START "
        f"field={text_col} s1_rows={len(s1_sub):,} oth_rows={len(oth_sub):,} "
        f"transform_chunk={transform_chunk:,}",
        flush=True,
    )
    t_transform = _now()
    X_s1 = _transform_tfidf(
        vectorizer,
        s1_sub[text_col],
        chunk_size=transform_chunk,
    )
    x_s1_time = _now() - t_transform

    t_transform = _now()
    X_oth = _transform_tfidf(
        vectorizer,
        oth_sub[text_col],
        chunk_size=transform_chunk,
    )
    x_oth_time = _now() - t_transform

    print(
        "[TFIDF-TIMER] TRANSFORM-END   "
        f"field={text_col} s1={x_s1_time:.2f}s oth={x_oth_time:.2f}s "
        f"total={x_s1_time + x_oth_time:.2f}s "
        f"nnz_s1={X_s1.nnz:,} nnz_oth={X_oth.nnz:,} "
        f"features={X_s1.shape[1]:,}",
        flush=True,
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
        print(
            "[TFIDF-TIMER] POST-SPARSE "
            f"field={text_col} reverse_pairs=0 forward_pairs=0",
            flush=True,
        )
        return _empty_pairs().assign(_cos=np.float32([]))
    out = pd.concat(frames, ignore_index=True)
    t_group = _now()
    out = (
        out.groupby(["s1_rid", "cand_rid"], as_index=False, sort=False)["_cos"]
        .max()
    )
    print(
        "[TFIDF-TIMER] POST-SPARSE "
        f"field={text_col} reverse_pairs={len(reverse):,} "
        f"forward_pairs={len(forward):,} dedup_pairs={len(out):,} "
        f"groupby={_now() - t_group:.2f}s",
        flush=True,
    )
    return out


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
    miss_audit_parts: list[pd.DataFrame] | None = None,
    miss_summary_parts: list[pd.DataFrame] | None = None,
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
        print(
            f"[BLOCK-TIMER] START country={df['country'].iloc[0]!s} stage={name}",
            flush=True,
        )
        result = fn()
        elapsed = _now() - t0
        timings[name] = timings.get(name, 0.0) + elapsed
        print(
            f"[BLOCK-TIMER] END   country={df['country'].iloc[0]!s} "
            f"stage={name} elapsed={elapsed:.2f}s",
            flush=True,
        )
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
    ).reset_index(drop=True)

    # Rank each candidate within its S1 immediately before the final cap.
    raw_union["_raw_rank"] = (
        raw_union.groupby("s1_rid", sort=False).cumcount().astype(np.int32) + 1
    )
    out = raw_union[raw_union["_raw_rank"] <= int(top_k)].copy()

    if (
        truth is not None
        and miss_audit_parts is not None
        and miss_summary_parts is not None
    ):
        truth_country = truth[
            truth["s1_rid"].isin(s1["rid"])
            & truth["cand_rid"].isin(oth["rid"])
        ][["s1_rid", "cand_rid"]].drop_duplicates()

        if not truth_country.empty:
            audit = _classify_missed_true_pairs(
                out,
                raw_union,
                truth_country,
                country=str(df["country"].iloc[0]),
            )
            if not audit.empty:
                miss_audit_parts.append(audit)

            summary = (
                audit["diagnosis"].value_counts()
                .rename_axis("diagnosis")
                .reset_index(name="count")
            )
            summary["country"] = str(df["country"].iloc[0])
            summary = summary[["country", "diagnosis", "count"]]
            miss_summary_parts.append(summary)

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


def _classify_missed_true_pairs(
    final_cands: pd.DataFrame,
    raw_union: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    country: str,
) -> pd.DataFrame:
    """Classify final-cap misses as no_pass or cap_removed.

    A true pair is ``no_pass`` when no blocking pass proposed it into the
    pre-cap union. It is ``cap_removed`` when a pass proposed it but its
    deterministic rank after block_score sorting exceeded the final top-k.
    """
    keys = ["s1_rid", "cand_rid"]
    empty = pd.DataFrame(
        columns=[
            "country", "s1_rid", "cand_rid", "diagnosis", "raw_rank",
            "block_score", *PASSES, "proposed_by",
        ]
    )
    truth_pairs = truth[keys].drop_duplicates()
    if truth_pairs.empty:
        return empty

    final_keys = final_cands[keys].drop_duplicates()
    missed = truth_pairs.merge(
        final_keys, on=keys, how="left", indicator=True
    )
    missed = missed.loc[missed["_merge"] == "left_only", keys].copy()
    if missed.empty:
        return empty

    raw_lookup = raw_union[
        keys + ["_raw_rank", "block_score", *PASSES]
    ].drop_duplicates(keys)
    audit = missed.merge(raw_lookup, on=keys, how="left")

    audit["diagnosis"] = np.where(
        audit["_raw_rank"].notna(), "cap_removed", "no_pass"
    )
    audit["raw_rank"] = audit["_raw_rank"].fillna(0).astype(np.int32)
    audit["block_score"] = audit["block_score"].fillna(0).astype(np.float32)
    for name in PASSES:
        audit[name] = audit[name].fillna(0).astype(np.int8)

    audit["proposed_by"] = [
        ",".join(name for name, flag in zip(PASSES, row) if flag == 1)
        for row in audit[PASSES].to_numpy(dtype=np.int8)
    ]
    audit.insert(0, "country", country)
    return audit[
        [
            "country", "s1_rid", "cand_rid", "diagnosis", "raw_rank",
            "block_score", *PASSES, "proposed_by",
        ]
    ].reset_index(drop=True)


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
    diagnose_misses = bool(kw.get("diagnose_misses", False))
    report_passes = bool(kw.get("report_passes", False))
    miss_audit_path = kw.get("miss_audit_path")
    truth_arg = kw.get("truth")
    truth = None
    if truth_arg is not None:
        truth = truth_arg[["s1_rid", "cand_rid"]].drop_duplicates().copy()
        truth["s1_rid"] = truth["s1_rid"].astype(np.int64)
        truth["cand_rid"] = truth["cand_rid"].astype(np.int64)
    pass_reports: list[pd.DataFrame] | None = [] if report_passes else None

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
    miss_audit_parts: list[pd.DataFrame] = []
    miss_summary_parts: list[pd.DataFrame] = []
    unique_countries = sorted(norm["country"].astype(str).unique())

    for country in unique_countries:
        mask = norm["country"] == country
        cdf = norm.loc[mask].copy()

        print(
            f"[COUNTRY-TIMER] START country={country} rows={len(cdf):,} "
            f"s1={(cdf['src'] == 1).sum():,} oth={(cdf['src'] > 1).sum():,}",
            flush=True,
        )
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
            miss_audit_parts=miss_audit_parts if diagnose_misses else None,
            miss_summary_parts=miss_summary_parts if diagnose_misses else None,
        )
        country_elapsed = _now() - country_t0
        print(
            f"[COUNTRY-TIMER] END   country={country} elapsed={country_elapsed:.2f}s "
            f"pairs_after_cap={len(part):,}",
            flush=True,
        )
        country_parts.append(part)

        profile_row = {
            "country": country,
            "seconds": country_elapsed,
            "pairs_after_cap": len(part),
            "rss_bytes_after": _rss_bytes(),
        }
        for stage_name, stage_seconds in timings.items():
            profile_row[f"stage_{stage_name}_seconds"] = stage_seconds
        profile_rows.append(profile_row)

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
        "tfidf_name_enabled": bool(name_vec is not None),
        "tfidf_addr_enabled": bool(addr_vec is not None),
        "emb_enabled": bool(emb_path and Path(emb_path).exists()),
        "diagnose_misses": diagnose_misses,
        "report_passes": report_passes,
        "sparse_topk_path": "sparse_dot_topn" if _SPARSE_TOPK_PATH_PRINTED else "not_used",
        "miss_diagnosis": (
            pd.concat(miss_summary_parts, ignore_index=True)
            if miss_summary_parts
            else pd.DataFrame(columns=["country", "diagnosis", "count"])
        ),
        "miss_audit": (
            pd.concat(miss_audit_parts, ignore_index=True)
            if miss_audit_parts
            else pd.DataFrame(
                columns=[
                    "country", "s1_rid", "cand_rid", "diagnosis", "raw_rank",
                    "block_score", *PASSES, "proposed_by",
                ]
            )
        ),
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
    # Persist the miss audit only when explicitly requested.
    if diagnose_misses and miss_audit_path:
        audit_path = Path(miss_audit_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        _LAST_PROFILE["miss_audit"].to_parquet(audit_path, index=False)
        _LAST_PROFILE["miss_audit_path"] = str(audit_path)

    if diagnose_misses:
        _LAST_PROFILE["cap_removed_by_pass"] = _cap_removed_by_pass(
            _LAST_PROFILE["miss_audit"]
        )

    return out


def _cap_removed_by_pass(audit: pd.DataFrame) -> pd.DataFrame:
    """Count cap-removed true pairs attributed to each blocking pass."""
    if audit.empty:
        return pd.DataFrame(
            {
                "pass": PASSES,
                "cap_removed_true_pairs": np.zeros(len(PASSES), dtype=np.int64),
            }
        )

    cap = audit[audit["diagnosis"] == "cap_removed"]
    return pd.DataFrame(
        {
            "pass": PASSES,
            "cap_removed_true_pairs": [
                int((cap[name] == 1).sum()) for name in PASSES
            ],
        }
    )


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
    print(f"PROFILE sparse_topk_path={p.get('sparse_topk_path', 'unknown')}")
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

    if p.get("diagnose_misses"):
        print("MISS_DIAGNOSIS")
        miss_diag = p.get("miss_diagnosis")
        if isinstance(miss_diag, pd.DataFrame) and not miss_diag.empty:
            summary = (
                miss_diag.groupby("diagnosis", as_index=False)["count"]
                .sum()
                .sort_values("diagnosis")
            )
            total = int(summary["count"].sum())
            summary["fraction_of_missed"] = (
                summary["count"] / max(total, 1)
            ).astype(np.float64)
            print(summary.to_string(index=False))
            print(f"total_missed_true_pairs={total:,}")
        else:
            print("No missed true pairs found.")

        print("MISS_DIAGNOSIS cap_removed_by_pass")
        cap_by_pass = p.get("cap_removed_by_pass")
        if isinstance(cap_by_pass, pd.DataFrame):
            print(cap_by_pass.to_string(index=False))

        audit_path = p.get("miss_audit_path")
        if audit_path:
            print(f"MISS_AUDIT_PATH {audit_path}")


def _truth_pass_table(
    cands: pd.DataFrame,
    truth: pd.DataFrame,
    pass_names: Iterable[str],
) -> pd.DataFrame:
    """Compute a pass-level diagnostic table from a candidate union."""
    return _pass_diagnostics(cands, truth, pass_names=pass_names)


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
        "--require-sparse-topn",
        action="store_true",
        help="Verify sparse_dot_topn before doing any blocking work.",
    )
    ap.add_argument(
        "--diagnose-misses",
        action="store_true",
        help=(
            "On dev/train, classify missed true pairs as no_pass versus "
            "cap_removed and write a miss-audit parquet."
        ),
    )
    ap.add_argument(
        "--miss-audit-path",
        default=None,
        help="Optional output path for the blocking miss-audit parquet.",
    )
    ap.add_argument(
        "--emb-path",
        default=None,
        help="Optional embedding candidate parquet; CLI defaults to data/interim/{split}_cand_emb.parquet.",
    )
    a = ap.parse_args()

    if a.require_sparse_topn:
        try:
            import sparse_dot_topn

            print(f"SPARSE_DOT_TOPN_VERSION={sparse_dot_topn.__version__}")
        except Exception as exc:
            raise SystemExit(
                "sparse_dot_topn is unavailable. Install: "
                "pip install sparse_dot_topn==1.2.0"
            ) from exc

    emb_path = a.emb_path
    if emb_path is None:
        candidate = config.interim(a.split, "cand_emb")
        if Path(candidate).exists():
            emb_path = str(candidate)

    norm = load(a.split, "norm")
    report_passes = bool(a.profile or a.diagnose_misses)
    cli_truth = (
        load(a.split, "gt")
        if a.split in ("dev", "train") and report_passes
        else None
    )

    miss_audit_path = a.miss_audit_path
    if a.diagnose_misses and miss_audit_path is None:
        candidates_path = Path(config.interim(a.split, "candidates"))
        miss_audit_path = str(
            candidates_path.with_name(f"{a.split}_blocking_miss_audit.parquet")
        )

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
        report_passes=report_passes,
        diagnose_misses=a.diagnose_misses,
        miss_audit_path=miss_audit_path,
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

        if a.diagnose_misses:
            print("CLASSIFIED_MISSED_TRUE_PAIRS")
            audit = _LAST_PROFILE.get("miss_audit")
            if isinstance(audit, pd.DataFrame) and not audit.empty:
                print(
                    audit[
                        [
                            "country", "s1_rid", "cand_rid", "diagnosis",
                            "raw_rank", "block_score", "proposed_by",
                        ]
                    ]
                    .head(30)
                    .sort_values(["country", "s1_rid", "cand_rid"])
                    .to_string(index=False)
                )
                print("CLASSIFIED_MISSED_TRUE_PAIRS: 30 shown (limit=30)")
            else:
                print("CLASSIFIED_MISSED_TRUE_PAIRS: 0")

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
        _print_misses(c, truth, norm_for_misses, limit=30)

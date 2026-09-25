from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ber import config
from ber.blocking import (
    _make_tfidf,
    _sparse_topk_rows,
    _transform_tfidf,
    _legacy_passes,
    _key_join,
    _address_text,
)
from ber.io_utils import load


def pair_recall(truth: pd.DataFrame, cand: pd.DataFrame) -> float:
    if truth.empty:
        return 1.0
    hit = truth.merge(
        cand[["s1_rid", "cand_rid"]].drop_duplicates(),
        on=["s1_rid", "cand_rid"],
        how="left",
        indicator=True,
    )["_merge"].eq("both")
    return float(hit.mean())


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Measure raw coverage of cheap passes + reverse name TF-IDF before "
            "the final cap. This is a diagnostic only; it never writes candidates."
        )
    )
    ap.add_argument("--split", default="dev")
    ap.add_argument("--name-top-k", type=int, default=20)
    ap.add_argument("--max-block", type=int, default=200)
    ap.add_argument("--max-df", type=int, default=50)
    ap.add_argument("--compact-max-block", type=int, default=200)
    ap.add_argument("--transform-chunk", type=int, default=100_000)
    ap.add_argument("--sparse-query-chunk", type=int, default=4096)
    args = ap.parse_args()

    t0 = time.perf_counter()
    norm = load(args.split, "norm").copy()
    truth = load(args.split, "gt")[["s1_rid", "cand_rid"]].drop_duplicates()

    # Match blocking.py's string normalization because country may be categorical.
    for col in ("country", "name_core", "name_norm", "addr_norm", "addr_numbers"):
        if col in norm.columns:
            norm[col] = norm[col].fillna("").astype(str)

    if "name_compact" not in norm.columns:
        norm["name_compact"] = (
            norm["name_core"].str.replace(r"\s+", "", regex=True)
        )
    else:
        norm["name_compact"] = norm["name_compact"].fillna("").astype(str)

    print(
        f"[DIAG] split={args.split} records={len(norm):,} "
        f"truth_pairs={len(truth):,}"
    )
    print(
        f"[DIAG] reverse_name_top_k={args.name_top_k}; "
        "cheap=v0_legacy+p_compact; no final cap"
    )

    s1_all = norm[norm["src"] == 1]
    vec = _make_tfidf(s1_all["name_core"])
    if vec is None:
        raise RuntimeError("Name TF-IDF vectorizer could not be fitted.")

    by_country: list[dict] = []
    s1_stats: list[pd.DataFrame] = []
    hit_parts: list[pd.DataFrame] = []

    for country in sorted(norm["country"].astype(str).unique()):
        cdf = norm.loc[norm["country"] == country].copy()
        s1 = cdf[cdf["src"] == 1].copy()
        oth = cdf[cdf["src"] > 1].copy()

        if s1.empty or oth.empty:
            continue

        ct0 = time.perf_counter()

        X_s1 = _transform_tfidf(
            vec,
            s1["name_core"],
            chunk_size=args.transform_chunk,
        )
        X_oth = _transform_tfidf(
            vec,
            oth["name_core"],
            chunk_size=args.transform_chunk,
        )

        reverse = _sparse_topk_rows(
            X_oth,
            X_s1,
            s1["rid"].to_numpy(dtype=np.int64),
            oth["rid"].to_numpy(dtype=np.int64),
            args.name_top_k,
            query_chunk=args.sparse_query_chunk,
        )
        if not reverse.empty:
            reverse = reverse.rename(
                columns={"s1_rid": "cand_rid", "cand_rid": "s1_rid"}
            )
            reverse = reverse[["s1_rid", "cand_rid", "_cos"]]

        legacy = _legacy_passes(
            s1,
            oth,
            max_block=args.max_block,
            max_df=args.max_df,
        )
        compact = _key_join(
            s1[["rid", "name_compact"]].copy(),
            oth[["rid", "name_compact"]].copy(),
            "name_compact",
            args.compact_max_block,
        )

        cheap_parts = [
            legacy["p_core"][["s1_rid", "cand_rid"]],
            legacy["p_tok"][["s1_rid", "cand_rid"]],
            legacy["p_addr"][["s1_rid", "cand_rid"]],
            compact[["s1_rid", "cand_rid"]],
        ]
        cheap = pd.concat(cheap_parts, ignore_index=True).drop_duplicates()

        union = pd.concat(
            [
                cheap,
                reverse[["s1_rid", "cand_rid"]] if not reverse.empty
                else pd.DataFrame(columns=["s1_rid", "cand_rid"]),
            ],
            ignore_index=True,
        ).drop_duplicates(["s1_rid", "cand_rid"])

        truth_c = truth[
            truth["s1_rid"].isin(s1["rid"])
            & truth["cand_rid"].isin(oth["rid"])
        ][["s1_rid", "cand_rid"]].drop_duplicates()

        cheap_recall = pair_recall(truth_c, cheap)
        reverse_recall = pair_recall(truth_c, reverse)
        union_recall = pair_recall(truth_c, union)

        # Per-S1 statistics are used to study a safe future gate for an expensive
        # forward retrieval. Each row describes what reverse retrieval covered.
        truth_counts = (
            truth_c.groupby("s1_rid", sort=False)
            .size()
            .rename("truth_count")
        )

        reverse_counts = (
            reverse.groupby("s1_rid", sort=False)
            .size()
            .rename("reverse_count")
            if not reverse.empty
            else pd.Series(dtype=np.int64, name="reverse_count")
        )

        if not reverse.empty:
            # Best reverse cosine received by each S1.
            best_cos = reverse.groupby("s1_rid", sort=False)["_cos"].max().rename("best_reverse_cos")
        else:
            best_cos = pd.Series(dtype=np.float32, name="best_reverse_cos")

        if not reverse.empty:
            rev_truth = truth_c.merge(
                reverse[["s1_rid", "cand_rid"]].drop_duplicates(),
                on=["s1_rid", "cand_rid"],
                how="inner",
            )
            rev_hits = (
                rev_truth.groupby("s1_rid", sort=False)
                .size()
                .rename("reverse_true_hits")
            )
        else:
            rev_hits = pd.Series(dtype=np.int64, name="reverse_true_hits")

        stats = pd.DataFrame(index=s1["rid"].astype(np.int64))
        stats.index.name = "s1_rid"
        stats = stats.join(truth_counts, how="left").fillna({"truth_count": 0})
        stats = stats.join(reverse_counts, how="left").fillna({"reverse_count": 0})
        stats = stats.join(best_cos, how="left").fillna({"best_reverse_cos": 0.0})
        stats = stats.join(rev_hits, how="left").fillna({"reverse_true_hits": 0})
        stats["truth_count"] = stats["truth_count"].astype(np.int32)
        stats["reverse_count"] = stats["reverse_count"].astype(np.int32)
        stats["reverse_true_hits"] = stats["reverse_true_hits"].astype(np.int32)
        stats["reverse_entity_recall"] = (
            stats["reverse_true_hits"] / stats["truth_count"].replace(0, np.nan)
        )
        stats = stats.reset_index()
        stats["country"] = country
        s1_stats.append(stats)

        hit_parts.append(
            truth_c.assign(
                cheap_hit=truth_c.merge(
                    cheap, on=["s1_rid", "cand_rid"], how="left", indicator=True
                )["_merge"].eq("both").to_numpy(),
                reverse_hit=truth_c.merge(
                    reverse[["s1_rid", "cand_rid"]].drop_duplicates()
                    if not reverse.empty
                    else pd.DataFrame(columns=["s1_rid", "cand_rid"]),
                    on=["s1_rid", "cand_rid"],
                    how="left",
                    indicator=True,
                )["_merge"].eq("both").to_numpy(),
            )
        )

        by_country.append(
            {
                "country": country,
                "s1": len(s1),
                "other": len(oth),
                "cheap_pairs": len(cheap),
                "reverse_pairs": len(reverse),
                "union_pairs": len(union),
                "cheap_recall": cheap_recall,
                "reverse_recall": reverse_recall,
                "union_recall": union_recall,
                "seconds": time.perf_counter() - ct0,
            }
        )

        print(
            f"[DIAG] country={country} "
            f"cheap_recall={cheap_recall:.6f} "
            f"reverse_recall={reverse_recall:.6f} "
            f"cheap+reverse_recall={union_recall:.6f} "
            f"reverse_pairs={len(reverse):,} "
            f"elapsed={time.perf_counter() - ct0:.2f}s"
        )

        del X_s1, X_oth, reverse, cheap, union, legacy, compact
        import gc
        gc.collect()

    stats_all = pd.concat(s1_stats, ignore_index=True)
    truth_hits = pd.concat(hit_parts, ignore_index=True)

    print("\n[DIAG] Overall raw pair recall")
    print(
        f"cheap_recall={truth_hits['cheap_hit'].mean():.6f}\n"
        f"reverse_recall={truth_hits['reverse_hit'].mean():.6f}\n"
        f"cheap_or_reverse_recall="
        f"{(truth_hits['cheap_hit'] | truth_hits['reverse_hit']).mean():.6f}"
    )

    # Entity-level gates: what fraction of true pairs remain covered by reverse20
    # for S1 rows with a strong best reverse match?
    print("\n[DIAG] Gate study for future forward-TFIDF routing")
    gate_rows = []
    for threshold in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        high = stats_all[stats_all["best_reverse_cos"] >= threshold]
        low = stats_all[stats_all["best_reverse_cos"] < threshold]

        high_ids = set(high["s1_rid"].astype(np.int64))
        high_truth = truth[truth["s1_rid"].isin(high_ids)].copy()

        if high_truth.empty:
            high_recall = float("nan")
        else:
            hr = high_truth.merge(
                truth_hits.loc[
                    truth_hits["s1_rid"].isin(high_ids),
                    ["s1_rid", "cand_rid", "reverse_hit"],
                ],
                on=["s1_rid", "cand_rid"],
                how="left",
            )
            high_recall = float(hr["reverse_hit"].fillna(False).mean())

        # Low rows are the only rows we would send to an expensive forward pass.
        gate_rows.append(
            {
                "best_cos_ge": threshold,
                "s1_skip_count": int(len(high)),
                "s1_forward_count": int(len(low)),
                "s1_forward_fraction": float(len(low) / max(len(stats_all), 1)),
                "truth_pairs_in_skip": int(len(high_truth)),
                "reverse_recall_on_skip": high_recall,
            }
        )

    print(
        pd.DataFrame(gate_rows).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(f"\n[DIAG] total_seconds={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()

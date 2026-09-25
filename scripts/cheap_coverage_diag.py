from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Run from repository root, e.g.:
#   python scripts/cheap_coverage_diag.py --split dev

# Ensure src/ is importable when this script is launched from the repo root.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ber import config
from ber.blocking import _key_join, _legacy_passes
from ber.io_utils import load


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Measure how much of blocking can be covered by cheap v0+compact "
            "passes before expensive TF-IDF retrieval."
        )
    )
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-block", type=int, default=200)
    ap.add_argument("--max-df", type=int, default=50)
    ap.add_argument("--compact-max-block", type=int, default=200)
    args = ap.parse_args()

    norm = load(args.split, "norm").copy()
    truth = load(args.split, "gt")[["s1_rid", "cand_rid"]].drop_duplicates()

    # The normalized dataset can store low-cardinality fields such as country
    # as pandas Categorical. _legacy_passes builds string keys using country + "|",
    # so normalize the diagnostic input to plain strings first.
    norm["country"] = norm["country"].fillna("").astype(str)
    norm["name_core"] = norm["name_core"].fillna("").astype(str)
    norm["addr_numbers"] = norm["addr_numbers"].fillna("").astype(str)

    required = [
        "rid", "src", "country", "name_core", "addr_numbers",
    ]
    missing = [c for c in required if c not in norm.columns]
    if missing:
        raise KeyError(f"normalize output missing columns: {missing}")

    # The current normalize output may not materialize name_compact.
    # Mirror blocking.py's safe fallback instead of requiring the optional column.
    if "name_compact" not in norm.columns:
        norm["name_compact"] = (
            norm["name_core"]
            .fillna("")
            .astype(str)
            .str.replace(r"\s+", "", regex=True)
        )
    else:
        norm["name_compact"] = norm["name_compact"].fillna("").astype(str)

    thresholds = [1, 2, 5, 10, 15, 20, 25, 30]

    print(f"[DIAG] split={args.split} records={len(norm):,} truth_pairs={len(truth):,}")
    print("[DIAG] Running only v0 legacy + compact exact. No TF-IDF, no fuzzy scoring.")

    country_parts: list[pd.DataFrame] = []

    for country in sorted(norm["country"].astype(str).unique()):
        cdf = norm.loc[norm["country"].astype(str) == country].copy()
        s1 = cdf[cdf["src"] == 1].copy()
        oth = cdf[cdf["src"] > 1].copy()

        if s1.empty or oth.empty:
            continue

        legacy = _legacy_passes(
            s1,
            oth,
            max_block=args.max_block,
            max_df=args.max_df,
        )

        compact = _key_join(
            s1.assign(name_compact=s1["name_compact"]),
            oth.assign(name_compact=oth["name_compact"]),
            "name_compact",
            args.compact_max_block,
        )

        pieces = []
        for p in ("p_core", "p_tok", "p_addr"):
            x = legacy[p][["s1_rid", "cand_rid"]].drop_duplicates()
            pieces.append(x)

        pieces.append(compact[["s1_rid", "cand_rid"]].drop_duplicates())

        cheap = (
            pd.concat(pieces, ignore_index=True)
            .drop_duplicates(["s1_rid", "cand_rid"])
        )

        cheap_counts = (
            cheap.groupby("s1_rid", sort=False)
            .size()
            .rename("cheap_count")
            .reset_index()
        )

        s1_ids = s1[["rid"]].rename(columns={"rid": "s1_rid"})
        cheap_counts = s1_ids.merge(cheap_counts, on="s1_rid", how="left")
        cheap_counts["cheap_count"] = cheap_counts["cheap_count"].fillna(0).astype(np.int32)
        cheap_counts["country"] = country

        country_parts.append(cheap_counts)

        print(
            f"[DIAG] country={country} "
            f"s1={len(s1):,} oth={len(oth):,} "
            f"cheap_pairs={len(cheap):,} "
            f"cheap_mean={cheap_counts['cheap_count'].mean():.2f} "
            f"cheap_p95={cheap_counts['cheap_count'].quantile(.95):.0f}"
        )

    per_s1 = pd.concat(country_parts, ignore_index=True)

    # Build the cheap pair union once more as pair IDs for overall recall;
    # this deliberately avoids any TF-IDF or fuzzy-scoring work.
    # the expensive TF-IDF stages are still skipped.
    all_cheap: list[pd.DataFrame] = []
    for country in sorted(norm["country"].astype(str).unique()):
        cdf = norm.loc[norm["country"].astype(str) == country].copy()
        s1 = cdf[cdf["src"] == 1].copy()
        oth = cdf[cdf["src"] > 1].copy()
        if s1.empty or oth.empty:
            continue

        legacy = _legacy_passes(
            s1,
            oth,
            max_block=args.max_block,
            max_df=args.max_df,
        )
        compact = _key_join(
            s1.assign(name_compact=s1["name_compact"]),
            oth.assign(name_compact=oth["name_compact"]),
            "name_compact",
            args.compact_max_block,
        )

        pieces = [
            legacy["p_core"][["s1_rid", "cand_rid"]],
            legacy["p_tok"][["s1_rid", "cand_rid"]],
            legacy["p_addr"][["s1_rid", "cand_rid"]],
            compact[["s1_rid", "cand_rid"]],
        ]
        cheap = pd.concat(pieces, ignore_index=True).drop_duplicates()
        all_cheap.append(cheap)

    cheap_all = pd.concat(all_cheap, ignore_index=True).drop_duplicates()
    truth_hit = truth.merge(
        cheap_all,
        on=["s1_rid", "cand_rid"],
        how="left",
        indicator=True,
    )
    truth_hit["cheap_hit"] = truth_hit["_merge"].eq("both")

    print(f"[DIAG] cheap overall pair recall={truth_hit['cheap_hit'].mean():.6f}")

    by_threshold = []
    for threshold in thresholds:
        high = per_s1[per_s1["cheap_count"] >= threshold][["s1_rid"]].copy()
        high_ids = set(high["s1_rid"].astype(np.int64))

        t_high = truth[truth["s1_rid"].isin(high_ids)]
        if t_high.empty:
            high_recall = float("nan")
            high_pairs = 0
        else:
            h = t_high.merge(
                cheap_all,
                on=["s1_rid", "cand_rid"],
                how="left",
                indicator=True,
            )
            high_recall = float(h["_merge"].eq("both").mean())
            high_pairs = len(t_high)

        low = per_s1[per_s1["cheap_count"] < threshold]
        by_threshold.append(
            {
                "threshold": threshold,
                "s1_high_count": int(len(high)),
                "s1_low_count": int(len(low)),
                "s1_low_fraction": float(len(low) / max(len(per_s1), 1)),
                "truth_pairs_in_high": int(high_pairs),
                "cheap_recall_on_high": high_recall,
                "mean_cheap_count_high": (
                    float(per_s1.loc[per_s1["cheap_count"] >= threshold, "cheap_count"].mean())
                    if len(high)
                    else float("nan")
                ),
            }
        )

    result = pd.DataFrame(by_threshold)

    print("\n[DIAG] Threshold study")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print(
        "\n[DIAG] Interpretation: a threshold T means expensive TF-IDF would only "
        "be needed for S1 rows with fewer than T cheap candidates. "
        "The 'cheap_recall_on_high' column shows how safely rows with >=T cheap "
        "candidates could be exempted from TF-IDF."
    )


if __name__ == "__main__":
    main()

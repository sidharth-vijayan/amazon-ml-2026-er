from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ber.io_utils import load


PASSES = [
    "p_core",
    "p_tok",
    "p_addr",
    "p_name_tfidf",
    "p_compact",
    "p_addr_tfidf",
    "p_emb",
]


def pair_recall(truth: pd.DataFrame, cand: pd.DataFrame) -> float:
    hit = truth.merge(
        cand[["s1_rid", "cand_rid"]].drop_duplicates(),
        on=["s1_rid", "cand_rid"],
        how="left",
        indicator=True,
    )["_merge"].eq("both")
    return float(hit.mean())


def evaluate_variant(name: str, cand: pd.DataFrame, truth: pd.DataFrame) -> None:
    counts = cand.groupby("s1_rid", sort=False).size()
    print(
        f"{name:35s} pairs={len(cand):,} "
        f"mean={counts.mean():.4f} "
        f"p95={counts.quantile(.95):.1f} "
        f"max={counts.max() if not counts.empty else 0} "
        f"recall={pair_recall(truth, cand):.6f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Analyze the already-generated dev candidate set and estimate which "
            "blocking passes contribute candidate volume/recall. This does not "
            "rerun blocking."
        )
    )
    ap.add_argument("--split", default="dev")
    ap.add_argument(
        "--candidates",
        default=None,
        help="Candidate parquet; defaults to config.interim(split, 'candidates').",
    )
    args = ap.parse_args()

    cand_path = (
        Path(args.candidates)
        if args.candidates
        else Path(__import__("ber.config", fromlist=["interim"]).interim(
            args.split, "candidates"
        ))
    )

    cand = pd.read_parquet(cand_path)
    truth = load(args.split, "gt")[["s1_rid", "cand_rid"]].drop_duplicates()

    required = {"s1_rid", "cand_rid", *PASSES}
    missing = required - set(cand.columns)
    if missing:
        raise KeyError(f"Candidate parquet missing columns: {sorted(missing)}")

    for p in PASSES:
        cand[p] = cand[p].fillna(0).astype(np.int8)

    print(f"[PASS] split={args.split}")
    print(f"[PASS] candidates={len(cand):,} truth_pairs={len(truth):,}")

    counts = cand.groupby("s1_rid", sort=False).size()
    print("\n[PASS] Baseline")
    print(
        f"pairs={len(cand):,} mean={counts.mean():.4f} "
        f"p95={counts.quantile(.95):.1f} max={counts.max()}"
    )
    print(f"pair_recall={pair_recall(truth, cand):.6f}")

    # How often each pass appears among final candidates.
    print("\n[PASS] Final-candidate pass incidence")
    rows = []
    for p in PASSES:
        m = cand[p].eq(1)
        rows.append(
            {
                "pass": p,
                "candidate_rows": int(m.sum()),
                "fraction_rows": float(m.mean()),
            }
        )
    print(
        pd.DataFrame(rows).to_string(
            index=False, float_format=lambda x: f"{x:.6f}"
        )
    )

    # "Only pass" rows: candidates that are flagged by exactly one pass.
    flag_sum = cand[PASSES].sum(axis=1)
    print("\n[PASS] Final candidates flagged by exactly one pass")
    rows = []
    for p in PASSES:
        m = cand[p].eq(1) & flag_sum.eq(1)
        rows.append(
            {
                "pass": p,
                "only_this_pass_rows": int(m.sum()),
                "fraction_final": float(m.mean()),
            }
        )
    print(
        pd.DataFrame(rows).to_string(
            index=False, float_format=lambda x: f"{x:.6f}"
        )
    )

    # Hypothetical filtering of the EXISTING final set. This is not a full
    # rerun-equivalent ablation; it provides a fast lower-bound/sanity check.
    print("\n[PASS] Hypothetical final-set filtering")
    evaluate_variant("baseline", cand, truth)

    for p in ("p_compact",):
        # Strict removal.
        filtered = cand.loc[cand[p].eq(0)].copy()
        evaluate_variant(f"drop all {p}", filtered, truth)

        # Remove only candidates whose sole source is that pass.
        filtered_only = cand.loc[~(cand[p].eq(1) & flag_sum.eq(1))].copy()
        evaluate_variant(f"drop only-source {p}", filtered_only, truth)

    # Recall of truth pairs represented in the final set by each individual pass.
    print("\n[PASS] Truth-pair coverage by pass within final candidates")
    for p in PASSES:
        x = cand.loc[cand[p].eq(1), ["s1_rid", "cand_rid"]].drop_duplicates()
        print(f"{p:18s} {pair_recall(truth, x):.6f}")

    # Simulate smaller FINAL caps from the already-selected candidates using
    # the exact sort fields from blocking.py. This cannot recover candidates
    # that never made the current top-40, but it measures the current ranking's
    # behavior as the cap is lowered.
    print("\n[PASS] Current-ranking cap ablation")
    work = cand.sort_values(
        ["s1_rid", "block_score", "cand_rid"],
        ascending=[True, False, True],
        kind="mergesort",
    ).copy()
    work["_rank"] = work.groupby("s1_rid", sort=False).cumcount() + 1

    cap_rows = []
    for k in (10, 12, 15, 18, 20, 22, 25, 30, 35, 40):
        x = work.loc[work["_rank"] <= k]
        c = x.groupby("s1_rid", sort=False).size()
        cap_rows.append(
            {
                "cap": k,
                "pairs": len(x),
                "mean": float(c.mean()),
                "p95": float(c.quantile(.95)),
                "pair_recall": pair_recall(truth, x),
            }
        )
    print(
        pd.DataFrame(cap_rows).to_string(
            index=False, float_format=lambda x: f"{x:.6f}"
        )
    )


if __name__ == "__main__":
    main()

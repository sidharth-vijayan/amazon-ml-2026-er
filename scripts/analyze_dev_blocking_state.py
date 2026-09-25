from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PASSES = [
    "p_core",
    "p_tok",
    "p_addr",
    "p_name_tfidf",
    "p_compact",
    "p_addr_tfidf",
    "p_emb",
]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Analyze the existing dev candidate parquet and miss audit to separate "
            "cap pressure from missing-pass coverage."
        )
    )
    ap.add_argument(
        "--candidates",
        default="data/interim/dev_candidates.parquet",
    )
    ap.add_argument(
        "--audit",
        default="data/interim/dev_blocking_miss_audit_name20_addr1.parquet",
    )
    ap.add_argument("--truth", default=None)
    args = ap.parse_args()

    cand_path = Path(args.candidates)
    audit_path = Path(args.audit)
    if not cand_path.exists():
        raise FileNotFoundError(f"Candidate parquet not found: {cand_path}")
    if not audit_path.exists():
        raise FileNotFoundError(f"Audit parquet not found: {audit_path}")

    candidates = pd.read_parquet(cand_path, columns=["s1_rid", "cand_rid"])
    audit = pd.read_parquet(audit_path)

    # The project-standard GT path can be obtained from the repo config through a
    # normal explicit argument if desired. Default to the known dev GT path.
    if args.truth:
        truth_path = Path(args.truth)
        if truth_path.exists():
            truth = pd.read_parquet(truth_path)[
                ["s1_rid", "cand_rid"]
            ].drop_duplicates()
        else:
            raise FileNotFoundError(f"Truth parquet not found: {truth_path}")
    else:
        try:
            import sys
            ROOT = Path(__file__).resolve().parents[1]
            SRC = ROOT / "src"
            if str(SRC) not in sys.path:
                sys.path.insert(0, str(SRC))
            from ber.io_utils import load
            truth = load("dev", "gt")[
                ["s1_rid", "cand_rid"]
            ].drop_duplicates()
        except Exception as exc:
            raise RuntimeError(
                "Could not load dev ground truth automatically. "
                "Pass --truth PATH."
            ) from exc

    print(f"[STATE] candidates={cand_path}")
    print(f"[STATE] audit={audit_path}")
    print(f"[STATE] candidate_pairs={len(candidates):,}")
    print(f"[STATE] truth_pairs={len(truth):,}")

    counts = candidates.groupby("s1_rid", sort=False).size().rename("cand_count")
    print("\n[STATE] Candidate count distribution")
    print(
        counts.describe(
            percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
        ).to_string()
    )
    print(f"exactly_40={int((counts == 40).sum()):,}")
    print(f"fraction_exactly_40={float((counts == 40).mean()):.6f}")
    print(f"under_40={int((counts < 40).sum()):,}")
    print(f"fraction_under_40={float((counts < 40).mean()):.6f}")

    # Truth and hits per S1 entity.
    truth_counts = truth.groupby("s1_rid", sort=False).size().rename("truth_count")
    hit_pairs = truth.merge(
        candidates.drop_duplicates(),
        on=["s1_rid", "cand_rid"],
        how="inner",
    )
    hit_counts = hit_pairs.groupby("s1_rid", sort=False).size().rename("hit_count")

    entity = pd.DataFrame(index=counts.index)
    entity.index.name = "s1_rid"
    entity = entity.join(counts)
    entity = entity.join(truth_counts, how="left")
    entity = entity.join(hit_counts, how="left")
    entity[["truth_count", "hit_count"]] = entity[
        ["truth_count", "hit_count"]
    ].fillna(0).astype(np.int32)

    with np.errstate(divide="ignore", invalid="ignore"):
        entity["entity_recall"] = np.where(
            entity["truth_count"] > 0,
            entity["hit_count"] / entity["truth_count"],
            np.nan,
        )

    print("\n[STATE] Final candidate recall by candidate-count bucket")
    bins = [-1, 0, 5, 10, 15, 20, 25, 30, 35, 39, 40]
    labels = [
        "0",
        "1-5",
        "6-10",
        "11-15",
        "16-20",
        "21-25",
        "26-30",
        "31-35",
        "36-39",
        "40",
    ]
    entity["bucket"] = pd.cut(
        entity["cand_count"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    bucket_rows = []
    for bucket, g in entity.groupby("bucket", observed=False):
        t = int(g["truth_count"].sum())
        h = int(g["hit_count"].sum())
        bucket_rows.append(
            {
                "bucket": str(bucket),
                "s1_count": len(g),
                "fraction_s1": len(g) / max(len(entity), 1),
                "truth_pairs": t,
                "hits": h,
                "pair_recall": h / max(t, 1),
                "mean_entity_recall": float(
                    g["entity_recall"].dropna().mean()
                )
                if g["entity_recall"].notna().any()
                else np.nan,
            }
        )

    print(
        pd.DataFrame(bucket_rows).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n[STATE] Audit diagnosis")
    print(audit["diagnosis"].value_counts().to_string())
    total_missed = len(audit)
    print(f"total_missed={total_missed:,}")
    for d in ("no_pass", "cap_removed"):
        n = int((audit["diagnosis"] == d).sum())
        print(f"{d}={n:,} fraction={n / max(total_missed, 1):.6f}")

    cap = audit[audit["diagnosis"] == "cap_removed"]
    if not cap.empty:
        print("\n[STATE] Cap-removed true pairs by pass flag")
        rows = []
        for p in PASSES:
            n = int((cap[p] == 1).sum())
            rows.append(
                {
                    "pass": p,
                    "cap_removed_true_pairs": n,
                    "fraction_cap_removed": n / max(len(cap), 1),
                }
            )
        print(
            pd.DataFrame(rows).to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        print("\n[STATE] Cap-removed raw-rank summary")
        print(
            cap["raw_rank"]
            .describe(
                percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
            ).to_string()
        )


if __name__ == "__main__":
    main()

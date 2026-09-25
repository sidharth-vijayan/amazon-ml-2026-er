from __future__ import annotations

import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from ber.io_utils import load


NUMBER_RE = re.compile(r"\d+")


def extract_numbers(value: object) -> set[str]:
    if value is None:
        return set()

    return set(NUMBER_RE.findall(str(value)))


def main() -> None:
    print("=" * 80)
    print("ADDRESS NUMBER BLOCKING ANALYSIS")
    print("=" * 80)

    print("\nLoading dev normalized data...")

    norm = load("dev", "norm")

    required = {
        "rid",
        "src",
        "country",
        "addr_numbers",
    }

    missing = required - set(norm.columns)

    if missing:
        raise KeyError(
            f"Missing required columns: {sorted(missing)}"
        )

    norm = norm[
        ["rid", "src", "country", "addr_numbers"]
    ].copy()

    norm["rid"] = norm["rid"].astype(np.int64)
    norm["country"] = (
        norm["country"]
        .fillna("")
        .astype(str)
    )
    norm["addr_numbers"] = (
        norm["addr_numbers"]
        .fillna("")
        .astype(str)
    )

    # ---------------------------------------------------------------
    # Explode individual address numbers
    # ---------------------------------------------------------------

    print("Extracting individual address numbers...")

    rows = []

    for country, group in norm.groupby(
        "country",
        sort=False,
    ):
        for rid, value in zip(
            group["rid"].to_numpy(),
            group["addr_numbers"].to_numpy(),
        ):
            nums = extract_numbers(value)

            for num in nums:
                rows.append(
                    (
                        int(rid),
                        country,
                        num,
                    )
                )

    numbers = pd.DataFrame(
        rows,
        columns=[
            "rid",
            "country",
            "number",
        ],
    )

    numbers = numbers.drop_duplicates(
        ["rid", "country", "number"]
    )

    print(
        f"Unique RID-number rows: "
        f"{len(numbers):,}"
    )

    # ---------------------------------------------------------------
    # Only other-source records participate in candidate volume.
    # ---------------------------------------------------------------

    src_map = norm.set_index("rid")["src"]

    numbers["src"] = (
        numbers["rid"]
        .map(src_map)
        .astype(np.int8)
    )

    s1 = numbers[
        numbers["src"] == 1
    ][
        ["rid", "country", "number"]
    ].rename(
        columns={"rid": "s1_rid"}
    )

    oth = numbers[
        numbers["src"] > 1
    ][
        ["rid", "country", "number"]
    ].rename(
        columns={"rid": "cand_rid"}
    )

    # ---------------------------------------------------------------
    # Number frequency in candidate side
    # ---------------------------------------------------------------

    freq = (
        oth.groupby(
            ["country", "number"],
            sort=False,
        )
        .size()
        .rename("candidate_df")
        .reset_index()
    )

    print("\nNumber frequency distribution:")
    print(
        freq["candidate_df"]
        .describe(
            percentiles=[
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
                0.999,
            ]
        )
    )

    # ---------------------------------------------------------------
    # Evaluate several block thresholds
    # ---------------------------------------------------------------

    thresholds = [
        10,
        20,
        30,
        50,
        75,
        100,
        150,
        200,
        300,
        500,
    ]

    print("\n")
    print("=" * 80)
    print("CANDIDATE VOLUME BY MAX NUMBER BLOCK SIZE")
    print("=" * 80)

    results = []

    for threshold in thresholds:

        allowed = freq[
            freq["candidate_df"] <= threshold
        ][
            ["country", "number"]
        ]

        o = oth.merge(
            allowed,
            on=["country", "number"],
            how="inner",
        )

        s = s1.merge(
            allowed,
            on=["country", "number"],
            how="inner",
        )

        if o.empty or s.empty:
            pairs = 0
            mean_candidates = 0
            p95 = 0
            max_candidates = 0

        else:
            joined = s.merge(
                o,
                on=["country", "number"],
                how="inner",
            )

            joined = joined[
                joined["s1_rid"]
                != joined["cand_rid"]
            ]

            pairs_by_s1 = (
                joined
                .drop_duplicates(
                    ["s1_rid", "cand_rid"]
                )
                .groupby("s1_rid")
                .size()
            )

            pairs = len(
                joined.drop_duplicates(
                    ["s1_rid", "cand_rid"]
                )
            )

            mean_candidates = (
                pairs_by_s1.mean()
                if len(pairs_by_s1)
                else 0
            )

            p95 = (
                pairs_by_s1.quantile(0.95)
                if len(pairs_by_s1)
                else 0
            )

            max_candidates = (
                pairs_by_s1.max()
                if len(pairs_by_s1)
                else 0
            )

        results.append(
            {
                "max_block": threshold,
                "pairs": pairs,
                "mean_candidates": mean_candidates,
                "p95": p95,
                "max": max_candidates,
            }
        )

    result = pd.DataFrame(results)

    print(
        result.to_string(
            index=False,
            formatters={
                "mean_candidates": "{:.2f}".format,
                "p95": "{:.1f}".format,
            },
        )
    )

    print("\n")
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
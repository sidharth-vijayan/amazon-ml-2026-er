"""
Analyze true pairs that were completely missed by all blocking passes.

Goal:
    Understand WHY the 12,544 "no_pass" pairs were never proposed.

Checks:
    - name token overlap
    - name token containment
    - character 3-gram overlap
    - address token overlap
    - address-number overlap
    - exact/partial name relationships
    - cross-script / Unicode behavior

This script does NOT modify blocking.py.
It is diagnostic only.

Usage from repo root:

    python scripts/analyze_no_pass_pairs.py

Optional:

    python scripts/analyze_no_pass_pairs.py --limit 100
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================================
# Repository import setup
# ============================================================================

# scripts/analyze_no_pass_pairs.py
#        ^ file
#     parents[0] = scripts/
#     parents[1] = repository root

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

# Make src/ importable.
sys.path.insert(0, str(SRC_DIR))

from ber.io_utils import load


# ============================================================================
# Configuration
# ============================================================================

DEFAULT_AUDIT = REPO_ROOT / "outputs" / "dev_miss_audit.parquet"

TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
NUMBER_RE = re.compile(r"\d+")  

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def tokenize(text: object) -> list[str]:
    """Return lowercase Unicode word tokens of length >= 2."""
    if text is None:
        return []

    text = str(text).strip().lower()

    if not text:
        return []

    return [
        tok
        for tok in TOKEN_RE.findall(text)
        if len(tok) >= 2
    ]


def numbers(text: object) -> set[str]:
    """Return distinct numeric substrings."""
    if text is None:
        return set()

    return set(NUMBER_RE.findall(str(text)))


def char_ngrams(text: object, n: int = 3) -> set[str]:
    """Return character n-grams from normalized text."""
    if text is None:
        return set()

    text = str(text).strip().lower()

    if len(text) < n:
        return set()

    return {
        text[i:i + n]
        for i in range(len(text) - n + 1)
    }


def jaccard(a: set[str], b: set[str]) -> float:
    """Set Jaccard similarity."""
    if not a and not b:
        return 0.0

    union = a | b

    if not union:
        return 0.0

    return len(a & b) / len(union)


def overlap_ratio(a: set[str], b: set[str]) -> float:
    """
    Intersection divided by the smaller set.

    This answers:
        "What fraction of the smaller token set is shared?"
    """
    if not a or not b:
        return 0.0

    return len(a & b) / min(len(a), len(b))


def containment(a: set[str], b: set[str]) -> float:
    """
    Fraction of A contained in B.
    """
    if not a:
        return 0.0

    return len(a & b) / len(a)


def token_string(tokens: set[str]) -> str:
    """Stable printable representation."""
    return " ".join(sorted(tokens))


# ---------------------------------------------------------------------------
# Pair analysis
# ---------------------------------------------------------------------------

def analyze_pair(
    s1: pd.Series,
    cand: pd.Series,
) -> dict:
    """Compute all diagnostics for one S1/candidate pair."""

    s1_name = str(s1["name_core"] or "")
    c_name = str(cand["name_core"] or "")

    s1_name_norm = str(s1["name_norm"] or "")
    c_name_norm = str(cand["name_norm"] or "")

    s1_addr = str(s1["addr_norm"] or "")
    c_addr = str(cand["addr_norm"] or "")

    # ---------------------------------------------------------------
    # Name tokens
    # ---------------------------------------------------------------

    s1_name_tokens = set(tokenize(s1_name))
    c_name_tokens = set(tokenize(c_name))

    shared_name = s1_name_tokens & c_name_tokens

    name_union = s1_name_tokens | c_name_tokens

    # ---------------------------------------------------------------
    # Address tokens
    # ---------------------------------------------------------------

    s1_addr_tokens = set(tokenize(s1_addr))
    c_addr_tokens = set(tokenize(c_addr))

    shared_addr = s1_addr_tokens & c_addr_tokens

    # ---------------------------------------------------------------
    # Character 3-grams
    # ---------------------------------------------------------------

    s1_grams = char_ngrams(s1_name_norm, 3)
    c_grams = char_ngrams(c_name_norm, 3)

    shared_grams = s1_grams & c_grams

    # ---------------------------------------------------------------
    # Address numbers
    # ---------------------------------------------------------------

    s1_nums = numbers(s1_addr)
    c_nums = numbers(c_addr)

    shared_nums = s1_nums & c_nums

    # ---------------------------------------------------------------
    # Exact / containment relationships
    # ---------------------------------------------------------------

    name_a = s1_name_norm.strip()
    name_b = c_name_norm.strip()

    exact_name = bool(name_a and name_b and name_a == name_b)

    s1_name_contains_candidate = (
        bool(name_a)
        and bool(name_b)
        and name_b in name_a
    )

    candidate_name_contains_s1 = (
        bool(name_a)
        and bool(name_b)
        and name_a in name_b
    )

    # ---------------------------------------------------------------
    # Script information
    # ---------------------------------------------------------------

    s1_has_non_ascii = any(ord(c) > 127 for c in s1_name_norm)
    c_has_non_ascii = any(ord(c) > 127 for c in c_name_norm)

    # If both contain non-ASCII but no shared Unicode tokens, this is
    # potentially interesting for cross-script matching.
    potential_cross_script = (
        s1_has_non_ascii
        and c_has_non_ascii
        and not shared_name
        and not shared_grams
    )

    # ---------------------------------------------------------------
    # Character metrics
    # ---------------------------------------------------------------

    name_char_jaccard = jaccard(s1_grams, c_grams)

    name_token_jaccard = jaccard(
        s1_name_tokens,
        c_name_tokens,
    )

    name_overlap = overlap_ratio(
        s1_name_tokens,
        c_name_tokens,
    )

    name_containment_s1 = containment(
        s1_name_tokens,
        c_name_tokens,
    )

    name_containment_candidate = containment(
        c_name_tokens,
        s1_name_tokens,
    )

    addr_token_jaccard = jaccard(
        s1_addr_tokens,
        c_addr_tokens,
    )

    addr_overlap = overlap_ratio(
        s1_addr_tokens,
        c_addr_tokens,
    )

    # ---------------------------------------------------------------
    # Composite diagnostic category
    # ---------------------------------------------------------------

    if exact_name:
        category = "exact_name_but_no_pass"

    elif s1_name_contains_candidate or candidate_name_contains_s1:
        category = "name_substring"

    elif shared_name:
        category = "shared_name_token"

    elif shared_grams:
        category = "shared_name_3gram_only"

    elif shared_nums:
        category = "shared_address_number_only"

    elif shared_addr:
        category = "shared_address_token"

    elif potential_cross_script:
        category = "cross_script"

    elif (
        not s1_name_tokens
        or not c_name_tokens
    ):
        category = "missing_name"

    else:
        category = "no_obvious_overlap"

    return {
        "s1_name": s1_name,
        "cand_name": c_name,

        "s1_addr": s1_addr,
        "cand_addr": c_addr,

        "s1_name_token_count": len(s1_name_tokens),
        "cand_name_token_count": len(c_name_tokens),

        "shared_name_token_count": len(shared_name),
        "shared_name_tokens": token_string(shared_name),

        "name_token_jaccard": name_token_jaccard,
        "name_overlap": name_overlap,
        "name_containment_s1": name_containment_s1,
        "name_containment_candidate": name_containment_candidate,

        "shared_name_3gram_count": len(shared_grams),
        "name_char_3gram_jaccard": name_char_jaccard,

        "exact_name": exact_name,
        "s1_name_contains_candidate": s1_name_contains_candidate,
        "candidate_name_contains_s1": candidate_name_contains_s1,

        "s1_addr_token_count": len(s1_addr_tokens),
        "cand_addr_token_count": len(c_addr_tokens),

        "shared_addr_token_count": len(shared_addr),
        "shared_addr_tokens": token_string(shared_addr),

        "addr_token_jaccard": addr_token_jaccard,
        "addr_overlap": addr_overlap,

        "s1_addr_number_count": len(s1_nums),
        "cand_addr_number_count": len(c_nums),
        "shared_addr_number_count": len(shared_nums),
        "shared_addr_numbers": " ".join(sorted(shared_nums)),

        "s1_name_non_ascii": s1_has_non_ascii,
        "cand_name_non_ascii": c_has_non_ascii,
        "potential_cross_script": potential_cross_script,

        "category": category,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit",
        default=str(DEFAULT_AUDIT),
        help="Path to miss audit parquet.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Analyze only first N no_pass rows. 0 = all.",
    )

    parser.add_argument(
        "--output",
        default="outputs/no_pass_analysis.parquet",
        help="Output parquet path.",
    )

    args = parser.parse_args()

    audit_path = Path(args.audit)

    if not audit_path.exists():
        raise FileNotFoundError(
            f"Miss audit not found:\n{audit_path}\n\n"
            "Run the blocking diagnostic first so that "
            "dev_miss_audit.parquet exists."
        )

    print("=" * 80)
    print("NO-PASS TRUE-PAIR ANALYSIS")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Load miss audit
    # ------------------------------------------------------------------

    print("\nLoading miss audit...")

    audit = pd.read_parquet(audit_path)

    print(f"Audit rows: {len(audit):,}")
    print(f"Columns: {list(audit.columns)}")

    if "diagnosis" not in audit.columns:
        raise ValueError(
            "Audit file does not contain 'diagnosis'."
        )

    no_pass = audit[
        audit["diagnosis"].astype(str) == "no_pass"
    ].copy()

    no_pass = no_pass.drop_duplicates(
        ["s1_rid", "cand_rid"]
    )

    print(f"no_pass rows: {len(no_pass):,}")

    if no_pass.empty:
        print("\nNo no_pass pairs found.")
        return

    if args.limit > 0:
        no_pass = no_pass.head(args.limit).copy()
        print(
            f"Analyzing first {len(no_pass):,} rows "
            f"because --limit={args.limit}"
        )

    # ------------------------------------------------------------------
    # Load normalized data
    # ------------------------------------------------------------------

    print("\nLoading normalized dev data...")

    norm = load("dev", "norm")

    print(f"Normalized rows: {len(norm):,}")

    required = {
        "rid",
        "src",
        "country",
        "name_core",
        "name_norm",
        "addr_norm",
    }

    missing = required - set(norm.columns)

    if missing:
        raise KeyError(
            f"Normalized data is missing columns: {sorted(missing)}"
        )

    # Keep only columns needed by this analysis.
    columns = [
        "rid",
        "src",
        "country",
        "name_core",
        "name_norm",
        "addr_norm",
    ]

    norm_small = norm[columns].copy()

    norm_small["rid"] = norm_small["rid"].astype(np.int64)

    norm_small = norm_small.drop_duplicates("rid")

    # ------------------------------------------------------------------
    # Build lookup
    # ------------------------------------------------------------------

    print("Building RID lookup...")

    lookup = norm_small.set_index("rid")

    # Check that every RID exists.
    missing_s1 = ~no_pass["s1_rid"].isin(lookup.index)
    missing_cand = ~no_pass["cand_rid"].isin(lookup.index)

    if missing_s1.any() or missing_cand.any():
        print(
            "WARNING:",
            int(missing_s1.sum()),
            "S1 RIDs missing;",
            int(missing_cand.sum()),
            "candidate RIDs missing.",
        )

    # ------------------------------------------------------------------
    # Analyze
    # ------------------------------------------------------------------

    print("\nAnalyzing pairs...")

    results = []

    total = len(no_pass)

    for i, row in enumerate(
        no_pass.itertuples(index=False),
        start=1,
    ):
        s1_rid = int(row.s1_rid)
        cand_rid = int(row.cand_rid)

        if s1_rid not in lookup.index:
            continue

        if cand_rid not in lookup.index:
            continue

        s1 = lookup.loc[s1_rid]
        cand = lookup.loc[cand_rid]

        result = analyze_pair(s1, cand)

        result["country"] = str(s1["country"])
        result["s1_rid"] = s1_rid
        result["cand_rid"] = cand_rid

        # Preserve useful fields from the blocking audit.
        if hasattr(row, "raw_rank"):
            result["raw_rank"] = int(row.raw_rank)

        if hasattr(row, "block_score"):
            result["block_score"] = float(row.block_score)

        results.append(result)

        if i % 1000 == 0 or i == total:
            print(
                f"  processed {i:,}/{total:,}"
            )

    analysis = pd.DataFrame(results)

    if analysis.empty:
        print("\nNo analyzable rows.")
        return

    # Stable column order.
    first_cols = [
        "country",
        "s1_rid",
        "cand_rid",
        "category",

        "s1_name",
        "cand_name",

        "s1_addr",
        "cand_addr",
    ]

    remaining = [
        c for c in analysis.columns
        if c not in first_cols
    ]

    analysis = analysis[
        first_cols + remaining
    ]

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    analysis.to_parquet(
        output_path,
        index=False,
    )

    print(
        f"\nSaved detailed analysis:\n"
        f"  {output_path}"
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("CATEGORY SUMMARY")
    print("=" * 80)

    category_counts = (
        analysis["category"]
        .value_counts()
        .rename_axis("category")
        .reset_index(name="pairs")
    )

    category_counts["percent"] = (
        category_counts["pairs"]
        / len(analysis)
        * 100
    )

    print(
        category_counts.to_string(
            index=False,
            formatters={
                "percent": "{:.2f}%".format,
            },
        )
    )

    # ------------------------------------------------------------------
    # Name token overlap
    # ------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("NAME TOKEN OVERLAP")
    print("=" * 80)

    total_rows = len(analysis)

    for threshold in [0, 1, 2, 3]:
        count = (
            analysis["shared_name_token_count"]
            >= threshold
        ).sum()

        print(
            f"shared name tokens >= {threshold}: "
            f"{count:,} "
            f"({count / total_rows:.2%})"
        )

    # More useful: at least one shared token.
    shared_name = analysis[
        analysis["shared_name_token_count"] > 0
    ]

    print(
        f"\nPairs with >=1 shared name token: "
        f"{len(shared_name):,} "
        f"({len(shared_name) / total_rows:.2%})"
    )

    # ------------------------------------------------------------------
    # Name character overlap
    # ------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("NAME 3-GRAM OVERLAP")
    print("=" * 80)

    for threshold in [0.0, 0.05, 0.10, 0.20, 0.30]:
        count = (
            analysis["name_char_3gram_jaccard"]
            >= threshold
        ).sum()

        print(
            f"3-gram Jaccard >= {threshold:.2f}: "
            f"{count:,} "
            f"({count / total_rows:.2%})"
        )

    # ------------------------------------------------------------------
    # Address overlap
    # ------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("ADDRESS OVERLAP")
    print("=" * 80)

    count = (
        analysis["shared_addr_token_count"] > 0
    ).sum()

    print(
        f"Pairs with >=1 shared address token: "
        f"{count:,} "
        f"({count / total_rows:.2%})"
    )

    count = (
        analysis["shared_addr_number_count"] > 0
    ).sum()

    print(
        f"Pairs with >=1 shared address number: "
        f"{count:,} "
        f"({count / total_rows:.2%})"
    )

    # ------------------------------------------------------------------
    # Containment
    # ------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("NAME CONTAINMENT")
    print("=" * 80)

    count = (
        analysis["s1_name_contains_candidate"]
        | analysis["candidate_name_contains_s1"]
    ).sum()

    print(
        f"Name substring containment: "
        f"{count:,} "
        f"({count / total_rows:.2%})"
    )

    count = analysis["exact_name"].sum()

    print(
        f"Exact normalized name: "
        f"{count:,} "
        f"({count / total_rows:.2%})"
    )

    # ------------------------------------------------------------------
    # Cross-script
    # ------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("CROSS-SCRIPT / NON-ASCII")
    print("=" * 80)

    count = analysis["potential_cross_script"].sum()

    print(
        f"Potential cross-script pairs with no Unicode "
        f"token/3-gram overlap: "
        f"{count:,} "
        f"({count / total_rows:.2%})"
    )

    # ------------------------------------------------------------------
    # Countries
    # ------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("NO-PASS BY COUNTRY")
    print("=" * 80)

    country_counts = (
        analysis["country"]
        .value_counts()
        .rename_axis("country")
        .reset_index(name="pairs")
    )

    country_counts["percent"] = (
        country_counts["pairs"]
        / total_rows
        * 100
    )

    print(
        country_counts.to_string(
            index=False,
            formatters={
                "percent": "{:.2f}%".format,
            },
        )
    )

    # ------------------------------------------------------------------
    # Most interesting rows
    # ------------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("EXAMPLES: SHARED NAME TOKENS")
    print("=" * 80)

    examples = analysis[
        analysis["shared_name_token_count"] > 0
    ].head(30)

    if examples.empty:
        print("None.")

    else:
        print(
            examples[
                [
                    "country",
                    "s1_rid",
                    "cand_rid",
                    "s1_name",
                    "cand_name",
                    "shared_name_tokens",
                    "name_token_jaccard",
                    "name_containment_s1",
                    "name_containment_candidate",
                ]
            ].to_string(index=False)
        )

    print("\n")
    print("=" * 80)
    print("EXAMPLES: ADDRESS NUMBER OVERLAP")
    print("=" * 80)

    examples = analysis[
        analysis["shared_addr_number_count"] > 0
    ].head(30)

    if examples.empty:
        print("None.")

    else:
        print(
            examples[
                [
                    "country",
                    "s1_rid",
                    "cand_rid",
                    "s1_name",
                    "cand_name",
                    "shared_addr_numbers",
                    "s1_addr",
                    "cand_addr",
                ]
            ].to_string(index=False)
        )

    print("\n")
    print("=" * 80)
    print("EXAMPLES: POTENTIAL CROSS-SCRIPT")
    print("=" * 80)

    examples = analysis[
        analysis["potential_cross_script"]
    ].head(30)

    if examples.empty:
        print("None.")

    else:
        print(
            examples[
                [
                    "country",
                    "s1_rid",
                    "cand_rid",
                    "s1_name",
                    "cand_name",
                    "s1_addr",
                    "cand_addr",
                ]
            ].to_string(index=False)
        )

    print("\n")
    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print(
        f"\nDetailed results:\n"
        f"  {output_path}\n"
    )


if __name__ == "__main__":
    main()
"""Measure the individual impact of French normalization mappings."""

from pathlib import Path
import re

import pandas as pd

from ber.normalize import LEGAL, ADDR_ABBR, clean


PATH = Path("data/interim/testsample_records.parquet")


LEGAL_ADD = {
    "etablissements": "ets",
    "compagnie": "cie",
    "societe": "ste",
    "groupe": "grp",
}

ADDR_ADD = {
    "bis": "",
    "ter": "",
    "n°": "",
}


def name_core(raw, legal):
    """Return normalized name core using a supplied legal vocabulary."""
    tokens = clean(str(raw)).split()
    tokens = [legal.get(t, t) for t in tokens]
    legal_values = set(legal.values())

    return " ".join(
        t for t in tokens
        if t not in legal_values
        and t not in {"and", "the", "of", "et"}
    )


def addr_norm(raw, abbr):
    """Return normalized address using a supplied abbreviation vocabulary."""
    text = clean(str(raw).replace("<NULL>", " "))

    for source in sorted(abbr, key=len, reverse=True):
        text = re.sub(
            rf"(?<!\w){re.escape(source)}(?!\w)",
            abbr[source],
            text,
        )

    return re.sub(r"\s+", " ", text).strip()


def overlap(s1_values, s23_values):
    """Count S2/S3 rows whose normalized value occurs in S1."""
    return sum(bool(x) and x in s1_values for x in s23_values)


def measure_name(s1, s23, legal):
    """Measure exact name_core overlap with one legal vocabulary."""
    s1_values = {name_core(x, legal) for x in s1["name_raw"]}
    s23_values = [name_core(x, legal) for x in s23["name_raw"]]
    return overlap(s1_values, s23_values)


def measure_addr(s1, s23, abbr):
    """Measure exact addr_norm overlap with one address vocabulary."""
    s1_values = {addr_norm(x, abbr) for x in s1["addr_raw"]}
    s23_values = [addr_norm(x, abbr) for x in s23["addr_raw"]]
    return overlap(s1_values, s23_values)


def main():
    """Report individual mapping effects on the France sample."""
    df = pd.read_parquet(PATH)

    fr = df[df["country"].eq("France")]
    s1 = fr[fr["src"].eq(1)]
    s23 = fr[fr["src"].ne(1)]

    base_name = measure_name(s1, s23, LEGAL)
    base_addr = measure_addr(s1, s23, ADDR_ABBR)

    print(f"France S1:    {len(s1):,}")
    print(f"France S2/S3: {len(s23):,}")
    print()
    print(f"BASE name_core overlap: {base_name:,}")
    print(f"BASE addr_norm overlap: {base_addr:,}")

    print("\n" + "=" * 90)
    print("INDIVIDUAL LEGAL MAPPINGS")
    print("=" * 90)
    print(
        f"{'mapping':35s}"
        f"{'S1 changed':>12s}"
        f"{'S2/S3 changed':>15s}"
        f"{'overlap delta':>15s}"
    )

    for source, target in LEGAL_ADD.items():
        legal = dict(LEGAL)
        legal[source] = target

        s1_changed = sum(
            source in clean(str(x)).split()
            for x in s1["name_raw"]
        )
        s23_changed = sum(
            source in clean(str(x)).split()
            for x in s23["name_raw"]
        )

        new_overlap = measure_name(s1, s23, legal)

        print(
            f"{source + ' -> ' + target:35s}"
            f"{s1_changed:12,d}"
            f"{s23_changed:15,d}"
            f"{new_overlap - base_name:+15,d}"
        )

    print("\n" + "=" * 90)
    print("INDIVIDUAL ADDRESS MAPPINGS")
    print("=" * 90)
    print(
        f"{'mapping':35s}"
        f"{'S1 changed':>12s}"
        f"{'S2/S3 changed':>15s}"
        f"{'overlap delta':>15s}"
    )

    for source, target in ADDR_ADD.items():
        abbr = dict(ADDR_ABBR)
        abbr[source] = target

        s1_changed = sum(
            bool(
                re.search(
                    rf"(?<!\w){re.escape(source)}(?!\w)",
                    clean(str(x)),
                )
            )
            for x in s1["addr_raw"]
        )

        s23_changed = sum(
            bool(
                re.search(
                    rf"(?<!\w){re.escape(source)}(?!\w)",
                    clean(str(x)),
                )
            )
            for x in s23["addr_raw"]
        )

        new_overlap = measure_addr(s1, s23, abbr)

        print(
            f"{source + ' -> ' + target:35s}"
            f"{s1_changed:12,d}"
            f"{s23_changed:15,d}"
            f"{new_overlap - base_addr:+15,d}"
        )


if __name__ == "__main__":
    main()
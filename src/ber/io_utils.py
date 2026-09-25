"""Loading raw TSVs, caching them as Parquet, and writing submission files.

CLI:
    python -m ber.io_utils build --split train     # -> data/interim/train_records.parquet + train_gt.parquet
    python -m ber.io_utils build --split test      # -> data/interim/test_records.parquet
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def read_tsv(path: Path) -> pd.DataFrame:
    """Read a challenge TSV as all-string columns, exactly as written (no NaN, no quote handling)."""
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False,
                     quoting=csv.QUOTE_NONE, engine="c")
    expected = _count_data_lines(path)
    if expected != len(df):
        print(f"WARNING {path.name}: {len(df)} rows parsed but {expected} data lines in file", file=sys.stderr)
    return df


def _count_data_lines(path: Path) -> int:
    """Count data lines (excluding the header) without parsing, to catch silent parse errors."""
    n, last = 0, b"\n"
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            n += chunk.count(b"\n")
            last = chunk[-1:]
    return n - (last == b"\n")


def to_rid(entity_id: pd.Series) -> np.ndarray:
    """Encode 'S2-133132809' as int64 20133132809 (source * 10**10 + number)."""
    s = entity_id.astype(str)
    src = s.str[1].astype(np.int64).to_numpy()
    num = s.str[3:].astype(np.int64).to_numpy()
    assert (num < config.RID_BASE).all(), "entity number too large for RID_BASE"
    return src * config.RID_BASE + num


def build_records(split: str) -> pd.DataFrame:
    """Concatenate the three source files of a split into one records table and cache it."""
    parts = []
    for src in (1, 2, 3):
        df = read_tsv(config.RAW / split / f"{split}_source{src}.tsv")
        parts.append(pd.DataFrame({
            "rid": to_rid(df["entity_id"]),
            "entity_id": df["entity_id"],
            "src": np.int8(src),
            "country": df["country"],
            "name_raw": df["business_name"],
            "addr_raw": df["business_address"],
        }))
    rec = pd.concat(parts, ignore_index=True)
    assert rec["rid"].is_unique, "rid collision: two entity_ids map to the same integer"
    rec["country"] = rec["country"].astype("category")
    rec.to_parquet(config.interim(split, "records"), index=False)
    return rec


def build_gt(split: str = "train") -> pd.DataFrame:
    """Explode the ground truth into one row per true (s1_rid, cand_rid) pair and cache it."""
    gt = read_tsv(config.RAW / split / f"{split}_ground_truth.tsv")
    ex = gt.assign(cand=gt["matched_entity_ids"].str.split(",")).explode("cand")
    ex = ex[ex["cand"].notna() & (ex["cand"] != "")]
    pairs = pd.DataFrame({"s1_rid": to_rid(ex["source1_entity_id"]), "cand_rid": to_rid(ex["cand"])})
    pairs = pairs.drop_duplicates().reset_index(drop=True)
    pairs.to_parquet(config.interim(split, "gt"), index=False)
    return pairs


def load(split: str, stage: str, columns=None) -> pd.DataFrame:
    """Load a cached stage file, e.g. load('dev', 'norm')."""
    return pd.read_parquet(config.interim(split, stage), columns=columns)


def _pairs_to_lists(pairs: pd.DataFrame, s1_rids: np.ndarray, id_map: pd.Series) -> pd.Series:
    """Turn (s1_rid, cand_rid) pairs into one comma-joined entity_id string per S1 rid ('' if none)."""
    p = pairs[["s1_rid", "cand_rid"]].drop_duplicates()
    p = p[(p["cand_rid"] // config.RID_BASE).isin([2, 3])]
    p = p.sort_values(["s1_rid", "cand_rid"])
    eids = p["cand_rid"].map(id_map)
    assert eids.notna().all(), "candidate rid not found in records"
    joined = eids.groupby(p["s1_rid"].to_numpy()).agg(",".join)
    return joined.reindex(s1_rids, fill_value="")


def write_submission(records: pd.DataFrame, matches: pd.DataFrame, candidates: pd.DataFrame,
                     out_dir: Path = config.OUTPUT) -> None:
    """Write matching_results.tsv and candidate_pairs.tsv for every S1 entity in `records`.

    records: needs rid, entity_id, src for the whole split (S1, S2, S3).
    matches, candidates: (s1_rid, cand_rid) pairs. Matches must be a subset of candidates.
    """
    extra = matches[["s1_rid", "cand_rid"]].merge(candidates[["s1_rid", "cand_rid"]], how="left", indicator=True)
    n_bad = int((extra["_merge"] == "left_only").sum())
    if n_bad:
        raise ValueError(f"{n_bad} matched pairs are not in the candidate set (pipeline bug)")

    id_map = pd.Series(records["entity_id"].to_numpy(), index=records["rid"].to_numpy())
    s1 = records[records["src"] == 1]
    s1_rids, s1_eids = s1["rid"].to_numpy(), s1["entity_id"].to_numpy()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pairs, fname, col in [(matches, "matching_results.tsv", "matched_entity_ids"),
                              (candidates, "candidate_pairs.tsv", "candidate_entity_ids")]:
        lists = _pairs_to_lists(pairs, s1_rids, id_map)
        pd.DataFrame({"source1_entity_id": s1_eids, col: lists.to_numpy()}).to_csv(
            out_dir / fname, sep="\t", index=False, quoting=csv.QUOTE_NONE, lineterminator="\n")
    print(f"wrote {len(s1_rids):,} rows to {out_dir}")


def run_validator(out_dir: Path = config.OUTPUT) -> bool:
    """Run the official validator on the output folder. Returns True on PASS."""
    if not config.VALIDATOR.exists():
        print(f"validator not found at {config.VALIDATOR}; skipping")
        return False
    res = subprocess.run([sys.executable, str(config.VALIDATOR),
                          "--matching", str(Path(out_dir) / "matching_results.tsv"),
                          "--candidate", str(Path(out_dir) / "candidate_pairs.tsv"),
                          "--test-dir", str(config.RAW / "test")])
    return res.returncode == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--split", required=True, choices=["train", "test"])
    a = ap.parse_args()
    r = build_records(a.split)
    print(f"{a.split}_records: {len(r):,} rows")
    if a.split == "train":
        print(f"train_gt: {len(build_gt('train')):,} true pairs")

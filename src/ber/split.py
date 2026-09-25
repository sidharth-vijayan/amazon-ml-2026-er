"""Deterministic folds and the dev pack (a 10% slice of train that fits on a 16 GB laptop).

CLI (Sidharth, after `io_utils build`):
    python -m ber.split devpack      # -> data/interim/dev_records.parquet, dev_gt.parquet,
                                     #    testsample_records.parquet, and data/dev_pack.zip for Drive
    python -m ber.split midpack      # -> data/interim/mid_*.parquet (~33% of train) for the Friday
                                     #    evening memory/time rehearsal before the overnight run
"""
import argparse
import zipfile

import numpy as np
import pandas as pd

from . import config
from .io_utils import load


def _hash(rid, salt: int) -> np.ndarray:
    """Stable 64-bit mix of rid; different salts give independent samples."""
    x = (np.asarray(rid, dtype=np.uint64) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    return (x >> np.uint64(29)) ^ x


def fold_of(s1_rid) -> np.ndarray:
    """Fold 0..N_FOLDS-1 of each S1 rid. Candidates inherit their S1 entity's fold."""
    return (_hash(s1_rid, 1) % np.uint64(config.N_FOLDS)).astype(np.int8)


def is_val(s1_rid) -> np.ndarray:
    """True for S1 rids in the validation fold."""
    return fold_of(s1_rid) == config.VAL_FOLD


def sample_mask(s1_rid, frac: float) -> np.ndarray:
    """True for a stable `frac` share of S1 rids (used to subsample full train for training)."""
    return _hash(s1_rid, 3) % np.uint64(1000) < np.uint64(round(frac * 1000))


def make_dev_pack(keep_one_in: int = 10, name: str = "dev", with_test_sample: bool = True) -> None:
    """Sample 1/keep_one_in of train S1 entities with all their matches, plus the same share of
    unmatched S2/S3 records. Note: look-alike density is also 1/keep_one_in of the real data,
    so blocking candidate counts and precision on dev are optimistic. Confirm on full train."""
    rec, gt = load("train", "records"), load("train", "gt")
    s1 = rec.loc[rec["src"] == 1, "rid"].to_numpy()
    keep_s1 = s1[_hash(s1, 7) % np.uint64(keep_one_in) == 0]
    dev_gt = gt[gt["s1_rid"].isin(keep_s1)]
    other = rec.loc[(rec["src"] > 1) & ~rec["rid"].isin(gt["cand_rid"]), "rid"].to_numpy()
    keep_other = other[_hash(other, 7) % np.uint64(keep_one_in) == 0]
    keep = np.concatenate([keep_s1, dev_gt["cand_rid"].to_numpy(), keep_other])
    dev = rec[rec["rid"].isin(keep)]
    dev.to_parquet(config.interim(name, "records"), index=False)
    dev_gt.to_parquet(config.interim(name, "gt"), index=False)
    if not with_test_sample:
        print(f"{name}: {len(dev):,} records, {len(dev_gt):,} true pairs, {(dev['src'] == 1).sum():,} S1")
        return

    test = load("test", "records")          # unlabeled sample to eyeball France and test formats
    order = np.random.default_rng(config.SEED).permutation(len(test))
    ts = test.iloc[order].groupby(["src", "country"], observed=True).head(20000)
    ts.to_parquet(config.interim("testsample", "records"), index=False)

    zpath = config.DATA / "dev_pack.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for split, stage in [("dev", "records"), ("dev", "gt"), ("testsample", "records")]:
            p = config.interim(split, stage)
            z.write(p, p.name)
    print(f"dev: {len(dev):,} records, {len(dev_gt):,} true pairs, "
          f"{(dev['src'] == 1).sum():,} S1 | test sample: {len(ts):,} | zip: {zpath}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["devpack", "midpack"])
    a = ap.parse_args()
    if a.cmd == "devpack":
        make_dev_pack()                                   # 10% of train, zipped for the team
    else:
        make_dev_pack(keep_one_in=3, name="mid", with_test_sample=False)   # ~33% of train: size/memory rehearsal

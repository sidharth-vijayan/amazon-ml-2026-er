"""Build a small error-analysis pack from a full train run, for teammates without the full data.

Contents (validation fold 0 only, a stable `--frac` share of its S1 entities):
    scores.parquet      s1_rid, cand_rid, prob    (model probabilities; out-of-sample for fold 0)
    truth.parquet       s1_rid, cand_rid          (true pairs of those S1 entities)
    candidates.parquet  s1_rid, cand_rid, p_*, block_score
    records.parquet     every record involved, with raw and normalized name/address columns
Written to data/error_pack_<tag>/ and zipped to data/error_pack_<tag>.zip.
Run: python scripts/make_error_pack.py --tag full_v2 --frac 0.25
"""
import argparse
import zipfile

import numpy as np
import pandas as pd

from ber import config
from ber.io_utils import load
from ber.model import load_model, predict
from ber.split import _hash, is_val

REC_COLS = ["rid", "entity_id", "src", "country", "name_raw", "addr_raw", "name_norm", "name_core",
            "addr_norm", "addr_numbers", "script"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frac", type=float, default=0.25)
    a = ap.parse_args()

    saved = config.MODELS / a.tag / "val_scores.parquet"
    norm = load(a.split, "norm")
    if saved.exists():
        scores = pd.read_parquet(saved)
    else:                                  # runs before val scores were saved: re-score fold 0
        feats = load(a.split, "features")
        feats = feats[is_val(feats["s1_rid"].to_numpy())].reset_index(drop=True)
        scores = predict(load_model(str(config.MODELS / a.tag / "model.json")), feats, norm=norm)
        del feats
    keep = _hash(scores["s1_rid"].to_numpy(), 11) % np.uint64(1000) < np.uint64(round(a.frac * 1000))
    scores = scores[keep].reset_index(drop=True)
    s1 = scores["s1_rid"].unique()

    truth = load(a.split, "gt")
    truth = truth[truth["s1_rid"].isin(s1)]
    cands = load(a.split, "candidates")
    cands = cands[cands["s1_rid"].isin(s1)]
    rids = np.unique(np.concatenate([s1, cands["cand_rid"].to_numpy(), truth["cand_rid"].to_numpy()]))
    recs = norm.loc[norm["rid"].isin(rids), [c for c in REC_COLS if c in norm.columns]]

    out = config.DATA / f"error_pack_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [("scores", scores), ("truth", truth), ("candidates", cands), ("records", recs)]:
        df.to_parquet(out / f"{name}.parquet", index=False)
    zpath = config.DATA / f"error_pack_{a.tag}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:      # parquet is already compressed
        for p in sorted(out.glob("*.parquet")):
            z.write(p, f"error_pack_{a.tag}/{p.name}")
    print(f"{len(s1):,} S1 | {len(scores):,} scored pairs | {len(truth):,} true pairs | "
          f"{len(recs):,} records -> {zpath} ({zpath.stat().st_size / 1e6:.0f} MB)")

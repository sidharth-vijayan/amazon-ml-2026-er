"""End-to-end runner (owner: Sidharth). Each stage is cached in data/interim/; --redo recomputes.

Train and validate (dev pack on any laptop, full train on the 24 GB machine):
    python -m ber.pipeline train --split dev --tag v0
Predict the test set and write validated submission files:
    python -m ber.pipeline predict --split test --tag v0            # uses the recipe chosen on validation
    python -m ber.pipeline predict --split test --tag v0 --decide ef
Every train run appends a line to experiments/results.jsonl.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
import psutil

from . import config, decide
from .blocking import generate_candidates
from .evaluate import blocking_report, report
from .features import compute_features
from .io_utils import load, run_validator, write_submission
from .model import add_labels, load_model, orphan_keep, predict, train
from .normalize import normalize_records
from .split import is_val, sample_mask

TEST_MIX = {"India": 0.47, "US": 0.38, "France": 0.15}
# EDA confirmed every S2/S3 record belongs to at most one S1, so "o2o" (one-to-one) is safe.
STAGE_LOG: dict = {}          # stage -> {"sec": ..., "rss_gb": ...}, written to results.jsonl


def _rss_gb() -> float:
    """Current memory use of this process in GB."""
    return round(psutil.Process().memory_info().rss / 1e9, 2)


def _peak_gb() -> float:
    """Peak memory of this process so far in GB (Windows peak working set; elsewhere current RSS)."""
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 1e9, 2)


RECIPES = ["t:0.3", "t:0.4", "t:0.5", "t:0.6", "o2o+t:0.3", "o2o+t:0.4", "o2o+t:0.5", "o2o+t:0.6", "ef", "o2o+ef", "efx", "o2o+efx"]


def _stage(split: str, name: str, fn, redo: set) -> pd.DataFrame:
    """Load a cached stage output, or compute and cache it."""
    path = config.interim(split, name)
    if path.exists() and name not in redo:
        print(f"[{name}] cached: {path.name}")
        return pd.read_parquet(path)
    t = time.time()
    df = fn()
    df.to_parquet(path, index=False)
    STAGE_LOG[name] = {"sec": round(time.time() - t), "rss_gb": _rss_gb(), "peak_gb": _peak_gb(), "rows": len(df)}
    print(f"[{name}] {len(df):,} rows in {time.time() - t:.0f}s, memory now {_rss_gb()} GB, peak so far {_peak_gb()} GB")
    return df


def _upstream(split: str, redo: set, sample: float = 1.0):
    """Run or load normalize -> blocking -> features. Blocking always sees ALL records (real density);
    with sample < 1, features are built only for that share of S1 entities (fits full train in RAM)."""
    norm = _stage(split, "norm", lambda: normalize_records(load(split, "records")), redo)
    if "norm" in redo:
        redo = redo | {"candidates"}
    cands = _stage(split, "candidates", lambda: generate_candidates(norm), redo)
    if "candidates" in redo:
        redo = redo | {"features"}
    fc = cands[sample_mask(cands["s1_rid"].to_numpy(), sample)] if sample < 1 else cands
    feats = _stage(split, "features", lambda: compute_features(fc, norm), redo)
    return norm, cands, feats


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def run_train(split: str, tag: str, redo: set, sample: float = 1.0) -> None:
    """Build features, train on folds 1-4, evaluate every decision recipe on fold 0, save the model."""
    norm, cands, feats = _upstream(split, redo, sample)
    gt = load(split, "gt")
    s1 = norm.loc[norm["src"] == 1, ["rid", "country"]]
    if sample < 1:
        s1 = s1[sample_mask(s1["rid"].to_numpy(), sample)]
    val_s1 = s1[is_val(s1["rid"].to_numpy())]
    drop = float(os.environ.get("BER_ORPHAN_DROP", "0"))
    if drop:   # S1 entities removed by the orphan simulation are not scored (see model.train)
        val_s1 = val_s1[orphan_keep(val_s1["rid"].to_numpy(), drop)]
    blk = blocking_report(cands, gt, val_s1["rid"].to_numpy())
    print("blocking (val):", json.dumps(blk))

    df = add_labels(feats, gt)
    t = time.time()
    booster = train(df, norm=norm)
    STAGE_LOG["train"] = {"sec": round(time.time() - t), "rss_gb": _rss_gb(), "peak_gb": _peak_gb(), "rows": len(df)}
    config.MODELS.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(config.MODELS / tag / "model.json"))

    scores = booster.validation_scores
    scores.to_parquet(config.MODELS / tag / "val_scores.parquet", index=False)   # fold-0 probs for error analysis
    results = {r: report(decide.apply(scores, r), gt, val_s1, TEST_MIX) for r in RECIPES}
    if booster.reused_validation_scores is not None:   # BER_STAGE1_FROM: the reused model on the same pairs
        booster.reused_validation_scores.to_parquet(config.MODELS / tag / "val_scores_reused.parquet", index=False)
        for r in ["ef", "o2o+ef"]:
            m = report(decide.apply(booster.reused_validation_scores, r), gt, val_s1, TEST_MIX)
            print(f"reused model  {r:7s} f05={m['f05']:.5f} P={m['precision_micro']:.4f} R={m['recall_micro']:.4f}")
    for r, m in sorted(results.items(), key=lambda x: -x[1]["f05"]):
        print(f"{r:12s} f05={m['f05']:.5f} P={m['precision_micro']:.4f} R={m['recall_micro']:.4f} "
              f"singletons={m['f05_singletons']:.4f}")
    best = max(results, key=lambda r: results[r]["f05"])
    (config.MODELS / tag / "recipe.json").write_text(json.dumps({"recipe": best}))

    line = {"time": time.strftime("%Y-%m-%d %H:%M"), "tag": tag, "split": split, "commit": _commit(),
            "blocking": blk, "best_recipe": best, "val": results[best], "n_features": len(booster.stage2.feature_name()),
            "stages": STAGE_LOG, "peak_rss_gb": _peak_gb()}
    log = config.RESULTS
    log.parent.mkdir(exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(line) + "\n")
    print(f"best: {best} f05={results[best]['f05']:.5f} -> logged to {log}")


def run_predict(split: str, tag: str, recipe: str, redo: set) -> None:
    """Score every candidate, apply the decision recipe, write and validate the submission files."""
    norm, cands, feats = _upstream(split, redo)
    booster = load_model(str(config.MODELS / tag / "model.json"))
    recipe_path = config.MODELS / tag / "recipe.json"
    if not recipe_path.exists():
        recipe_path = config.MODELS / f"lgbm_{tag}.json"
    recipe = recipe or json.loads(recipe_path.read_text())["recipe"]
    t = time.time()
    scores = predict(booster, feats, norm=norm)
    scores.to_parquet(config.MODELS / tag / f"{split}_scores.parquet", index=False)   # re-decide without re-scoring
    matches = decide.apply(scores, recipe)
    STAGE_LOG["predict+decide"] = {"sec": round(time.time() - t), "rss_gb": _rss_gb(), "peak_gb": _peak_gb(), "rows": len(scores)}
    out = config.OUTPUT / f"{split}_{tag}"
    # the scored pairs are the candidate set (fewer than `cands` when BER_CAND_TRIM filters at stage 1)
    write_submission(norm[["rid", "entity_id", "src"]], matches, scores[["s1_rid", "cand_rid"]], out)
    print(f"recipe {recipe}: {len(matches):,} matched pairs")
    if split == "test":
        print("validator:", "PASS" if run_validator(out) else "FAILED or not run")
    if "prob_also" in scores:   # BER_ALSO_STAGE2: also write the logit blend of both stage-2 models
        key = ["s1_rid", "cand_rid"]
        w = float(os.environ.get("BER_BLEND_W", "0.5"))   # weight of this model's stage 2
        blend = blend_scores([scores[key + ["prob"]], scores[key + ["prob_also"]].rename(columns={"prob_also": "prob"})],
                             [w, 1 - w])
        blend_out = config.OUTPUT / f"{split}_{tag}_blend"
        write_submission(norm[["rid", "entity_id", "src"]], decide.apply(blend, recipe), blend[key], blend_out)
        if split == "test":
            print("blend validator:", "PASS" if run_validator(blend_out) else "FAILED or not run")
    line = {"time": time.strftime("%Y-%m-%d %H:%M"), "cmd": "predict", "tag": tag, "split": split,
            "commit": _commit(), "recipe": recipe, "stages": STAGE_LOG, "n_matches": len(matches)}
    with open(config.RESULTS, "a") as f:
        f.write(json.dumps(line) + "\n")
    print("stage times:", json.dumps(STAGE_LOG))


def blend_scores(parts: list[pd.DataFrame], weights: list[float] | None = None) -> pd.DataFrame:
    """Weighted mean (default: plain mean) of the models' logits over the same scored pairs.

    Each part has s1_rid, cand_rid, prob; the pairs come from the first part and must all be in the others.
    """
    key = ["s1_rid", "cand_rid"]
    base = parts[0][key]
    logits = []
    for part in parts:
        p = base.merge(part, on=key, how="left", validate="one_to_one")["prob"]
        if p.isna().any():
            raise ValueError("models to blend must have scored exactly the same pairs")
        p = np.clip(p.to_numpy(np.float64), 1e-6, 1 - 1e-6)
        logits.append(np.log(p / (1 - p)))
    w = np.full(len(parts), 1 / len(parts)) if weights is None else np.asarray(weights, np.float64) / np.sum(weights)
    return base.assign(prob=(1 / (1 + np.exp(-np.tensordot(w, logits, axes=1)))).astype(np.float32))


def run_blend(split: str, tags: list[str], tag: str, recipe: str | None, weights: list[float] | None = None) -> None:
    """Blend saved {split}_scores of several models (same candidate pairs), decide and write the submission.

    A score file with a prob_also column (BER_ALSO_STAGE2) counts as two models, so a blend written by predict
    can be re-decided with other weights without re-scoring.

    On fold 0, averaging two two-stage models' logits scored above either model (full_v5 0.97424, runA
    0.97437, blend 0.97446).
    """
    key = ["s1_rid", "cand_rid"]
    parts = []
    for t in tags:
        sc = pd.read_parquet(config.MODELS / t / f"{split}_scores.parquet")
        parts.append(sc[key + ["prob"]])
        if "prob_also" in sc:
            parts.append(sc[key + ["prob_also"]].rename(columns={"prob_also": "prob"}))
    scores = blend_scores(parts, weights)
    recipe = recipe or json.loads((config.MODELS / tags[0] / "recipe.json").read_text())["recipe"]
    matches = decide.apply(scores, recipe)
    out = config.OUTPUT / f"{split}_{tag}"
    write_submission(load(split, "records", ["rid", "entity_id", "src"]), matches, scores[["s1_rid", "cand_rid"]], out)
    print(f"blend of {tags} ({len(parts)} models, weights {weights or 'equal'}), recipe {recipe}: {len(matches):,} matched pairs over {len(scores):,} candidates")
    if split == "test":
        print("validator:", "PASS" if run_validator(out) else "FAILED or not run")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict", "blend"])
    ap.add_argument("--tags", default="", help="blend only: comma list of model tags whose saved scores to average")
    ap.add_argument("--weights", default="", help="blend only: comma list of logit weights (default: equal)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--decide", default=None, help="decision recipe for predict, e.g. 'o2o+ef'")
    ap.add_argument("--redo", default="", help="comma list of stages to recompute: norm,candidates,features")
    ap.add_argument("--sample", type=float, default=1.0, help="train only: share of S1 entities to build features for")
    a = ap.parse_args()
    redo = {s for s in a.redo.split(",") if s}
    if a.cmd == "train":
        run_train(a.split, a.tag, redo, a.sample)
    elif a.cmd == "blend":
        run_blend(a.split, [t for t in a.tags.split(",") if t], a.tag, a.decide,
                  [float(w) for w in a.weights.split(",") if w] or None)
    else:
        run_predict(a.split, a.tag, a.decide, redo)

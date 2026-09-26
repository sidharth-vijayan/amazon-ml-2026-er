"""Fast learned stage-0 candidate pruning using only blocking-time signals.

Train: python -m ber.pruner train --split dev --tag stage0_v1
Audit: python -m ber.pruner evaluate --split mid --tag stage0_v1
Apply in the regular blocking pipeline by setting BER_PRUNER_TAG=stage0_v1.
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from . import config
from .evaluate import blocking_report
from .io_utils import load
from .split import fold_of, is_val

NAME_SCORES = ("name_ratio", "name_tset", "name_partial")
NUMBER_SCORES = ("num_jaccard", "num_nested", "num_shared", "num_s1_share",
                 "num_cand_share", "num_exact")
CHUNK = 100_000
PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=15,
              min_data_in_leaf=200, max_bin=63, lambda_l2=2.0,
              seed=config.SEED, verbose=-1, num_threads=0)


def model_path(tag: str):
    """Return the ignored on-disk path for one candidate-pruner model."""
    if not tag or not tag.replace("_", "").replace("-", "").isalnum():
        raise ValueError("pruner tag must contain only letters, digits, _ or -")
    return config.MODELS / f"pruner_{tag}.txt"


def _number_features(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Measure overlap and containment for aligned normalized number strings."""
    out = np.zeros((len(left), len(NUMBER_SCORES)), np.float32)
    for i, (a, b) in enumerate(zip(left, right)):
        if not a or not b:
            continue
        sa, sb = set(a.split()), set(b.split())
        shared = len(sa & sb)
        out[i] = (shared / len(sa | sb), sa <= sb or sb <= sa, shared,
                  shared / len(sa), shared / len(sb), sa == sb)
    return out


def cheap_features(cands: pd.DataFrame, norm: pd.DataFrame,
                   step: int = CHUNK) -> pd.DataFrame:
    """Build bounded, country-neutral stage-0 features without full pair features."""
    pass_cols = sorted(c for c in cands if c.startswith("p_"))
    phon = "name_phon" in norm              # script-independent name key (ber.translit), when available
    cols = [*pass_cols, "block_score", *NAME_SCORES, *NUMBER_SCORES, *(["phon_ratio"] if phon else [])]
    if cands.empty:
        return pd.DataFrame({col: np.array([], np.float32) for col in cols})
    name_col = "name_core" if "name_core" in norm else "name_norm"
    look = norm.set_index("rid")[[name_col, "addr_numbers", *(["name_phon"] if phon else [])]]
    if not look.index.is_unique:
        raise ValueError("norm contains duplicate rid values")
    out = {col: np.empty(len(cands), np.float32) for col in cols}
    for start in range(0, len(cands), step):
        end = min(start + step, len(cands))
        part = cands.iloc[start:end]
        sids, cids = part["s1_rid"].to_numpy(), part["cand_rid"].to_numpy()
        left = look.reindex(sids).fillna("")
        right = look.reindex(cids).fillna("")
        names_a = left[name_col].astype(str).to_numpy()
        names_b = right[name_col].astype(str).to_numpy()
        for col, scorer in (("name_ratio", fuzz.ratio),
                            ("name_tset", fuzz.token_set_ratio),
                            ("name_partial", fuzz.partial_ratio)):
            values = process.cpdist(names_a.tolist(), names_b.tolist(), scorer=scorer,
                                    workers=-1, dtype=np.float32)
            values[(names_a == "") | (names_b == "")] = 0
            out[col][start:end] = values
        if phon:
            pa = left["name_phon"].astype(str).str.replace(" ", "", regex=False).to_numpy()
            pb = right["name_phon"].astype(str).str.replace(" ", "", regex=False).to_numpy()
            values = process.cpdist(pa.tolist(), pb.tolist(), scorer=fuzz.ratio, workers=-1, dtype=np.float32)
            values[(pa == "") | (pb == "")] = 0
            out["phon_ratio"][start:end] = values
        nums = _number_features(left["addr_numbers"].astype(str).to_numpy(),
                                right["addr_numbers"].astype(str).to_numpy())
        for j, col in enumerate(NUMBER_SCORES):
            out[col][start:end] = nums[:, j]
        for col in pass_cols:
            out[col][start:end] = part[col].to_numpy(np.float32)
        out["block_score"][start:end] = part["block_score"].to_numpy(np.float32)
    return pd.DataFrame(out, copy=False)


def labels_for(cands: pd.DataFrame, truth: pd.DataFrame) -> np.ndarray:
    """Align binary truth labels with candidate row order."""
    hits = truth[["s1_rid", "cand_rid"]].assign(label=np.int8(1))
    joined = cands[["s1_rid", "cand_rid"]].merge(
        hits, on=["s1_rid", "cand_rid"], how="left", sort=False)
    return joined["label"].fillna(0).to_numpy(np.int8)


def fit_pruner(cands: pd.DataFrame, features: pd.DataFrame,
               truth: pd.DataFrame, rounds: int = 250) -> lgb.Booster:
    """Tune rounds on fold 1, then fit a tiny model on folds 1-4 only."""
    folds = fold_of(cands["s1_rid"].to_numpy())
    labels = labels_for(cands, truth)
    valid = folds == 1
    fit = (folds != config.VAL_FOLD) & ~valid
    train_set = lgb.Dataset(features.loc[fit], label=labels[fit])
    valid_set = lgb.Dataset(features.loc[valid], label=labels[valid],
                            reference=train_set)
    first = lgb.train(PARAMS, train_set,
                      rounds, valid_sets=[valid_set],
                      callbacks=[lgb.early_stopping(25), lgb.log_evaluation(50)])
    train = folds != config.VAL_FOLD
    print(f"stage 0: {train.sum():,} train pairs, {len(features.columns)} cheap features, "
          f"{first.best_iteration} rounds")
    return lgb.train(PARAMS, lgb.Dataset(features.loc[train], label=labels[train]),
                     first.best_iteration)


def score_pruner(booster: lgb.Booster, features: pd.DataFrame,
                 step: int = 1_000_000) -> np.ndarray:
    """Score candidate chunks using the model's saved feature order."""
    result = np.empty(len(features), np.float32)
    cols = booster.feature_name()
    for start in range(0, len(features), step):
        end = min(start + step, len(features))
        result[start:end] = booster.predict(features.iloc[start:end][cols],
                                            num_threads=0).astype(np.float32)
    return result


def select_candidates(cands: pd.DataFrame, scores: np.ndarray,
                      top_k: int, top_m: int) -> pd.DataFrame:
    """Keep pairs ranking in both the S1 top-k and candidate-record top-m."""
    if top_k < 1 or top_m < 1 or len(cands) != len(scores):
        raise ValueError("positive top_k/top_m and one score per pair are required")
    if cands.empty:
        return cands.copy()
    p = pd.Series(np.asarray(scores, np.float32))
    s1 = cands["s1_rid"].to_numpy(np.int64)
    cand = cands["cand_rid"].to_numpy(np.int64)
    s_rank = p.groupby(s1, sort=False).rank(ascending=False, method="first").to_numpy()
    c_rank = p.groupby(cand, sort=False).rank(ascending=False, method="first").to_numpy()
    return cands.loc[(s_rank <= top_k) & (c_rank <= top_m)].reset_index(drop=True)


def evaluate_grid(cands: pd.DataFrame, scores: np.ndarray, truth: pd.DataFrame,
                  norm: pd.DataFrame) -> None:
    """Print held-out recall loss and candidate volume for stage-0 rank caps."""
    val = norm.loc[(norm["src"] == 1) & is_val(norm["rid"].to_numpy()), "rid"].to_numpy()
    baseline = blocking_report(cands, truth, val)
    print(f"baseline: recall={baseline['pair_recall']:.6f}, "
          f"candidates/S1={baseline['cands_per_s1_mean']:.3f}")
    for k in (8, 10, 12, 15):
        for m in (1, 2, 3):
            selected = select_candidates(cands, scores, k, m)
            report = blocking_report(selected, truth, val)
            print(f"k={k:2d} m={m}: recall={report['pair_recall']:.6f} "
                  f"loss={baseline['pair_recall'] - report['pair_recall']:.6f} "
                  f"candidates/S1={report['cands_per_s1_mean']:.3f} "
                  f"pairs={len(selected):,}")


def run(cmd: str, split: str, tag: str) -> None:
    """Train or audit a saved model and print stage-0 throughput."""
    cands, norm, truth = (load(split, stage) for stage in ("candidates", "norm", "gt"))
    start = time.perf_counter()
    features = cheap_features(cands, norm)
    elapsed = time.perf_counter() - start
    print(f"stage-0 features: {elapsed:.1f}s, "
          f"{elapsed * 1_000_000 / max(len(cands), 1):.2f}s/million pairs")
    path = model_path(tag)
    if cmd == "train":
        booster = fit_pruner(cands, features, truth)
        path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(path))
        print(f"saved {path}")
    else:
        booster = lgb.Booster(model_file=str(path))
    start = time.perf_counter()
    scores = score_pruner(booster, features)
    elapsed = time.perf_counter() - start
    print(f"stage-0 predict: {elapsed:.1f}s, "
          f"{elapsed * 1_000_000 / max(len(cands), 1):.2f}s/million pairs")
    start = time.perf_counter()
    selected = select_candidates(cands, scores, 10, 3)
    elapsed = time.perf_counter() - start
    print(f"stage-0 select k=10 m=3: {elapsed:.1f}s, "
          f"{elapsed * 1_000_000 / max(len(cands), 1):.2f}s/million pairs, "
          f"{len(selected):,} kept")
    evaluate_grid(cands, scores, truth, norm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("train", "evaluate"))
    parser.add_argument("--split", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    run(args.cmd, args.split, args.tag)

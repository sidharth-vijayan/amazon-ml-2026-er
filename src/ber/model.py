"""Two-stage LightGBM matcher with out-of-fold context and isotonic calibration.

The public contract remains add_labels(feats, gt), train(df), and predict(model,
feats). The optional ``norm`` argument supplies sibling name/address evidence.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.isotonic import IsotonicRegression

from . import config
from .split import fold_of, sample_mask

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=127,
              min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, seed=config.SEED,
              verbose=-1, num_threads=0)
PREDICT_CHUNK = 5_000_000


def feature_cols(df: pd.DataFrame) -> list[str]:
    """Return numeric model input columns by their stable f_ prefix."""
    return [c for c in df if c.startswith("f_")]


def add_labels(feats: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Label a candidate pair 1 exactly when it appears in ground truth."""
    labels = gt[["s1_rid", "cand_rid"]].assign(label=np.int8(1))
    out = feats.merge(labels, on=["s1_rid", "cand_rid"], how="left")
    out["label"] = out["label"].fillna(0).astype(np.int8)
    return out


def _fit(df: pd.DataFrame, cols: list[str], fit_mask: np.ndarray,
         valid_mask: np.ndarray, rounds: int, params: dict = PARAMS) -> lgb.Booster:
    """Fit one unweighted binary LightGBM with early stopping on held-out rows."""
    train_set = lgb.Dataset(df.loc[fit_mask, cols], label=df.loc[fit_mask, "label"])
    valid_set = lgb.Dataset(df.loc[valid_mask, cols], label=df.loc[valid_mask, "label"],
                            reference=train_set)
    return lgb.train(params, train_set, rounds, valid_sets=[valid_set],
                     callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)])


def _predict_booster(booster: lgb.Booster, feats: pd.DataFrame,
                     chunk: int = PREDICT_CHUNK,
                     num_iteration: int | None = None) -> np.ndarray:
    """Predict a booster in bounded chunks without a second full feature copy."""
    result = np.empty(len(feats), np.float32)
    cols = booster.feature_name()
    for start in range(0, len(feats), chunk):
        end = min(start + chunk, len(feats))
        result[start:end] = booster.predict(feats.iloc[start:end][cols],
                                             num_threads=0,
                                             num_iteration=num_iteration).astype(np.float32)
    return result


def _top_two(ids: np.ndarray, ranks: np.ndarray,
             keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map each key to its highest and second-highest scored record IDs."""
    top = pd.DataFrame({"key": keys, "rid": ids, "rank": ranks})
    first = top.loc[top["rank"] == 1].set_index("key")["rid"]
    second = top.loc[top["rank"] == 2].set_index("key")["rid"]
    first_ids = pd.Series(keys).map(first).fillna(0).to_numpy(np.int64)
    second_ids = pd.Series(keys).map(second).fillna(0).to_numpy(np.int64)
    return first_ids, second_ids


def _sibling_scores(cids: np.ndarray, sibling_ids: np.ndarray,
                    norm: pd.DataFrame | None, col: str,
                    chunk: int = 200_000) -> np.ndarray:
    """Score each candidate against its strongest other sibling on one text field."""
    result = np.zeros(len(cids), np.float32)
    if norm is None or col not in norm or not len(cids):
        return result
    look = norm.set_index("rid")[col]
    for start in range(0, len(cids), chunk):
        end = min(start + chunk, len(cids))
        a = look.reindex(cids[start:end]).fillna("").astype(str).to_numpy()
        b = look.reindex(sibling_ids[start:end]).fillna("").astype(str).to_numpy()
        values = process.cpdist(a.tolist(), b.tolist(), scorer=fuzz.token_set_ratio,
                                workers=-1, dtype=np.float32)
        values[(a == "") | (b == "")] = 0
        result[start:end] = values
    return result


SIBLING_COLS = ["f_ctx2_addr_any", "f_ctx2_addr_same", "f_ctx2_name_any", "f_ctx2_name_same",
                "f_ctx2_nums_any", "f_ctx2_nums_same", "f_ctx2_n_any", "f_ctx2_n_same"]


def sibling_evidence(feats: pd.DataFrame, probabilities: np.ndarray, norm: pd.DataFrame | None,
                     conf: float = 0.5, chunk: int = 4_000_000) -> pd.DataFrame:
    """Compare each candidate with ALL other confident candidates of its S1 (stage-1 prob >= conf).

    The records of one business inside one source are near-copies of the same corrupted text: the same
    inserted house number ("HN 786"), the same typo'd street number ("252" for "2520"), the same name
    variant. So agreeing with a confident sibling from the same source is strong evidence for a pair (and a
    different inserted number is evidence against). For each pair: best address / name token-set score and
    exact house-number agreement against any confident sibling and against same-source ones, plus counts.
    """
    n = len(feats)
    out = {c: np.zeros(n, np.float32) for c in SIBLING_COLS}
    if norm is None or not n or not {"addr_norm", "name_norm", "addr_numbers"} <= set(norm.columns):
        return pd.DataFrame(out, index=feats.index)
    sids = feats["s1_rid"].to_numpy(np.int64)
    cids = feats["cand_rid"].to_numpy(np.int64)
    sure = np.flatnonzero(np.asarray(probabilities) >= conf)
    pairs = pd.DataFrame({"s1": sids, "i": np.arange(n)}).merge(pd.DataFrame({"s1": sids[sure], "j": sure}), on="s1")
    pairs = pairs[pairs["i"].to_numpy() != pairs["j"].to_numpy()]
    i, j = pairs["i"].to_numpy(), pairs["j"].to_numpy()
    del pairs
    frame = pd.DataFrame({"i": i, "same": (cids[i] // 10**10) == (cids[j] // 10**10)})
    rids = norm["rid"].to_numpy()
    for col, key in (("addr_norm", "addr"), ("name_norm", "name"), ("addr_numbers", "nums")):
        look = pd.Series(norm[col].to_numpy(), index=rids)
        vals = np.zeros(len(i), np.float32)
        for start in range(0, len(i), chunk):
            a = look.reindex(cids[i[start:start + chunk]]).fillna("").astype(str).to_numpy()
            b = look.reindex(cids[j[start:start + chunk]]).fillna("").astype(str).to_numpy()
            if key == "nums":
                v = ((a == b) & (a != "")).astype(np.float32) * 100
            else:
                v = process.cpdist(a.tolist(), b.tolist(), scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)
                v[(a == "") | (b == "")] = 0
            vals[start:start + chunk] = v
        frame[key] = vals
    for scope, part in (("any", frame), ("same", frame[frame["same"].to_numpy()])):
        g = part.groupby("i")
        best = g[["addr", "name", "nums"]].max()
        at = best.index.to_numpy()
        for key in ("addr", "name", "nums"):
            out[f"f_ctx2_{key}_{scope}"][at] = best[key].to_numpy(np.float32)
        out[f"f_ctx2_n_{scope}"][at] = g.size().to_numpy(np.float32)
    return pd.DataFrame(out, index=feats.index)


def context_features(feats: pd.DataFrame, probabilities: np.ndarray,
                     norm: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compare each pair with competitors of its S1 and candidate record."""
    if len(feats) != len(probabilities):
        raise ValueError("one probability is required per candidate pair")
    p = pd.Series(np.asarray(probabilities, np.float32))
    if p.empty:
        return pd.DataFrame(index=feats.index)
    sids = feats["s1_rid"].to_numpy(np.int64)
    cids = feats["cand_rid"].to_numpy(np.int64)
    gs = p.groupby(sids, sort=False)
    gc = p.groupby(cids, sort=False)
    s_rank = gs.rank(ascending=False, method="first").to_numpy(np.float32)
    c_rank = gc.rank(ascending=False, method="first").to_numpy(np.float32)
    s_best = gs.transform("max").to_numpy(np.float32)
    c_best = gc.transform("max").to_numpy(np.float32)
    c_second = p.where(c_rank == 2).groupby(cids, sort=False).transform("max")
    # transform on the masked series returns its own group index; singleton groups have NaN.
    c_second = c_second.fillna(0).to_numpy(np.float32)
    s_high = pd.Series((probabilities > 0.5).astype(np.int8)).groupby(sids, sort=False).transform("sum")
    first, second = _top_two(cids, s_rank, sids)
    sibling_ids = np.where(s_rank == 1, second, first)
    context = pd.DataFrame({
        "f_ctx_s1_rank": s_rank,
        "f_ctx_s1_gap": np.asarray(probabilities, np.float32) - s_best,
        "f_ctx_s1_above_half": s_high.to_numpy(np.float32),
        "f_ctx_cand_rank": c_rank,
        "f_ctx_cand_gap": np.asarray(probabilities, np.float32) - c_best,
        "f_ctx_cand_margin": c_best - c_second,
        "f_ctx_sibling_name": _sibling_scores(cids, sibling_ids, norm, "name_core"),
        "f_ctx_sibling_addr": _sibling_scores(cids, sibling_ids, norm, "addr_norm"),
    })
    context.index = feats.index
    if os.environ.get("BER_CTX_V2", "") == "1":   # sibling evidence (v6s2 models were trained with it)
        context = pd.concat([context, sibling_evidence(feats, probabilities, norm)], axis=1)
    return context


def calibration_bins(probabilities: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Summarize predicted and actual match rates in 20 equal-width bins."""
    p = np.asarray(probabilities, np.float32)
    y = np.asarray(labels, np.int8)
    idx = np.minimum((p * 20).astype(np.int8), 19)
    frame = pd.DataFrame({"bin": idx, "prob": p, "label": y})
    return frame.groupby("bin", observed=True).agg(
        n=("label", "size"), predicted=("prob", "mean"), actual=("label", "mean"))


@dataclass
class TwoStageModel:
    """Four stage-1 fold models, one stage-2 model and optional isotonic curve."""

    stage1: list[lgb.Booster]
    stage2: lgb.Booster
    iso_x: np.ndarray | None = None
    iso_y: np.ndarray | None = None
    validation_scores: pd.DataFrame | None = None
    reused_validation_scores: pd.DataFrame | None = None   # set by BER_STAGE1_FROM training (not saved)

    def save_model(self, path: str) -> None:
        """Save every model and calibration curve under the requested model directory."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        for fold, booster in enumerate(self.stage1, start=1):
            booster.save_model(str(target.parent / f"stage1_leave_{fold}.txt"))
        self.stage2.save_model(str(target.parent / "stage2.txt"))
        target.write_text(json.dumps({"kind": "two_stage", "n_stage1": len(self.stage1),
                                      "iso_x": self.iso_x.tolist() if self.iso_x is not None else None,
                                      "iso_y": self.iso_y.tolist() if self.iso_y is not None else None}))


def load_model(path: str) -> TwoStageModel | lgb.Booster:
    """Load a two-stage manifest or an older single-stage LightGBM model."""
    target = Path(path)
    if not target.exists():
        legacy = target.parent.parent / f"lgbm_{target.parent.name}.txt"
        return lgb.Booster(model_file=str(legacy))
    meta = json.loads(target.read_text())
    return TwoStageModel(
        [lgb.Booster(model_file=str(target.parent / f"stage1_leave_{fold}.txt"))
         for fold in range(1, meta["n_stage1"] + 1)],
        lgb.Booster(model_file=str(target.parent / "stage2.txt")),
        np.asarray(meta["iso_x"], np.float32) if meta["iso_x"] is not None else None,
        np.asarray(meta["iso_y"], np.float32) if meta["iso_y"] is not None else None,
    )


def orphan_keep(s1_rid: np.ndarray, drop: float) -> np.ndarray:
    """False for pairs of the stable `drop` share of S1 entities removed by BER_ORPHAN_DROP."""
    return sample_mask(s1_rid, 1 - drop)


def _calibrate(p: np.ndarray, x: np.ndarray | None,
               y: np.ndarray | None) -> np.ndarray:
    """Interpolate a fitted isotonic curve, or leave predictions unchanged."""
    return np.interp(p, x, y).astype(np.float32) if x is not None else p


def train(df: pd.DataFrame, rounds: int = 3000,
          norm: pd.DataFrame | None = None) -> TwoStageModel:
    """Fit four stage-1 OOF models, context model, and held-out calibrator.

    BER_STAGE1_LR overrides the stage-1 learning rate (default 0.05): on full train every stage-1
    model was still improving at 3000 rounds, while stage 2 had flattened.
    BER_STAGE1_FROM=<tag> reuses that model's stage-1 fold models instead of fitting them (same
    features and folds), so only stage 2 and the calibration are refit.
    BER_ORPHAN_DROP=<share> removes the pairs of a stable share of S1 entities (all folds) before the
    stage-2 context is built. Test has about twice as many unmatched S2/S3 records per S1 as train;
    removing S1s turns their true records into such orphans, which then only compete for other S1s.
    Validation and calibration use the reduced fold 0 as well, so they see test-like competition.
    """
    cols = feature_cols(df)
    params1 = {**PARAMS, "learning_rate": float(os.environ.get("BER_STAGE1_LR", PARAMS["learning_rate"]))}
    reuse = os.environ.get("BER_STAGE1_FROM", "")
    old_model = load_model(str(config.MODELS / reuse / "model.json")) if reuse else None
    reused = old_model.stage1 if reuse else None
    folds = fold_of(df["s1_rid"].to_numpy())
    labels = df["label"].to_numpy(np.int8)
    oof = np.empty(len(df), np.float32)
    stage1 = []
    val = folds == config.VAL_FOLD
    for held in range(1, config.N_FOLDS):
        mask = folds == held
        fit = (~val) & (~mask)
        print(f"stage 1: leave out fold {held} ({mask.sum():,} pairs)" + (f", reused from {reuse}" if reuse else ""))
        booster = reused[held - 1] if reused else _fit(df, cols, fit, mask, rounds, params1)
        oof[mask] = _predict_booster(booster, df.loc[mask, cols])
        stage1.append(booster)
    oof[val] = 0
    for booster in stage1:
        oof[val] += _predict_booster(booster, df.loc[val, cols]) / len(stage1)
    drop = float(os.environ.get("BER_ORPHAN_DROP", "0"))
    if drop:
        keep = orphan_keep(df["s1_rid"].to_numpy(), drop)
        print(f"orphan simulation: removing the pairs of {drop:.0%} of S1 entities ({(~keep).sum():,} pairs)")
        df, oof, labels, val = df.loc[keep], oof[keep], labels[keep], val[keep]
    print("building stage-2 context")
    context = context_features(df, oof, norm)
    all_cols = cols + list(context.columns)
    stage2_frame = pd.concat([df[cols], context], axis=1)
    stage2_frame["label"] = labels
    stage2 = _fit(stage2_frame, all_cols, ~val, val, rounds)
    raw = _predict_booster(stage2, stage2_frame.loc[val, all_cols])
    bins = calibration_bins(raw, labels[val])
    print("stage-2 calibration bins:")
    print(bins.to_string())
    busy = bins[(bins["n"] >= 100) & (bins["predicted"] >= 0.05)
                & (bins["predicted"] <= 0.95)]
    needs_iso = bool(((busy["predicted"] - busy["actual"]).abs() > 0.02).any())
    iso_x = iso_y = None
    calibrated = raw.copy()
    if needs_iso:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw, labels[val])
        iso_x = iso.X_thresholds_.astype(np.float32)
        iso_y = iso.y_thresholds_.astype(np.float32)
        # Cross-fit the displayed validation probabilities across two S1 groups.
        v_sids = df.loc[val, "s1_rid"].to_numpy(np.int64)
        side = (v_sids % 2) == 0
        if side.any() and (~side).any() and labels[val][side].sum() and labels[val][~side].sum():
            for held_side in (False, True):
                fit = side != held_side
                local = IsotonicRegression(out_of_bounds="clip").fit(raw[fit], labels[val][fit])
                calibrated[side == held_side] = local.predict(raw[side == held_side]).astype(np.float32)
        print("isotonic calibration fitted on fold 0; validation uses cross-fit curve")
    else:
        print("isotonic calibration skipped: busy-bin error <= 0.02")
    ids = df.loc[val, ["s1_rid", "cand_rid"]].reset_index(drop=True)
    ids["prob"] = calibrated
    model = TwoStageModel(stage1, stage2, iso_x, iso_y, ids)
    if old_model is not None:   # A/B on the same pairs and context: the reused model's own stage 2 + calibration
        old_raw = _predict_booster(old_model.stage2, stage2_frame.loc[val])
        model.reused_validation_scores = ids.assign(prob=_calibrate(old_raw, old_model.iso_x, old_model.iso_y))
    return model


def predict(booster: TwoStageModel | lgb.Booster, feats: pd.DataFrame,
            norm: pd.DataFrame | None = None,
            stage1_models: int | None = None,
            stage1_iterations: int | None = None,
            cand_trim: float | None = None) -> pd.DataFrame:
    """Predict calibrated pair probabilities with every stage-one tree (as in training).

    Stage 2 was trained on context built from all stage-one trees, so capping them at test time
    shifts its inputs: on full_v3 validation a 500-tree cap scored 0.9513 vs 0.9540 with all trees.
    BER_STAGE1_ITERATIONS=N caps the trees only when speed matters more (0 = all).

    cand_trim (BER_CAND_TRIM, default 0 = off) makes stage 1 the last candidate filter: pairs whose
    stage-1 probability is below it are dropped before the stage-2 context is built, and only the
    remaining pairs are returned (they are the candidate set). On full_v5 validation a trim of 0.01
    cut 7.9 -> 3.8 candidates per S1 with no F0.5 change (0.97424 both; 0.001 gave 4.5 per S1) and
    pair recall 0.9542 -> 0.9538: the removed pairs are never selected by the decision step.
    """
    trim = cand_trim if cand_trim is not None else float(os.environ.get("BER_CAND_TRIM", "0"))
    p_also = None
    if isinstance(booster, lgb.Booster):
        p = _predict_booster(booster, feats)
    else:
        n_first = (stage1_models if stage1_models is not None else
                   int(os.environ.get("BER_STAGE1_MODELS", len(booster.stage1))))
        n_rounds = (stage1_iterations if stage1_iterations is not None else
                    int(os.environ.get("BER_STAGE1_ITERATIONS", "0")))
        if not 1 <= n_first <= len(booster.stage1) or n_rounds < 0:
            raise ValueError("invalid stage-one inference model count or iteration limit")
        p = np.zeros(len(feats), np.float32)
        for first in booster.stage1[:n_first]:
            p += _predict_booster(first, feats,
                                  num_iteration=n_rounds or None) / n_first
        if trim > 0:
            keep = p >= trim
            print(f"candidate trim at stage-1 p >= {trim:g}: {len(p):,} -> {keep.sum():,} pairs")
            feats, p = feats[keep].reset_index(drop=True), p[keep]
        context = context_features(feats, p, norm)
        # BER_ALSO_STAGE2=<tag>: that model's stage 2 + calibration also scores these pairs and context
        # (same stage-1 models required), saved as prob_also for blending without a second full predict
        also_tag = os.environ.get("BER_ALSO_STAGE2", "")
        also = load_model(str(config.MODELS / also_tag / "model.json")) if also_tag else None
        cols = booster.stage2.feature_name()
        p2 = np.empty(len(feats), np.float32)
        p_also = np.empty(len(feats), np.float32) if also is not None else None
        for start in range(0, len(feats), PREDICT_CHUNK):
            end = min(start + PREDICT_CHUNK, len(feats))
            chunk = pd.concat([feats.iloc[start:end].reset_index(drop=True),
                               context.iloc[start:end].reset_index(drop=True)], axis=1)
            p2[start:end] = booster.stage2.predict(chunk[cols], num_threads=0).astype(np.float32)
            if also is not None:
                p_also[start:end] = also.stage2.predict(chunk[also.stage2.feature_name()],
                                                        num_threads=0).astype(np.float32)
        p = _calibrate(p2, booster.iso_x, booster.iso_y)
        if also is not None:
            p_also = _calibrate(p_also, also.iso_x, also.iso_y)
    out = pd.DataFrame({"s1_rid": feats["s1_rid"].to_numpy(np.int64),
                        "cand_rid": feats["cand_rid"].to_numpy(np.int64),
                        "prob": p.astype(np.float32)})
    if not isinstance(booster, lgb.Booster) and p_also is not None:
        out["prob_also"] = p_also.astype(np.float32)
    return out

"""Pair classifier (v0 baseline; owner: Harshvardhan).

Contract:
    add_labels(feats, gt) -> feats + `label` (1 if the pair is in the ground truth)
    train(feats_labeled) -> lightgbm.Booster, trained on non-validation folds, early-stopped on fold 0
    predict(booster, feats) -> DataFrame s1_rid, cand_rid, prob
Probabilities must be well calibrated: decide.py's expected-F0.5 optimizer relies on them.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .split import is_val

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              seed=config.SEED, verbose=-1, num_threads=0)


def feature_cols(df: pd.DataFrame) -> list:
    """All model inputs are the f_* columns."""
    return [c for c in df.columns if c.startswith("f_")]


def add_labels(feats: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Label each candidate pair 1 if it is a true match."""
    t = gt[["s1_rid", "cand_rid"]].assign(label=np.int8(1))
    out = feats.merge(t, on=["s1_rid", "cand_rid"], how="left")
    out["label"] = out["label"].fillna(0).astype(np.int8)
    return out


def train(df: pd.DataFrame, rounds: int = 3000) -> lgb.Booster:
    """Train on folds != VAL_FOLD, early-stop on the validation fold."""
    cols, val = feature_cols(df), is_val(df["s1_rid"].to_numpy())
    dtr = lgb.Dataset(df.loc[~val, cols], df.loc[~val, "label"])
    dva = lgb.Dataset(df.loc[val, cols], df.loc[val, "label"], reference=dtr)
    return lgb.train(PARAMS, dtr, rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)])


def predict(booster: lgb.Booster, feats: pd.DataFrame) -> pd.DataFrame:
    """Match probability for every candidate pair."""
    p = booster.predict(feats[booster.feature_name()], num_threads=0)
    return pd.DataFrame({"s1_rid": feats["s1_rid"].to_numpy(), "cand_rid": feats["cand_rid"].to_numpy(),
                         "prob": p.astype(np.float32)})

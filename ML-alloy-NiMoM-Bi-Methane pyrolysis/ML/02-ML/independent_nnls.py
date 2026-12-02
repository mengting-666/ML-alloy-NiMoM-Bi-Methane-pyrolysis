"""Independent-target NestedNNLSBlend used for candidate screening."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "model-training-data.xlsx"
TARGETS = ("CH4_Conversion", "H2_Yield")


class ClippedRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, x, y):
        self.estimator_ = clone(self.estimator).fit(x, y)
        return self

    def predict(self, x):
        return np.clip(self.estimator_.predict(x), 0.0, 100.0)


def base_estimator(name, seed):
    if name in {"GB_ServerConsensus", "GB-T"}:
        return GradientBoostingRegressor(
            n_estimators=700, learning_rate=0.05, max_depth=4,
            min_samples_leaf=2, subsample=0.8, random_state=seed,
        )
    if name == "HGB_ServerConsensus":
        return HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.03, max_depth=12, max_leaf_nodes=47,
            min_samples_leaf=5, l2_regularization=0.01, random_state=seed,
        )
    if name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror", n_estimators=700, learning_rate=0.03,
            max_depth=6, min_child_weight=5, subsample=0.85, colsample_bytree=0.8,
            reg_alpha=0.01, reg_lambda=1, enable_categorical=True,
            random_state=seed, n_jobs=2,
        )
    if name == "LightGBM":
        return LGBMRegressor(
            n_estimators=700, learning_rate=0.03, num_leaves=47, min_child_samples=15,
            subsample=0.85, colsample_bytree=0.8, reg_alpha=0.01, reg_lambda=0.1,
            random_state=seed, n_jobs=2, verbosity=-1,
        )
    if name == "CatBoost":
        return CatBoostRegressor(
            iterations=700, learning_rate=0.03, depth=7, l2_leaf_reg=3,
            loss_function="RMSE", random_seed=seed, verbose=False,
            thread_count=2, allow_writing_files=False,
        )
    raise ValueError(f"Unknown ensemble member: {name}")


def load_target(target, workbook=TRAINING):
    schema = json.loads((HERE / "independent-features.json").read_text(encoding="utf-8"))
    frame = pd.read_excel(workbook, sheet_name=f"Matminer_{target}")
    y = pd.to_numeric(frame["Target value"], errors="coerce")
    features = frame.loc[y.notna(), schema[target]].apply(pd.to_numeric, errors="coerce")
    return features.reset_index(drop=True), y.dropna().reset_index(drop=True).astype(float)


def fit_independent(target, x, y, seed):
    names = (
        ("GB_ServerConsensus", "XGBoost", "LightGBM", "HGB_ServerConsensus")
        if target == "CH4_Conversion"
        else ("GB-T", "CatBoost", "XGBoost", "HGB_ServerConsensus")
    )
    members = [make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        ClippedRegressor(base_estimator(name, seed)),
    ) for name in names]
    y = np.asarray(y, dtype=float)
    oof = np.empty((len(y), len(members)))
    for train, valid in KFold(3, shuffle=True, random_state=seed).split(x):
        for index, member in enumerate(members):
            fitted = clone(member).fit(x.iloc[train], y[train])
            oof[valid, index] = fitted.predict(x.iloc[valid])
    weights, _ = nnls(oof, y)
    if weights.sum() <= 0:
        best = np.argmin(np.mean((oof - y[:, None]) ** 2, axis=0))
        weights = np.eye(len(members))[best]
    weights /= weights.sum()
    return [(name, member.fit(x, y)) for name, member in zip(names, members)], weights


def predict_independent(fitted, x):
    members, weights = fitted
    matrix = np.column_stack([member.predict(x) for _, member in members])
    return np.clip(matrix @ weights, 0.0, 100.0)


def scores(observed, predicted):
    return {
        "N": len(observed),
        "R2": r2_score(observed, predicted),
        "RMSE": np.sqrt(mean_squared_error(observed, predicted)),
        "MAE": mean_absolute_error(observed, predicted),
    }

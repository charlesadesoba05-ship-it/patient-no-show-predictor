"""Models and the date-based split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBClassifier

SEED = 42


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def split_by_date(df: pd.DataFrame, valid_days: int = 5, test_days: int = 8) -> Split:
    """Train on the past, tune on the next few clinic days, test on the last ones."""
    days = np.sort(df["appointment_day"].unique())
    if len(days) < valid_days + test_days + 3:
        raise ValueError("Not enough clinic days for a date-based split")
    test_start, valid_start = days[-test_days], days[-(test_days + valid_days)]
    day = df["appointment_day"]
    return Split(
        train=df[day < valid_start],
        valid=df[(day >= valid_start) & (day < test_start)],
        test=df[day >= test_start],
    )


def fit_xgb(train: pd.DataFrame, valid: pd.DataFrame, features: list[str]) -> XGBClassifier:
    """Shallow trees, stopped early. No class weights, so scores stay usable as probabilities."""
    model = XGBClassifier(
        n_estimators=1500, learning_rate=0.03, max_depth=4, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
        early_stopping_rounds=60, eval_metric="logloss", tree_method="hist",
        random_state=SEED, n_jobs=-1,
    )
    model.fit(train[features], train["no_show"],
              eval_set=[(valid[features], valid["no_show"])], verbose=False)
    return model


def fit_logistic(train: pd.DataFrame, features: list[str]):
    model = make_pipeline(
        StandardScaler(), SplineTransformer(n_knots=5, knots="uniform"),
        LogisticRegression(C=0.5, max_iter=3000),
    )
    return model.fit(train[features], train["no_show"])


def fit_lead_time_rule(train: pd.DataFrame) -> IsotonicRegression:
    """The simplest sensible baseline: longer wait, higher risk."""
    return IsotonicRegression(out_of_bounds="clip").fit(train["lead_days"], train["no_show"])


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }


def capture_at(y: np.ndarray, p: np.ndarray, share: float) -> dict[str, float]:
    """What happens if staff contact the riskiest ``share`` of patients."""
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, round(len(y) * share))
    top = np.argsort(-p, kind="stable")[:k]
    caught = int(y[top].sum())
    return {
        "share_contacted": share,
        "contacted": int(k),
        "no_shows_reached": caught,
        "recall": caught / max(int(y.sum()), 1),
        "precision": caught / k,
        "lift": (caught / k) / max(float(y.mean()), 1e-9),
    }


def bootstrap_auc(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n: int = 300) -> list[float]:
    """95% interval, resampling patients because one patient can have several visits."""
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    codes, uniques = pd.factorize(groups)
    out = []
    for _ in range(n):
        weight = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
        out.append(roc_auc_score(y, p, sample_weight=weight[codes]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]

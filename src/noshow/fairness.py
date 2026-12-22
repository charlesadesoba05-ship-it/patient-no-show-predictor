"""Does the reminder list treat age and gender groups alike?

Here, being selected is a benefit: the patient gets a reminder. The harm to look for is
a group whose likely no-shows are missed, which is recall (also called equal opportunity).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AGE_BINS = [-1, 17, 34, 49, 64, 200]
AGE_LABELS = ["0-17", "18-34", "35-49", "50-64", "65+"]
MIN_GROUP = 200  # smaller groups are shown but marked as too small to judge


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, AGE_BINS, labels=AGE_LABELS).astype(str)


def with_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["age_group"] = age_band(out["age"])
    out["gender_group"] = out["gender"].map({"F": "Women", "M": "Men"}).fillna("Not recorded")
    out["age_and_gender"] = out["gender_group"] + " " + out["age_group"]
    return out


def _rates(y: np.ndarray, p: np.ndarray, picked: np.ndarray, w: np.ndarray) -> dict[str, float]:
    def ratio(a, b):
        return float(a / b) if b > 0 else float("nan")

    return {
        "no_show_rate": ratio((w * y).sum(), w.sum()),
        "mean_score": ratio((w * p).sum(), w.sum()),
        "selection_rate": ratio((w * picked).sum(), w.sum()),
        "recall": ratio((w * picked * y).sum(), (w * y).sum()),
        "false_positive_rate": ratio((w * picked * (1 - y)).sum(), (w * (1 - y)).sum()),
        "precision": ratio((w * picked * y).sum(), (w * picked).sum()),
    }


def pick_daily(df: pd.DataFrame, share: float | dict[str, float],
               group_col: str | None = None) -> np.ndarray:
    """Choose who to contact: the riskiest ``share`` of each clinic day.

    Ranking within the day keeps the workload steady even if no-show rates drift, which a
    fixed score cut-off does not. Pass one share per group to give each group its own quota.
    """
    keys = [df["appointment_day"]] + ([df[group_col]] if group_col else [])
    ranked = df["score"].groupby(keys)
    rank = ranked.rank(method="first", ascending=False)
    size = ranked.transform("size")
    target = df[group_col].map(share).astype(float) if group_col else share
    return (rank <= (size * target).round()).to_numpy().astype(int)


def audit(df: pd.DataFrame, group_col: str, n_boot: int = 300, seed: int = 42) -> pd.DataFrame:
    """Per-group rates with a 95% interval for recall, resampling by patient.

    ``df`` needs ``no_show``, ``score``, ``picked``, ``patient_id`` and ``group_col``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for name, g in df.groupby(group_col, sort=True):
        y, p, picked = (g[c].to_numpy() for c in ("no_show", "score", "picked"))
        row = {"group": name, "n": len(g), "no_shows": int(y.sum()),
               **_rates(y, p, picked, np.ones(len(g)))}
        codes, uniq = pd.factorize(g["patient_id"])
        boot = []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes]
            boot.append(_rates(y, p, picked, w)["recall"])
        row["recall_low"], row["recall_high"] = np.nanpercentile(boot, [2.5, 97.5])
        row["enough_data"] = len(g) >= MIN_GROUP
        rows.append(row)
    return pd.DataFrame(rows)


def gaps(table: pd.DataFrame) -> dict[str, float]:
    """Largest differences between groups that are big enough to judge."""
    t = table[table["enough_data"]]
    if len(t) < 2:
        return {}
    return {
        "recall_gap": float(t["recall"].max() - t["recall"].min()),
        "false_positive_gap": float(
            t["false_positive_rate"].max() - t["false_positive_rate"].min()),
        "selection_ratio": float(t["selection_rate"].min() / t["selection_rate"].max()),
        "worst_calibration_error": float((t["mean_score"] - t["no_show_rate"]).abs().max()),
        "lowest_recall_group": str(t.loc[t["recall"].idxmin(), "group"]),
        "highest_recall_group": str(t.loc[t["recall"].idxmax(), "group"]),
    }


def equal_recall_quotas(df: pd.DataFrame, group_col: str, share: float) -> dict[str, float]:
    """Share of each group to contact so that recall is equal and the total stays at ``share``.

    Fit this on validation rows, then test it on later rows.
    """
    groups = {
        name: (g.loc[g["no_show"] == 1, "score"].to_numpy(), g["score"].to_numpy())
        for name, g in df.groupby(group_col)
    }
    low, high = 0.0, 1.0
    quotas: dict[str, float] = {}
    for _ in range(40):  # search for the common recall that uses the whole contact budget
        recall = (low + high) / 2
        quotas = {k: float((scores >= np.quantile(missed, 1 - recall)).mean())
                  for k, (missed, scores) in groups.items()}
        used = sum(quotas[k] * len(scores) for k, (_, scores) in groups.items()) / len(df)
        low, high = (recall, high) if used < share else (low, recall)
    return quotas

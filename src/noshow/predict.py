"""Score upcoming appointments and explain each score."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from . import fairness
from .features import LABELS, build, remindable

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class Predictor:
    def __init__(self, folder: str | Path = "models"):
        folder = Path(folder)
        self.meta = json.loads((folder / "meta.json").read_text())
        self.features: list[str] = self.meta["features"]
        self.model = XGBClassifier()
        self.model.load_model(folder / "model.json")
        self._explainer = shap.TreeExplainer(self.model)

    def score(self, upcoming: pd.DataFrame, past: pd.DataFrame) -> pd.DataFrame:
        """Return booked-ahead appointments with a risk score. ``past`` has known outcomes."""
        out = remindable(build(upcoming, past)).copy()
        out["score"] = (
            self.model.predict_proba(out[self.features])[:, 1] if len(out) else np.array([])
        )
        return fairness.with_groups(out)

    def contact_list(self, scored: pd.DataFrame, share: float, balance_age: bool) -> pd.DataFrame:
        """Mark who to contact. ``balance_age`` gives each age band its own quota."""
        if balance_age:
            quotas = self._quotas_for(scored, share)
            picked = fairness.pick_daily(scored, quotas, "age_group")
        else:
            picked = fairness.pick_daily(scored, share)
        return scored.assign(picked=picked)

    def _quotas_for(self, scored: pd.DataFrame, share: float) -> dict[str, float]:
        """Scale the trained quotas to today's patient mix and the chosen workload."""
        mix = scored["age_group"].value_counts(normalize=True)
        base = {k: self.meta["quotas"].get(k, share) for k in mix.index}
        low, high = 0.0, 50.0
        for _ in range(50):
            scale = (low + high) / 2
            used = sum(mix[k] * min(1.0, base[k] * scale) for k in base)
            low, high = (scale, high) if used < share else (low, scale)
        return {k: min(1.0, base[k] * high) for k in base}

    def explain(self, row: pd.DataFrame, top: int = 6) -> pd.DataFrame:
        """The features that moved one patient's score the most, in log-odds."""
        values = self._explainer.shap_values(row[self.features])[0]
        table = pd.DataFrame({"feature": self.features, "effect": values})
        table["value"] = [self._show(f, row[f].iloc[0]) for f in self.features]
        table["label"] = table["feature"].map(LABELS)
        return table.reindex(table["effect"].abs().sort_values(ascending=False).index).head(top)

    @staticmethod
    def _show(feature: str, value: float) -> str:
        if feature in {"welfare", "hypertension", "diabetes", "alcoholism", "disability"}:
            return "Yes" if value else "No"
        if feature == "weekday":
            return DAYS[int(value)]
        if feature == "booked_hour":
            return f"{int(value):02d}:00"
        if feature == "prior_no_show_rate":
            return f"{value:.0%} (adjusted)"
        return f"{value:.0f}"

"""Train, test and audit. Writes the model, metrics, figures and model card numbers.

    python -m noshow.train                 # real data in data/KaggleV2-May-2016.csv
    python -m noshow.train --synthetic     # made-up rows, to try the code
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from . import fairness, plots
from .data import clean, load, synthetic
from .features import FEATURES, build, remindable
from .model import (
    bootstrap_auc,
    capture_at,
    fit_lead_time_rule,
    fit_logistic,
    fit_xgb,
    scores,
    split_by_date,
)

DEFAULT_DATA = Path("data/KaggleV2-May-2016.csv")
CONTACT_SHARE = 0.20


def auc_for(split, features: list[str]) -> float:
    model = fit_xgb(split.train, split.valid, features)
    return scores(split.test["no_show"], model.predict_proba(split.test[features])[:, 1])["roc_auc"]


def run(df: pd.DataFrame, out: Path, is_synthetic: bool) -> dict:
    reports, figures, models = out / "reports", out / "reports" / "figures", out / "models"
    for folder in (reports, figures, models):
        folder.mkdir(parents=True, exist_ok=True)

    full = build(df)
    full["area_code"] = full["neighbourhood"].astype("category").cat.codes
    split = split_by_date(remindable(full))
    train, valid, test = split.train, split.valid, split.test.copy()
    y = test["no_show"].to_numpy()

    model = fit_xgb(train, valid, FEATURES)
    test["score"] = model.predict_proba(test[FEATURES])[:, 1]
    valid = valid.assign(score=model.predict_proba(valid[FEATURES])[:, 1])
    predictions = {
        "XGBoost": test["score"].to_numpy(),
        "Logistic regression": fit_logistic(train, FEATURES).predict_proba(test[FEATURES])[:, 1],
        "Longest wait first": fit_lead_time_rule(train).predict(test["lead_days"]),
    }

    results = {
        "synthetic_data": is_synthetic,
        "rows": {"all_clean": len(full), "booked_ahead": len(train) + len(valid) + len(test),
                 "train": len(train), "valid": len(valid), "test": len(test)},
        "test_period": [str(test["appointment_day"].min().date()),
                        str(test["appointment_day"].max().date())],
        "models": {name: {**scores(y, p), **{"at_20pct": capture_at(y, p, CONTACT_SHARE)}}
                   for name, p in predictions.items()},
        "auc_interval": bootstrap_auc(y, test["score"].to_numpy(), test["patient_id"].to_numpy()),
        "capacity": [capture_at(y, test["score"].to_numpy(), s) for s in (0.1, 0.2, 0.3, 0.4, 0.5)],
    }

    # The same recipe scored the way most write-ups do it: same-day visits included.
    everyone = split_by_date(full)
    same_day = full["lead_days"] == 0
    results["same_day"] = {
        "share_of_visits": float(same_day.mean()),
        "no_show_rate": float(full.loc[same_day, "no_show"].mean()),
        "booked_ahead_no_show_rate": float(full.loc[~same_day, "no_show"].mean()),
        "auc_if_included": auc_for(everyone, FEATURES),
    }
    results["ablation_auc"] = {
        "final": results["models"]["XGBoost"]["roc_auc"],
        "without_age": auc_for(split, [f for f in FEATURES if f != "age"]),
        "with_gender": auc_for(split, FEATURES + ["is_male"]),
        "with_neighbourhood": auc_for(split, FEATURES + ["area_code"]),
        "without_history": auc_for(split, [f for f in FEATURES if not f.startswith("prior")]),
    }

    # Fairness, using the rule staff would follow: contact the riskiest 20% of each clinic day.
    test, valid = fairness.with_groups(test), fairness.with_groups(valid)
    test["picked"] = fairness.pick_daily(test, CONTACT_SHARE)
    results["fairness"] = {}
    tables = {}
    for col in ("gender_group", "age_group", "age_and_gender"):
        tables[col] = fairness.audit(test, col)
        tables[col].round(4).to_csv(reports / f"fairness_{col}.csv", index=False)
        results["fairness"][col] = fairness.gaps(tables[col])

    # A fairer option: give each age band its own share of the calls.
    quotas = fairness.equal_recall_quotas(valid, "age_group", CONTACT_SHARE)
    balanced = test.assign(picked=fairness.pick_daily(test, quotas, "age_group"))
    adjusted = fairness.audit(balanced, "age_group")
    adjusted.round(4).to_csv(reports / "fairness_age_group_balanced.csv", index=False)

    def overall(frame: pd.DataFrame) -> dict:
        picked = frame["picked"] == 1
        return {"contacted": float(picked.mean()),
                "no_shows_reached": int(frame.loc[picked, "no_show"].sum()),
                "recall": float(frame.loc[picked, "no_show"].sum() / y.sum()),
                "precision": float(frame.loc[picked, "no_show"].mean())}

    results["balanced_option"] = {
        "quotas": quotas, "gaps": fairness.gaps(adjusted),
        "one_list": overall(test), "quota_per_age_band": overall(balanced),
    }
    results["drift"] = {
        "train_no_show_rate": float(train["no_show"].mean()),
        "test_no_show_rate": float(y.mean()),
        "share_contacted_if_cutoff_were_fixed": float(
            (test["score"] >= valid["score"].quantile(1 - CONTACT_SHARE)).mean()),
    }

    sample = test[FEATURES].sample(min(4000, len(test)), random_state=0)
    values = shap.TreeExplainer(model).shap_values(sample)
    importance = pd.Series(np.abs(values).mean(0), FEATURES).sort_values(ascending=False)
    results["shap_importance"] = importance.round(5).to_dict()

    plots.capture_curve(y, predictions, figures / "capture_curve.png", is_synthetic)
    plots.calibration(y, test["score"], figures / "calibration.png", is_synthetic)
    plots.importance(importance, figures / "shap_importance.png", is_synthetic)
    plots.fairness_recall(tables["age_group"], adjusted, figures / "fairness_age.png", is_synthetic)

    model.save_model(models / "model.json")
    (models / "meta.json").write_text(json.dumps(
        {"features": FEATURES, "quotas": quotas, "synthetic_data": is_synthetic}, indent=2))
    (reports / "metrics.json").write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--synthetic", action="store_true", help="use made-up rows")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.synthetic:
        df = clean(synthetic())
        if args.out == Path("."):
            args.out = Path("synthetic_run")  # never overwrite the real reports
    elif args.data.exists():
        df = load(args.data)
    else:
        parser.error(f"{args.data} not found. See data/README.md, or use --synthetic.")
    results = run(df, args.out, args.synthetic)
    print(json.dumps({k: results[k] for k in
                      ("rows", "models", "auc_interval", "same_day", "ablation_auc", "fairness",
                       "balanced_option", "drift")}, indent=2))


if __name__ == "__main__":
    main()

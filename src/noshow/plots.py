"""Static figures for the README and model card."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import LABELS

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 140, "axes.axisbelow": True,
})


def _finish(fig, ax, title: str, path: Path, is_synthetic: bool) -> None:
    ax.set_title(title + (" (SYNTHETIC DATA)" if is_synthetic else ""),
                 loc="left", color=INK, fontsize=12.5, pad=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def capture_curve(y, predictions: dict, path: Path, is_synthetic: bool) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.6))
    x = np.arange(1, len(y) + 1) / len(y) * 100
    for (name, p), color in zip(predictions.items(), (BLUE, ORANGE, AQUA), strict=True):
        hit = np.cumsum(np.asarray(y)[np.argsort(-np.asarray(p), kind="stable")])
        ax.plot(x, hit / hit[-1] * 100, color=color, lw=2, label=name)
    ax.plot([0, 100], [0, 100], color="#c2c2c2", lw=1.5, ls="--", label="Random calls")
    ax.set(xlabel="Patients contacted, riskiest first (%)", ylabel="No-shows reached (%)",
           xlim=(0, 100), ylim=(0, 100))
    ax.grid(color=GRID, lw=0.8)
    ax.legend(frameon=False, loc="lower right")
    _finish(fig, ax, "No-shows reached for each level of effort", path, is_synthetic)


def calibration(y, p, path: Path, is_synthetic: bool) -> None:
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    t = t.groupby(pd.qcut(t["p"], 10, duplicates="drop"), observed=True).mean() * 100
    top = float(max(t.max())) + 5
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, top], [0, top], color="#c2c2c2", lw=1.5, ls="--")
    ax.plot(t["p"], t["y"], color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.5)
    ax.set(xlabel="Predicted no-show risk (%)", ylabel="Actual no-show rate (%)",
           xlim=(0, top), ylim=(0, top))
    ax.grid(color=GRID, lw=0.8)
    _finish(fig, ax, "Predicted risk against what happened", path, is_synthetic)


def importance(values: pd.Series, path: Path, is_synthetic: bool) -> None:
    v = values.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh([LABELS[k] for k in v.index], v, color=BLUE, height=0.6)
    ax.set_xlabel("Average effect on the score (mean absolute SHAP, log-odds)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    _finish(fig, ax, "What drives the score", path, is_synthetic)


def fairness_recall(one: pd.DataFrame, per_band: pd.DataFrame, path: Path, is_synthetic: bool):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for shift, table, color, name in ((-0.12, one, BLUE, "One list for everyone"),
                                      (0.12, per_band, ORANGE, "Quota per age band")):
        x = np.arange(len(table)) + shift
        r = table["recall"] * 100
        err = np.clip([r - table["recall_low"] * 100, table["recall_high"] * 100 - r], 0, None)
        ax.errorbar(x, r, yerr=err, fmt="o", ms=8, color=color, lw=2, label=name)
    ax.set_xticks(range(len(one)), one["group"])
    ax.set(xlabel="Age group", ylabel="Share of no-shows reached (%)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False)
    _finish(fig, ax, "Who gets reached, by age (bars show 95% intervals)", path, is_synthetic)

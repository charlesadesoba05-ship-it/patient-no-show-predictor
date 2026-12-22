"""Features that would really be known when the reminder list is made.

The list is made the evening before the appointment. Two rules follow from that:

* A patient's history only counts outcomes up to two days before the appointment
  (``HISTORY_GAP_DAYS``), because yesterday's attendance may not be recorded yet.
* ``sms_received`` is never a feature. It is itself a reminder, so it is the decision we
  are trying to make, not something known beforehand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY_GAP_DAYS = 2

FEATURES = [
    "lead_days", "booked_hour", "weekday", "same_day_bookings",
    "prior_visits", "prior_no_shows", "prior_no_show_rate",
    "age", "welfare", "hypertension", "diabetes", "alcoholism", "disability",
]

LABELS = {
    "lead_days": "Days between booking and visit",
    "booked_hour": "Hour the booking was made",
    "weekday": "Day of the week",
    "same_day_bookings": "Bookings that day",
    "prior_visits": "Past visits on record",
    "prior_no_shows": "Past no-shows",
    "prior_no_show_rate": "Past no-show rate",
    "age": "Age",
    "is_male": "Gender",
    "welfare": "Receives welfare support",
    "hypertension": "Hypertension",
    "diabetes": "Diabetes",
    "alcoholism": "Alcoholism",
    "disability": "Disability",
    "area_code": "Neighbourhood",
}

PRIOR_WEIGHT = 3.0  # how many "average" visits a new patient is assumed to have


def add_history(df: pd.DataFrame, past: pd.DataFrame | None = None,
                base_rate: float = 0.2) -> pd.DataFrame:
    """Count each patient's earlier visits and no-shows without looking ahead.

    ``past`` holds appointments with known outcomes. It defaults to ``df`` itself.
    """
    past = df if past is None else past
    daily = (
        past.groupby(["patient_id", "appointment_day"])["no_show"]
        .agg(["size", "sum"]).reset_index().sort_values("appointment_day")
    )
    grouped = daily.groupby("patient_id")
    daily["prior_visits"] = grouped["size"].cumsum()
    daily["prior_no_shows"] = grouped["sum"].cumsum()

    out = df.copy()
    out["_row"] = np.arange(len(out))
    out["_cutoff"] = out["appointment_day"] - pd.Timedelta(days=HISTORY_GAP_DAYS)
    merged = pd.merge_asof(
        out.sort_values("_cutoff"),
        daily[["patient_id", "appointment_day", "prior_visits", "prior_no_shows"]]
        .rename(columns={"appointment_day": "_seen"}),
        left_on="_cutoff", right_on="_seen", by="patient_id",
    ).sort_values("_row")
    for col in ("prior_visits", "prior_no_shows"):
        out[col] = merged[col].fillna(0).to_numpy()
    # Pull the rate towards the average when there are few visits to go on.
    out["prior_no_show_rate"] = (
        (out["prior_no_shows"] + PRIOR_WEIGHT * base_rate) / (out["prior_visits"] + PRIOR_WEIGHT)
    )
    return out.drop(columns=["_row", "_cutoff"])


def build(df: pd.DataFrame, past: pd.DataFrame | None = None) -> pd.DataFrame:
    out = add_history(df, past)
    out["booked_hour"] = out["scheduled_at"].dt.hour
    out["weekday"] = out["appointment_day"].dt.dayofweek
    out["same_day_bookings"] = (
        out.groupby(["patient_id", "appointment_day"])["appointment_id"].transform("size")
    )
    out["is_male"] = (out["gender"] == "M").astype(int)
    return out


def remindable(df: pd.DataFrame) -> pd.DataFrame:
    """Appointments booked at least a day ahead. Nobody can be reminded about a same-day visit."""
    return df[df["lead_days"] >= 1]

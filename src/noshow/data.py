"""Load and clean the Kaggle "Medical Appointment No Shows" file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "PatientId", "AppointmentID", "Gender", "ScheduledDay", "AppointmentDay", "Age",
    "Neighbourhood", "Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap",
    "SMS_received", "No-show",
]

# The source file has spelling mistakes in its headers.
RENAME = {
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "gender",
    "ScheduledDay": "scheduled_at",
    "AppointmentDay": "appointment_day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "welfare",
    "Hipertension": "hypertension",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "disability",
    "SMS_received": "sms_received",
    "No-show": "no_show",
}


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return tidy rows. Drops impossible ages and bookings made after the appointment.

    ``No-show`` is optional, so the same function handles future appointments.
    """
    missing = set(RAW_COLUMNS) - {"No-show", "SMS_received"} - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = raw.rename(columns=RENAME).copy()
    for col in ("scheduled_at", "appointment_day"):
        df[col] = pd.to_datetime(df[col], utc=True).dt.tz_localize(None)
    df["appointment_day"] = df["appointment_day"].dt.normalize()
    df["lead_days"] = (df["appointment_day"] - df["scheduled_at"].dt.normalize()).dt.days
    if "no_show" in df:
        # Yes means the patient did NOT attend.
        df["no_show"] = df["no_show"].map({"Yes": 1, "No": 0, 1: 1, 0: 0})
        if df["no_show"].isna().any():
            raise ValueError("No-show must contain only Yes or No")
        df["no_show"] = df["no_show"].astype(int)
    df = df[(df["age"] >= 0) & (df["lead_days"] >= 0)]
    return df.sort_values(["appointment_day", "appointment_id"]).reset_index(drop=True)


def load(path: str | Path) -> pd.DataFrame:
    return clean(pd.read_csv(path))


def synthetic(n: int = 12_000, seed: int = 7) -> pd.DataFrame:
    """Made-up rows with the same columns as the Kaggle file.

    For tests, CI and trying the app. Results from this data mean nothing clinically.
    """
    rng = np.random.default_rng(seed)
    n_patients = max(n // 2, 1)
    p_age = rng.integers(0, 95, n_patients)
    p_gender = rng.choice(["F", "M"], n_patients, p=[0.65, 0.35])
    p_risk = rng.normal(0, 0.7, n_patients)
    who = rng.integers(0, n_patients, n)
    days = pd.bdate_range("2016-04-29", "2016-06-08")
    appt = pd.to_datetime(rng.choice(days, n))
    lead = np.where(rng.random(n) < 0.35, 0, rng.geometric(0.08, n))
    booked = appt - pd.to_timedelta(lead, "D") + pd.to_timedelta(rng.integers(7, 19, n), "h")
    age = p_age[who]
    logit = -1.4 + 0.35 * np.log1p(lead) - 0.015 * (age - 35) + p_risk[who] - 1.8 * (lead == 0)
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "PatientId": who + 1,
        "AppointmentID": np.arange(n) + 1,
        "Gender": p_gender[who],
        "ScheduledDay": booked.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "AppointmentDay": appt.strftime("%Y-%m-%dT00:00:00Z"),
        "Age": age,
        "Neighbourhood": rng.choice(["AREA A", "AREA B", "AREA C"], n),
        "Scholarship": rng.binomial(1, 0.1, n),
        "Hipertension": rng.binomial(1, np.clip(age / 150, 0, 1)),
        "Diabetes": rng.binomial(1, np.clip(age / 400, 0, 1)),
        "Alcoholism": rng.binomial(1, 0.03, n),
        "Handcap": rng.binomial(1, 0.02, n),
        "SMS_received": ((lead > 2) & (rng.random(n) < 0.6)).astype(int),
        "No-show": np.where(y, "Yes", "No"),
    })

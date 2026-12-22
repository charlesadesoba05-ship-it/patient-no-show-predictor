"""Reminder list for clinic staff.   streamlit run app.py"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from noshow import fairness
from noshow.data import clean, load, synthetic
from noshow.predict import Predictor

st.set_page_config(page_title="No-show reminders", page_icon="📅", layout="wide")

REAL = Path("data/KaggleV2-May-2016.csv")
FOLDERS = [f for f in (Path("."), Path("synthetic_run")) if (f / "models/model.json").exists()]


@st.cache_resource
def get_predictor(folder: str) -> Predictor:
    return Predictor(Path(folder) / "models")


@st.cache_data
def get_history(is_synthetic: bool) -> pd.DataFrame:
    return clean(synthetic()) if is_synthetic else load(REAL)


@st.cache_data
def get_scored(folder: str, day: pd.Timestamp, _history: pd.DataFrame) -> pd.DataFrame:
    upcoming = _history[_history["appointment_day"] == day]
    past = _history[_history["appointment_day"] < day]
    return get_predictor(folder).score(upcoming, past)


st.title("Who should we remind?")
if not FOLDERS:
    st.info("There is no trained model yet. Run `python -m noshow.train` with the Kaggle file, "
            "or `python -m noshow.train --synthetic` to try the app with made-up patients.")
    st.stop()

folder = FOLDERS[0]
predictor = get_predictor(str(folder))
made_up = predictor.meta["synthetic_data"]
if not made_up and not REAL.exists():
    st.error(f"The model was trained on the Kaggle file, which is missing from {REAL}.")
    st.stop()
history = get_history(made_up)
if made_up:
    st.warning("These patients are made up. The scores only show how the app works.")

metrics = json.loads((folder / "reports/metrics.json").read_text())
first_test_day = pd.Timestamp(metrics["test_period"][0])
days = [d for d in sorted(history["appointment_day"].unique()) if d >= first_test_day]

with st.sidebar:
    st.header("Clinic day")
    day = st.selectbox("Appointments on", days, format_func=lambda d: f"{d:%a %d %b %Y}",
                       help="Only days the model did not see in training are listed.")
    share = st.slider("Share of patients you can contact", 5, 60, 20, 5, format="%d%%") / 100
    balance = st.toggle("Balance calls across age bands", value=True,
                        help="Without this, the list reaches very few people over 50.")

scored = predictor.contact_list(get_scored(str(folder), day, history), share, balance)
chosen = scored[scored["picked"] == 1].sort_values("score", ascending=False)

tab_list, tab_why, tab_fair, tab_about = st.tabs(
    ["Reminder list", "Why this patient?", "Fairness check", "How good is it?"])

with tab_list:
    a, b, c = st.columns(3)
    a.metric("Visits booked ahead", f"{len(scored):,}")
    b.metric("To contact", f"{len(chosen):,}")
    c.metric("Expected no-shows among them", f"{chosen['score'].sum():.0f}")
    table = chosen[["appointment_id", "score", "age_group", "gender_group", "lead_days",
                    "prior_visits", "prior_no_shows"]].rename(columns={
                        "appointment_id": "Appointment", "score": "Risk", "age_group": "Age",
                        "gender_group": "Gender", "lead_days": "Days since booking",
                        "prior_visits": "Past visits", "prior_no_shows": "Past no-shows"})
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Appointment": st.column_config.NumberColumn(format="%d"),
        "Risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    st.download_button("Download list", table.to_csv(index=False),
                       f"reminders_{day:%Y-%m-%d}.csv", "text/csv")
    st.caption("Use this list to offer help, such as a call or an easier time. Do not use it to "
               "overbook, cancel or push anyone down a waiting list.")

with tab_why:
    if chosen.empty:
        st.info("Nobody is on the list for this day.")
    else:
        pick = st.selectbox("Appointment", chosen["appointment_id"].tolist())
        row = scored[scored["appointment_id"] == pick]
        st.metric("Estimated no-show risk", f"{row['score'].iloc[0]:.0%}")
        why = predictor.explain(row)
        why["Effect"] = why["effect"].map(lambda v: "▲ raises risk" if v > 0 else "▼ lowers risk")
        why["Strength"] = why["effect"].abs()
        st.dataframe(why[["label", "value", "Effect", "Strength"]].rename(
            columns={"label": "Reason", "value": "This patient"}), hide_index=True, width="stretch",
            column_config={"Strength": st.column_config.ProgressColumn(
                format="%.2f", min_value=0, max_value=1.0)})
        st.caption("These show what moved the score (SHAP values), not what causes missed visits.")

with tab_fair:
    st.write("Being on the list means getting help, so the harm to look for is a group whose "
             "no-shows are missed. This covers every test day, using your settings on the left.")
    dimension = st.radio("Compare by", ["Age", "Gender"], horizontal=True)
    frames = [predictor.contact_list(get_scored(str(folder), d, history), share, balance)
              for d in days]
    result = fairness.audit(pd.concat(frames),
                            "age_group" if dimension == "Age" else "gender_group", n_boot=50)
    st.bar_chart(result.set_index("group")["recall"] * 100, color="#257de0", height=300,
                 y_label="Share of no-shows reached (%)", x_label=dimension)
    st.dataframe(result[["group", "n", "no_show_rate", "selection_rate", "recall",
                         "false_positive_rate"]].rename(columns={
                             "group": "Group", "n": "Visits", "no_show_rate": "No-show rate",
                             "selection_rate": "Contacted", "recall": "No-shows reached",
                             "false_positive_rate": "Attenders contacted"}),
                 hide_index=True, width="stretch", column_config={
                     k: st.column_config.NumberColumn(format="percent") for k in
                     ("No-show rate", "Contacted", "No-shows reached", "Attenders contacted")})

with tab_about:
    m, cap = metrics["models"]["XGBoost"], metrics["models"]["XGBoost"]["at_20pct"]
    a, b, c = st.columns(3)
    a.metric("ROC AUC, later dates", f"{m['roc_auc']:.2f}")
    b.metric("No-shows reached by 20% of calls", f"{cap['recall']:.0%}")
    c.metric("Better than random by", f"{cap['lift'] - 1:.0%}")
    st.write("The model ranks patients only modestly better than chance. It helps spend a small "
             "call budget; it cannot say who will miss a visit. Read `MODEL_CARD.md` before use.")
    for name in ("capture_curve", "calibration", "shap_importance"):
        st.image(str(folder / f"reports/figures/{name}.png"), width=720)

import numpy as np
import pandas as pd
import pytest

from noshow import fairness
from noshow.data import clean, synthetic
from noshow.features import FEATURES, build, remindable
from noshow.model import capture_at, split_by_date
from noshow.predict import Predictor
from noshow.train import run


@pytest.fixture(scope="session")
def rows():
    return clean(synthetic(6000))


@pytest.fixture(scope="session")
def trained(rows, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    return out, run(rows, out, is_synthetic=True)


def visits(*items):
    """items: (patient, day, no_show). Booked a week before."""
    return pd.DataFrame([{
        "patient_id": p, "appointment_id": i, "appointment_day": pd.Timestamp(d),
        "scheduled_at": pd.Timestamp(d) - pd.Timedelta(days=7), "no_show": y, "gender": "F",
        "age": 40, "lead_days": 7,
    } for i, (p, d, y) in enumerate(items)])


def test_clean_drops_impossible_rows():
    raw = synthetic(50)
    raw.loc[0, "Age"] = -1
    raw.loc[1, "ScheduledDay"] = "2017-01-01T08:00:00Z"
    assert len(clean(raw)) == 48


def test_clean_reads_yes_as_missed():
    raw = synthetic(50)
    out = clean(raw).set_index("appointment_id")["no_show"]
    expected = (raw.set_index("AppointmentID")["No-show"] == "Yes").astype(int)
    assert (out == expected.loc[out.index]).all()


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError, match="Age"):
        clean(synthetic(10).drop(columns="Age"))


def test_history_never_uses_recent_or_future_outcomes():
    out = build(visits((1, "2016-05-02", 1), (1, "2016-05-03", 1), (1, "2016-05-04", 0),
                       (2, "2016-05-04", 1), (1, "2016-05-20", 0)))
    # On 4 May only the visit on 2 May is old enough to be known.
    assert out["prior_visits"].tolist() == [0, 0, 1, 0, 3]
    assert out["prior_no_shows"].tolist() == [0, 0, 1, 0, 2]


def test_own_outcome_does_not_leak(rows):
    day = rows["appointment_day"].max()
    flipped = rows.copy()
    last = flipped["appointment_day"] == day
    flipped.loc[last, "no_show"] = 1 - flipped.loc[last, "no_show"]
    before, after = build(rows), build(flipped)
    pd.testing.assert_frame_equal(before.loc[last, FEATURES], after.loc[last, FEATURES])


def test_reminders_are_not_a_feature():
    assert "sms_received" not in FEATURES
    assert "neighbourhood" not in FEATURES


def test_split_is_in_date_order(rows):
    s = split_by_date(remindable(build(rows)))
    assert s.train["appointment_day"].max() < s.valid["appointment_day"].min()
    assert s.valid["appointment_day"].max() < s.test["appointment_day"].min()
    assert (s.test["lead_days"] >= 1).all()


def test_capture_at():
    got = capture_at(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.2, 0.1]), 0.5)
    assert got["recall"] == 0.5 and got["precision"] == 0.5 and got["lift"] == 1.0


def test_daily_pick_keeps_the_workload():
    df = pd.DataFrame({"appointment_day": ["a"] * 10 + ["b"] * 20,
                       "score": np.linspace(0, 1, 30)})
    picked = pd.Series(fairness.pick_daily(df, 0.2)).groupby(df["appointment_day"]).sum()
    assert picked.tolist() == [2, 4]


def test_audit_finds_a_neglected_group():
    n = 400
    df = pd.DataFrame({"group": ["x"] * n + ["y"] * n, "patient_id": range(2 * n),
                       "no_show": [1, 0] * n, "score": 0.5, "picked": [1, 0] * (n // 2) + [0] * n})
    t = fairness.audit(df, "group", n_boot=20).set_index("group")
    assert t.loc["x", "recall"] == 1 and t.loc["y", "recall"] == 0
    assert fairness.gaps(t.reset_index())["recall_gap"] == 1


def test_quotas_respect_the_budget():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"group": rng.choice(["x", "y"], 4000), "score": rng.random(4000)})
    df.loc[df["group"] == "y", "score"] *= 0.5
    df["no_show"] = (rng.random(4000) < df["score"]).astype(int)
    q = fairness.equal_recall_quotas(df, "group", 0.3)
    assert sum(q[g] * (df["group"] == g).mean() for g in q) == pytest.approx(0.3, abs=0.01)


def test_training_writes_everything(trained):
    out, results = trained
    assert (out / "models/model.json").exists()
    assert (out / "reports/figures/fairness_age.png").exists()
    assert 0.5 < results["models"]["XGBoost"]["roc_auc"] < 1


def test_predictor_matches_budget_and_explains(trained, rows):
    predictor = Predictor(trained[0] / "models")
    day = rows["appointment_day"].max()
    scored = predictor.score(rows[rows["appointment_day"] == day].drop(columns="no_show"),
                             rows[rows["appointment_day"] < day])
    for balance in (True, False):
        got = predictor.contact_list(scored, 0.3, balance)["picked"].mean()
        assert got == pytest.approx(0.3, abs=0.04)
    assert len(predictor.explain(scored.head(1))) == 6

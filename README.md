# Patient no-show predictor

Predicts which booked patients may miss an appointment, suggests who to remind, and checks that
the list treats age and gender groups fairly.

![Reminder list, shown with made-up patients](docs/app.png)

*The screenshot uses made-up patients. All results below come from the real public dataset.*

## What I found

Data: 110,521 cleaned appointments from public clinics in Vitória, Brazil, in 2016. The model
trains on earlier dates and is tested on the last eight clinic days.

**1. The usual accuracy figure for this dataset is flattering.**
35% of visits are booked for the same day. Those patients almost always attend (4.6% no-shows,
against 28.5% for visits booked ahead), so they are easy to predict. But nobody can be reminded
about a same-day visit.

| Which visits are scored | ROC AUC |
|---|---|
| All visits, same-day included | 0.73 |
| **Visits booked ahead, where a reminder is possible** | **0.60** (95% interval 0.59 to 0.61) |

**2. The model helps a little.** If staff contact the riskiest 20% of patients, they reach 28% of
no-shows. Random calls would reach 20%. Logistic regression does just as well as XGBoost, so the
limit is the data and not the algorithm.

| Model | ROC AUC | No-shows reached by contacting 20% |
|---|---|---|
| XGBoost | 0.601 | 27.7% |
| Logistic regression | 0.601 | 28.0% |
| Longest wait first | 0.545 | 22.8% |

![No-shows reached for each level of effort](reports/figures/capture_curve.png)

**3. A single ranked list leaves older patients out.** Contacting the top 20% each day reaches 44%
of no-shows aged 18 to 34, but only 3% of those aged 65 and over. Giving each age band its own
share of the calls fixes most of this at a small cost.

| Rule | Age gap in no-shows reached | No-shows reached |
|---|---|---|
| One list for everyone | 41 points | 1,685 |
| **Quota per age band** | **5 points** | 1,595 |

![Who gets reached, by age](reports/figures/fairness_age.png)

The gender gap on the single list is smaller: 30% of women's no-shows are reached and 24% of men's.

The [model card](MODEL_CARD.md) covers intended use, limits and the full fairness results.

## Run it

Needs Python 3.10 or newer.

```bash
git clone https://github.com/YOUR-USERNAME/patient-no-show-predictor
cd patient-no-show-predictor
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

**Try it with made-up patients** (no download):

```bash
python -m noshow.train --synthetic
streamlit run app.py
```

**Reproduce the results above.** Get the dataset by following [data/README.md](data/README.md), then:

```bash
python -m noshow.train
streamlit run app.py
```

Small differences are possible with other library versions.

Run the tests with `pytest`.

## Choices that matter

- **Only facts known in time.** The list is made the evening before. A patient's history therefore
  counts outcomes up to two days before the visit. A test checks that a visit's own outcome cannot
  leak into its features.
- **Text reminders are left out of the model.** The data shows more no-shows among people who got a
  text. In this data, texts only went to visits booked three or more days ahead, which are missed
  more often anyway. A text is also the decision being made, not something known beforehand.
- **Gender and neighbourhood are left out.** Adding either changed the AUC by less than 0.001.
  Neighbourhood can also stand in for income or race.
- **Age stays in, with a safeguard.** Without it the AUC falls from 0.60 to 0.58. The app therefore
  balances calls across age bands by default.
- **Ranking within each day, not a fixed score.** No-shows fell from 29.6% in the training period to
  26.2% in the test period. A fixed cut-off set for 20% of patients would have flagged 27%.

## Layout

```
app.py                 Streamlit app: list, reasons, fairness check, performance
src/noshow/data.py     Loading, cleaning, made-up rows
src/noshow/features.py Features known at decision time
src/noshow/model.py    Models, date split, metrics
src/noshow/fairness.py Audit and age-band quotas
src/noshow/train.py    Runs everything and writes reports/
reports/               Metrics, fairness tables and figures from the real data
```

## Licence

The code is under the [MIT licence](LICENSE). The dataset has its own licence and is not included.

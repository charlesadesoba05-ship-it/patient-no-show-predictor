# Model card: patient no-show predictor

## Summary

| | |
|---|---|
| Model | XGBoost classifier, depth-4 trees, early stopping |
| Output | Estimated chance that a patient misses a visit booked at least one day ahead |
| Version | 1.0.0, December 2026 |
| Status | Portfolio project. Not validated for use in any clinic. |

## Intended use

**For:** deciding who gets extra help to attend, such as a phone call, a transport offer or an
easier time.

**Not for:**
- double-booking, cancelling or delaying a patient's care
- penalties or fees
- judging a patient's character or need for care
- same-day visits, which the model does not cover

If automatic texts are cheap, send them to everyone. Keep this list for scarce help such as calls.

## Data

Medical Appointment No Shows (Kaggle): 110,527 visits to public clinics in Vitória, Brazil, on 27
clinic days between 29 April and 8 June 2016. Six rows were removed: one with a negative age and
five booked after the visit date.

| Set | Visits booked ahead | No-show rate |
|---|---|---|
| Train | 35,616 | 29.6% |
| Validation | 13,257 | 29.6% |
| Test (30 May to 8 June) | 23,086 | 26.2% |

The same patient can appear in more than one set, as would happen in real use. The model only sees
that patient's earlier outcomes. Intervals below resample patients, not visits.

## Performance on the test period

| Measure | Value |
|---|---|
| ROC AUC | 0.601 (95% interval 0.594 to 0.611) |
| Average precision | 0.338 (no-show rate 0.262) |
| Brier score | 0.192 |
| No-shows reached by contacting 20% | 27.7%, or 1.39 times random |

**Scores run high.** The average predicted risk was 31% and the actual rate was 26%, because
no-shows became less common over the period. Use the ranking. Do not quote the percentages to
patients or staff as exact.

![Calibration](reports/figures/calibration.png)

## Fairness

Being on the list is a benefit, so the main question is: **of the patients who will miss a visit,
what share does the list reach in each group?** Selection is the riskiest 20% of each clinic day.

### Age

| Age | Visits | No-show rate | Reached, one list | Reached, age-band quotas |
|---|---|---|---|---|
| 0-17 | 5,055 | 29.7% | 38.4% | 27.5% |
| 18-34 | 4,884 | 32.5% | 44.3% | 27.2% |
| 35-49 | 4,542 | 26.9% | 23.9% | 28.1% |
| 50-64 | 5,156 | 21.0% | 8.5% | 23.8% |
| 65+ | 3,449 | 19.1% | 3.5% | 22.7% |

One list fails older patients: they miss fewer visits, so they rank low, and the ones who do need
help are almost never reached. Quotas set on the validation period cut the gap from 40.8 to 5.4
points. The cost is 90 fewer no-shows reached (1,685 to 1,595).

**The quotas use age to share out help.** That is a policy decision. A clinic should agree it with
its legal and clinical leads first, because the rules on using age differ by country.

### Gender

| Gender | Visits | No-show rate | Reached, one list |
|---|---|---|---|
| Women | 15,446 | 26.0% | 29.6% |
| Men | 7,640 | 26.7% | 24.3% |

The gap is about 5 points, and gender is not a model input. The data records only two genders.

Combined age and gender results are in `reports/fairness_age_and_gender.csv`.

### Not checked

Race and income are not in the data, so they could not be tested. Welfare status is a model input
and was not audited as a group. That is a gap to close before any real use.

## What drives the score

Age and the wait between booking and visit matter most, then booking hour and past no-shows. SHAP
values explain the model's score. They do not show why people miss visits.

![SHAP importance](reports/figures/shap_importance.png)

## Limits

- One city, six weeks, 2016. Expect worse results elsewhere until it is retrained.
- History is short, so most patients have few past visits to learn from.
- Some patients in the data had been texted, which may have changed whether they came.
- No reason for missing is recorded, such as cost, transport or work.
- The data shows who misses visits, not who would attend because of a call. Only a trial can show
  that.

## Before real use

1. Retrain and test on the clinic's own recent data.
2. Repeat the fairness audit, adding welfare status, language and ethnicity where lawful.
3. Run a trial that compares calls guided by the model with random calls.
4. Track the no-show rate, contact rate and age gap every month, and retrain if they drift.
5. Name a person who owns the model and can switch it off.

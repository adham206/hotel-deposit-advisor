# Hotel Revenue Manager: who should pay a deposit?

Almost 3 in 10 hotel bookings in 2025 were cancelled or never showed up. The hotel can ask at most 10% of new
bookings for a deposit. This project finds **which 10% to ask**, and puts the answer in a small app.

**Recommendation:** rank each new booking by `cancellation risk x nights` and ask the top 10% (only bookings with no
deposit yet). On bookings the model never saw, this is worth about **EGP 2.2 million a year**, against EGP 0.5 million
for a random 10%.

![Yearly net value of each deposit policy](figures/policy_value.png)

## Results

Trained on the first 70% of bookings by date (1,238), tested on the last 30% (531).

| Method | Cancellations caught in the top 10% | Lift vs random | ROC AUC |
|---|---|---|---|
| Random 10% (baseline) | 9.9% | 1.0x | 0.50 |
| Owner's rule: longest lead time | 26.2% | 2.6x | 0.76 |
| **Logistic regression (chosen)** | **30.3%** | **3.0x** | **0.78** |
| Decision tree | 31.1% | 3.1x | 0.77 |
| Random forest | 30.3% | 3.0x | 0.77 |

The bootstrap 95% interval for the chosen model is 24.3% to 35.5%, so the result is not luck. The models are
statistically tied; the policy was chosen on the training bookings only, before looking at the test set.

### What the data says about the owner's hunches

| Hunch | Verdict |
|---|---|
| Bookings made far ahead cancel more | **True.** 8% cancel when booked within a week of arrival, 65% when booked 3+ months ahead |
| Gold members never cancel | **False.** 24% of Gold bookings cancel |
| Resort guests are less reliable | **False.** They book further ahead; at equal lead time the two hotels are close |

![Cancellation rises with lead time](figures/h1_lead_time.png)

## The app

A Streamlit deposit advisor in `gui/` that loads the notebook's saved model:

- **New booking:** enter a booking and get its risk, the deposit decision and the reasons behind it.
- **Score a file:** upload a CSV or Excel file of bookings and download the decision for each one.
- **Policy and results:** value of each policy, model comparison and all the charts.

![The deposit advisor scoring a new booking](docs/app.png)

## Run it

**Windows:** download the project and double-click `gui\run_app.bat`. The first run installs the packages (needs
[Python](https://www.python.org/downloads/), 3.13 was used here, and internet), then the app opens at http://localhost:8501.

**By hand,** from the project folder:

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
cd gui
..\.venv\Scripts\python.exe -m streamlit run app.py
```

To rebuild everything, open `hotel_deposit.ipynb` with the `.venv` kernel and **Run All** (about a minute). It writes the
charts to `figures/` and the model to `gui/models/deposit_model.joblib`; re-run it if your scikit-learn version differs.

## What is in here

| File | What it is |
|---|---|
| `hotel_deposit.ipynb` | The full analysis: cleaning, hunches, models, deposit policy, booking groups, extra checks |
| `docs/report.pdf` | The written report |
| `docs/slides.pdf` | The presentation |
| `docs/analytic_plan.pdf` | The one-page analytic plan |
| `gui/` | The deposit advisor app, its start file and the saved model |
| `data/` | Raw files, plus `bookings_clean.csv` and `prep_log.csv` written by the notebook |
| `figures/` | Charts written by the notebook |

**Built with** Python, pandas, scikit-learn, matplotlib and Streamlit.

## Limits

- One year of data and 122 cancellations in the test set, so results can move by a few points.
- The value uses the brief's assumptions: EGP 6,800 per room-night, a deposit prevents half of the cancellations, and 5%
  of the guests asked book elsewhere. The policy still pays off if a deposit prevents more than about 8%.
- Country and age are model inputs: check flag rates for fairness before any real use.

## Author

Adham Hany Ibrahim. Course project for Computational Tools for Data Science.

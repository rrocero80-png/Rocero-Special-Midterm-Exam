# Smart Mobility Demand Prediction and Decision Support System

Systems Analysis and Design – Midterm Practical Examination.
A Streamlit decision-support app that predicts **hourly bike-rental demand** (`cnt`) from weather, calendar and time inputs, compares three regression models, and turns the prediction into a Low / Moderate / High operational recommendation.

---

## 1. Quick start

```bash
git clone <your-repo-url>
cd smart-mobility-dss
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.model_training        # optional: trains models, writes models/ and documentation/model_comparison.md
python -m tests.run_test_cases      # optional: runs the test cases, writes documentation/test_results.md
streamlit run app.py
```

`hour.csv` is downloaded automatically from UCI on first run. If you are offline, download the ZIP and put `hour.csv` in `data/` (see `data/README.md`).
If `models/` is empty, the app trains the models itself on first launch (a few seconds).

**Dataset:** UCI Bike Sharing Dataset – `hour.csv`
Page: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
ZIP: https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip

## 2. Project structure

```
app.py                       Streamlit app (Overview | Predict Demand | Model Evaluation | About)
requirements.txt
src/data_preprocessing.py    load/download, inspection, chronological split, input encoding
src/model_training.py        3 pipelines, metrics, best-model selection, save/load
src/recommendation.py        rounding, non-negative display, Low/Moderate/High thresholds
tests/run_test_cases.py      executes the documented test cases against the real models
documentation/               SAD diagrams (PNG + PDF), test cases, generated results
screenshots/                 put your screenshots here (see section 9)
```

---

## 3. Task 1 – Problem analysis and requirements

**Problem and objective.** The city transportation office sets bike availability from historical summaries and manual estimates, causing shortages in busy hours and idle bikes in quiet ones. The system estimates hourly rental demand from expected conditions and gives a simple Low / Moderate / High recommendation so fleet allocation can be planned with evidence.

**Stakeholders and information needs**

| Stakeholder | Information need |
|---|---|
| Operations manager | Expected demand for a given hour/weather, and what to do (add, keep, or reduce bikes) |
| Fleet / rebalancing crew | Which time slots are likely high-demand, to pre-position bikes |
| City transportation planner | Seasonal and weather patterns and how reliable the forecast is (error metrics) |
| Maintenance supervisor | Low-demand windows suitable for servicing bikes |

**Functional requirements**
1. FR1 – Load the hourly dataset and show size, average rentals and summary charts.
2. FR2 – Accept scenario inputs (season, month, hour, weekday, weather, temperature, humidity, wind, holiday).
3. FR3 – Generate the predicted hourly count at run time from a trained model; show it rounded and never negative.
4. FR4 – Let the user choose a model and display a comparison table (MAE, MSE, RMSE, R²).
5. FR5 – Translate the prediction into a Low / Moderate / High recommendation with disclosed thresholds.
6. FR6 – Display the data source, target variable and model features.

**Non-functional requirements**
1. NFR1 – Usability: one-screen form with sensible defaults and plain-language labels.
2. NFR2 – Performance: a prediction returns in under a second after models are loaded.
3. NFR3 – Reliability/validity: chronological split, no target leakage, preprocessing fitted on training data only.
4. NFR4 – Maintainability: separate modules for data, training and recommendation; pinned minimum versions in `requirements.txt`.

**Input – Process – Output**
- **Input:** historical `hour.csv` (training) and user scenario values (prediction).
- **Process:** clean/sort → chronological split → fit & evaluate models → encode user input → model prediction → threshold classification.
- **Output:** predicted rentals/hour, demand level + recommended action, model comparison metrics, dashboards.

---

## 4. Task 2 – Dataset and preparation

- **Source:** UCI `hour.csv` (17,379 hourly records, 17 columns, no missing values in the official file – the app displays the actual record count, data types and missing-value counts under *Overview → Data inspection*).
- **Target (y):** `cnt`.
- **Predictors (10):** `season, mnth, hr, weekday, weathersit` (categorical) and `holiday, workingday, temp, hum, windspeed` (numeric/binary).
- **Excluded:** `casual`, `registered` (they sum to `cnt` → target leakage), `instant` (record ID), `dteday` (raw date; information is carried by season/month/weekday/hour).
- **Exploratory charts (Overview page):** mean rentals by hour, by season, by weather, and working-day vs weekend by hour.
- **Management findings** (the app computes the exact figures live from the data):
  1. Demand follows a strong daily cycle – commute peaks on working days (morning and late afternoon) versus a single midday hump at weekends – so fleet levels should follow the hour, not a daily average.
  2. Demand is higher in warmer seasons and drops in poor weather – seasonal fleet sizing and weather-triggered adjustments are worthwhile.

**Assumptions**
- Time-aware split: rows sorted by date + hour; first 80 % train, last 20 % test.
- `yr` is not used. The prediction form describes a generic scenario, not a specific year, so no year/trend term is modelled (listed as a future improvement). `atemp` is dropped because it is highly correlated with `temp`.
- Dataset weather values are normalised; the form uses real units and converts them (temp = °C/41, hum = %/100, wind = km/h/67). `workingday` is derived (not weekend and not holiday).
- Linear Regression uses one-hot encoding + standardisation; both are fitted inside the sklearn `Pipeline` on training data only.

---

## 5. Task 3 – Models and evaluation

| Model | Settings |
|---|---|
| Linear Regression (baseline) | one-hot categoricals + scaled numerics |
| Decision Tree Regressor | `max_depth=10, min_samples_leaf=5` |
| Random Forest Regressor | `n_estimators=200, min_samples_leaf=2` |

All three use the same predictors and the same chronological train/test partitions.

**Results (held-out test set)** – run `python -m src.model_training`, then paste the printed table here (it is also saved to `documentation/model_comparison.md` and shown in the app under *Model Evaluation*):

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Linear Regression | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Decision Tree | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Random Forest | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

**Best model:** the one with the lowest test RMSE (MAE and R² are checked alongside). Write 2–3 sentences here after you see your numbers, e.g. why the winner suits non-linear hour × weather patterns, and note that a higher R² alone does not prove operational effectiveness – errors of roughly the RMSE in bikes/hour remain.

> Note: the best model is selected on the same test set used for reporting, so the reported score is slightly optimistic. A separate validation split would avoid this.

**What the metrics tell management:** MAE is the average miss in bikes per hour; RMSE punishes large misses (important for shortages at peak hours); R² is the share of demand variation the model explains.

---

## 6. Task 4 – Streamlit application

| Requirement | Where |
|---|---|
| A. Overview dashboard | *Overview*: records, columns, average and peak rentals, four charts |
| B. Prediction form + Predict button | *Predict Demand* |
| C. Rounded, non-negative result | `recommendation.display_count()` |
| D. Model selection and comparison | model dropdown + all-model table; *Model Evaluation* metrics table |
| E. Decision support | Low / Moderate / High with disclosed thresholds |
| F. Data transparency | *About / Data Source* |

**Recommendation thresholds (not official standards):** computed from the *training* data – Low < 25th percentile of hourly demand, High ≥ 75th percentile, Moderate in between. The exact values are shown in the app.

**How input becomes a prediction:** form values → `build_input_row()` (unit conversion, derived `workingday`) → one-row DataFrame → trained sklearn Pipeline `.predict()` → rounded, floored at 0 → threshold classification. The *Predict* page has an expander showing this row and the raw model output.

---

## 7. Task 5 – SAD design

Diagrams are in `documentation/` (`sad_diagrams.pdf`, PNGs regenerated with `python documentation/make_diagrams.py`).

**Use case diagram**
![Use case](documentation/use_case_diagram.png)

**Context diagram (Level 0)**
![Context](documentation/context_diagram.png)

**System architecture**
![Architecture](documentation/architecture_diagram.png)

### Test cases
Full table with executed results: `documentation/test_cases.md` (design) and `documentation/test_results.md` (generated by `python -m tests.run_test_cases`).

| ID | Type | Input | Expected |
|---|---|---|---|
| TC1 | Valid input | Summer, July, 17:00, Wed, clear, 28 °C, 50 %, 10 km/h | Whole non-negative count from every model; level assigned |
| TC2 | Boundary | Winter, Jan, 00:00, Sunday holiday, heavy rain, 0 °C, 100 %, max wind | No error/NaN; displayed counts never negative |
| TC3 | Model output | Same conditions at 17:00 vs 03:00 | 17:00 prediction higher than 03:00 |
| TC4 | Data rules | Feature list and split | No casual/registered/instant/cnt in features; train strictly earlier than test; ≈80/20 |
| TC5 | Boundary | Counts at the Low/High thresholds | Low, Moderate, Moderate, High |
| TC6 | Model output | Recorded metrics | RMSE² = MSE, RMSE ≥ MAE, R² ≤ 1 |

### Limitations and future improvement
1. Only two years of data from one system; demand patterns, fleet size and ridership growth may have changed, so accuracy on new periods can be lower than the test score.
2. Predictions are city-wide hourly totals, without stations, events, holidays beyond one flag, or real-time availability; weather inputs must be forecasts the user supplies.
3. *Future improvement:* add a year/trend term, lag features and a rolling-origin (time-series) validation, and connect a live weather-forecast feed.

**Risks of relying on the prediction:** under-prediction at peak hours still leaves shortages; the Low/Moderate/High bands are planning aids only; the model should support, not replace, operator judgement.

---

## 8. Defense notes
- **Why these predictors / why exclude casual & registered?** They are components of `cnt`; using them would leak the answer. `instant` is just an ID.
- **Train vs test data:** training data fits the model; later, unseen test data measures how it generalises. Chronological order prevents using the future to predict the past.
- **Input → prediction:** see section 6.
- **Decision from prediction:** pre-position or reduce bikes by hour; risk is error of about one RMSE and drift over time.

## 9. Screenshots (required for submission)
After running the app, save screenshots into `screenshots/`:
`01_overview.png`, `02_predict.png`, `03_model_evaluation.png`, `04_about.png`.

## 10. Credits and integrity
Dataset: Fanaee-T, H., & Gama, J. (2013), *Bike Sharing Dataset*, UCI Machine Learning Repository. Built with Streamlit, pandas, NumPy, scikit-learn and matplotlib. If AI tools were used, disclose it as your instructor requires and make sure you can explain every line.

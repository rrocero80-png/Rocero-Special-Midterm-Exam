"""Smart Mobility Demand Prediction and Decision Support System (Streamlit).

Run:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import data_preprocessing as dp
from src import model_training as mt
from src import recommendation as rec

st.set_page_config(page_title="Smart Mobility DSS", page_icon="🚲", layout="wide")


# ---------------------------------------------------------------- cached loaders
@st.cache_data(show_spinner="Loading hour.csv ...")
def get_data() -> pd.DataFrame:
    return dp.load_data()


@st.cache_resource(show_spinner="Loading / training models ...")
def get_artifacts(_df: pd.DataFrame) -> dict:
    return mt.load_artifacts(_df)


try:
    df = get_data()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

art = get_artifacts(df)
models, results, meta = art["models"], art["results"], art["meta"]
thresholds = meta["thresholds"]
best_model = meta["best_model"]

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🚲 Smart Mobility DSS")
page = st.sidebar.radio("Navigate", ["Overview", "Predict Demand",
                                     "Model Evaluation", "About / Data Source"])
st.sidebar.caption("Predictive decision-support prototype built for a Systems "
                   "Analysis and Design midterm examination.")


# ================================================================ OVERVIEW
def page_overview():
    st.title("Overview Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Columns", df.shape[1] - 1)  # minus helper 'timestamp'
    c3.metric("Average rentals / hour", f"{df[dp.TARGET].mean():.1f}")
    c4.metric("Peak hourly rentals", f"{df[dp.TARGET].max():,}")
    st.caption(f"Period covered: {df['dteday'].min().date()} to {df['dteday'].max().date()}")

    left, right = st.columns(2)
    with left:
        st.subheader("Average rentals by hour of day")
        by_hr = df.groupby("hr")[dp.TARGET].mean()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(by_hr.index, by_hr.values, color="#2a7ab0")
        ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean rentals (cnt)")
        ax.set_xticks(range(0, 24, 2))
        st.pyplot(fig); plt.close(fig)
    with right:
        st.subheader("Average rentals by season")
        by_season = df.groupby("season")[dp.TARGET].mean().rename(index=dp.SEASONS)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(by_season.index, by_season.values, color="#3b9a5b")
        ax.set_ylabel("Mean rentals (cnt)")
        st.pyplot(fig); plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("Average rentals by weather situation")
        by_w = df.groupby("weathersit")[dp.TARGET].mean()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar([f"{k}" for k in by_w.index], by_w.values, color="#d98b2b")
        ax.set_xlabel("weathersit (1 = clear ... 4 = heavy rain/snow)")
        ax.set_ylabel("Mean rentals (cnt)")
        st.pyplot(fig); plt.close(fig)
    with right:
        st.subheader("Working day vs non-working day, by hour")
        pivot = df.pivot_table(index="hr", columns="workingday", values=dp.TARGET, aggfunc="mean")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for col, label in [(1, "Working day"), (0, "Weekend / holiday")]:
            if col in pivot:
                ax.plot(pivot.index, pivot[col], marker="o", ms=3, label=label)
        ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean rentals (cnt)"); ax.legend()
        st.pyplot(fig); plt.close(fig)

    peak_hr = int(by_hr.idxmax())
    best_season = by_season.idxmax()
    st.subheader("Findings for management (computed from the data)")
    st.markdown(
        f"* Demand peaks around **{peak_hr}:00** (mean {by_hr.max():.0f} rentals/hour), "
        f"versus {by_hr.min():.0f} at the quietest hour - fleet availability should follow the daily cycle.\n"
        f"* **{best_season}** has the highest average demand "
        f"({by_season.max():.0f}/hour vs {by_season.min():.0f} in {by_season.idxmin()}) - "
        "seasonal fleet sizing and maintenance windows can be planned around it.\n"
        f"* Bad weather lowers rentals: weather class 1 averages {by_w.iloc[0]:.0f}/hour "
        f"versus {by_w.iloc[-1]:.0f} for class {by_w.index[-1]}."
    )

    with st.expander("Data inspection: types and missing values"):
        info = dp.inspect_data(df.drop(columns=["timestamp"]))
        st.write(f"{info['records']:,} records x {info['columns']} columns")
        st.dataframe(info["dtypes"].join(info["missing"]))
        st.dataframe(df.drop(columns=["timestamp"]).head(10))


# ================================================================ PREDICT
def page_predict():
    st.title("Predict Hourly Bike Rental Demand")
    st.write("Enter a scenario, choose a model and press **Predict**. The prediction is "
             "generated at run time by the trained model - nothing is hard-coded.")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            season = st.selectbox("Season", list(dp.SEASONS), format_func=dp.SEASONS.get, index=2)
            month = st.selectbox("Month", list(dp.MONTHS), format_func=dp.MONTHS.get, index=6)
            hour = st.slider("Hour of day", 0, 23, 17)
        with c2:
            weekday = st.selectbox("Day of week", list(dp.WEEKDAYS), format_func=dp.WEEKDAYS.get, index=3)
            holiday = st.checkbox("Public holiday")
            weather = st.selectbox("Weather situation", list(dp.WEATHER),
                                   format_func=lambda k: f"{k} - {dp.WEATHER[k]}")
        with c3:
            temp_c = st.slider("Temperature (°C)", 0.0, dp.TEMP_MAX_C, 25.0, 0.5)
            hum = st.slider("Humidity (%)", 0, 100, 50)
            wind = st.slider("Wind speed (km/h)", 0.0, dp.WIND_MAX_KMH, 10.0, 0.5)
        model_name = st.selectbox("Model", list(models),
                                  index=list(models).index(best_model),
                                  help=f"Default is the best model on the test set: {best_model}")
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return

    row = dp.build_input_row(season, month, hour, weekday, holiday, weather, temp_c, hum, wind)
    raw = float(models[model_name].predict(row)[0])
    count = rec.display_count(raw)
    level = rec.classify(count, thresholds)

    st.divider()
    r1, r2 = st.columns([1, 2])
    r1.metric(f"Predicted rentals ({model_name})", f"{count} bikes / hour")
    rmse = float(results.loc[model_name, "RMSE"])
    r1.caption(f"Typical error on the test set: about ±{rmse:.0f} bikes (RMSE).")
    colour = {"Low": "info", "Moderate": "warning", "High": "success"}[level]
    getattr(r2, colour)(f"**{level} demand.** {rec.ACTIONS[level]}")
    r2.caption(f"Thresholds (data-derived, NOT official standards): Low < {thresholds['low_max']}, "
               f"Moderate {thresholds['low_max']}-{thresholds['high_min'] - 1}, "
               f"High ≥ {thresholds['high_min']} bikes/hour.")

    st.subheader("All models for the same scenario")
    cmp = pd.DataFrame({
        "Model": list(models),
        "Predicted rentals": [rec.display_count(m.predict(row)[0]) for m in models.values()],
    })
    cmp["Demand level"] = cmp["Predicted rentals"].map(lambda c: rec.classify(c, thresholds))
    st.dataframe(cmp, hide_index=True, use_container_width=True)

    with st.expander("How the input reached the model (traceability)"):
        st.write("Form values -> converted to the dataset's scale (temp/41, hum/100, wind/67; "
                 "`workingday` derived) -> this single row is passed to the trained pipeline:")
        st.dataframe(row)
        st.write(f"Raw model output: {raw:.2f} -> rounded and floored at 0 -> **{count}**")


# ================================================================ EVALUATION
def page_evaluation():
    st.title("Model Evaluation")
    st.write(f"Chronological split: **train** {meta['train_start'][:10]} → {meta['train_end'][:10]} "
             f"({meta['n_train']:,} rows); **test** {meta['test_start'][:10]} → {meta['test_end'][:10]} "
             f"({meta['n_test']:,} rows). All models use the same predictors and partitions.")

    table = results[["MAE", "MSE", "RMSE", "R2"]].copy()
    st.dataframe(table.style.format("{:.3f}").highlight_min(subset=["MAE", "MSE", "RMSE"], color="#c8e6c9")
                 .highlight_max(subset=["R2"], color="#c8e6c9"), use_container_width=True)
    st.success(f"Best model on the held-out test set (lowest RMSE): **{best_model}**")
    st.caption("MAE / RMSE are in rental-count units (lower is better). R² closer to 1 means a better "
               "fit. A high R² alone does not prove the system is operationally effective.")

    _, test = dp.chronological_split(df)
    X_test, y_test = dp.get_xy(test)
    pred = models[best_model].predict(X_test)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Actual vs predicted - last 7 days of test set ({best_model})")
        n = 24 * 7
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(test["timestamp"].iloc[-n:], y_test.iloc[-n:], label="Actual", lw=1.5)
        ax.plot(test["timestamp"].iloc[-n:], np.clip(pred[-n:], 0, None), label="Predicted", lw=1.5)
        ax.set_ylabel("Rentals / hour"); ax.legend(); fig.autofmt_xdate()
        st.pyplot(fig); plt.close(fig)
    with c2:
        st.subheader("RMSE by model")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(results.index, results["RMSE"], color=["#2a7ab0", "#d98b2b", "#3b9a5b"][:len(results)])
        ax.set_ylabel("RMSE (rentals)")
        st.pyplot(fig); plt.close(fig)

    forest = models.get("Random Forest")
    if forest is not None:
        st.subheader("Random Forest feature importance")
        imp = pd.Series(forest.named_steps["model"].feature_importances_,
                        index=dp.FEATURES).sort_values()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.barh(imp.index, imp.values, color="#3b9a5b")
        st.pyplot(fig); plt.close(fig)

    st.subheader("Why this model?")
    st.write(f"{best_model} achieved the lowest test RMSE and MAE among the compared models, so it is the "
             "default for predictions. It is chosen because its errors on unseen, later data are "
             "smallest, not because R² alone is high; the models still err by roughly the RMSE above, "
             "so predictions are planning estimates, not guarantees.")


# ================================================================ ABOUT
def page_about():
    st.title("About / Data Source")
    st.markdown(f"""
**Dataset:** UCI Bike Sharing Dataset - `hour.csv`
([dataset page]({dp.DATASET_PAGE}) · [ZIP]({dp.DATASET_ZIP_URL}))

**Target variable (y):** `{dp.TARGET}` - total hourly rentals.

**Model features ({len(dp.FEATURES)}):** `{', '.join(dp.FEATURES)}`

**Excluded on purpose:** `casual`, `registered` (they add up to `cnt` → target leakage),
`instant` (record ID), `dteday` (raw date; its information is in season/month/weekday),
`yr` and `atemp` (see README assumptions).

**Split:** chronological 80/20 - earlier rows train, later rows test; preprocessing is fitted on training data only.

**Recommendation thresholds:** Low < {thresholds['low_max']} ≤ Moderate < {thresholds['high_min']} ≤ High
(25th / 75th percentile of training demand). These are planning aids, **not official operational standards**.

**Limitations:** two years of one city's data; no event/holiday-specific effects beyond a holiday flag;
no trend (year) term; predictions are city-wide totals, not per-station.
""")
    st.dataframe(pd.DataFrame({
        "Feature": dp.FEATURES,
        "Type": ["categorical"] * len(dp.CATEGORICAL) + ["numeric / binary"] * len(dp.NUMERIC),
    }), hide_index=True)


{"Overview": page_overview, "Predict Demand": page_predict,
 "Model Evaluation": page_evaluation, "About / Data Source": page_about}[page]()

"""Train and compare Linear Regression, Decision Tree and Random Forest.

Run from the project root:  python -m src.model_training
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from . import data_preprocessing as dp
from . import recommendation as rec

MODELS_DIR = dp.ROOT / "models"
DOCS_DIR = dp.ROOT / "documentation"
RANDOM_STATE = 42


def build_models() -> dict[str, Pipeline]:
    """All three models see the SAME predictor set (dp.FEATURES).

    The linear baseline needs one-hot encoding + scaling; the tree models do not.
    Every transformer lives inside the Pipeline, so it is fitted on training data only.
    """
    linear_prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), dp.CATEGORICAL),
        ("num", StandardScaler(), dp.NUMERIC),
    ])
    tree_prep = ColumnTransformer([("all", "passthrough", dp.FEATURES)])
    return {
        "Linear Regression": Pipeline([("prep", linear_prep), ("model", LinearRegression())]),
        "Decision Tree": Pipeline([("prep", tree_prep), ("model", DecisionTreeRegressor(
            max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE))]),
        "Random Forest": Pipeline([("prep", tree_prep), ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE))]),
    }


def evaluate(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train_all(df: pd.DataFrame) -> dict:
    """Chronological 80/20 split -> fit each model on train -> score on test."""
    train, test = dp.chronological_split(df)
    X_train, y_train = dp.get_xy(train)
    X_test, y_test = dp.get_xy(test)

    models, rows = build_models(), []
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        rows.append({"Model": name, **evaluate(y_test, pipe.predict(X_test))})

    results = pd.DataFrame(rows).set_index("Model")
    best = results["RMSE"].idxmin()  # lowest test RMSE (MAE/R2 are checked alongside)
    meta = {
        "best_model": best,
        "n_train": len(train), "n_test": len(test),
        "train_start": str(train["timestamp"].min()), "train_end": str(train["timestamp"].max()),
        "test_start": str(test["timestamp"].min()), "test_end": str(test["timestamp"].max()),
        "features": dp.FEATURES, "target": dp.TARGET, "excluded": dp.EXCLUDED,
        "thresholds": rec.thresholds_from_training(y_train),
        "results": results.round(4).to_dict(orient="index"),
    }
    return {"models": models, "results": results, "meta": meta}


def save_artifacts(art: dict) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)
    for name, pipe in art["models"].items():
        joblib.dump(pipe, MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(art["meta"], indent=2))
    table = art["results"].round(3).reset_index().to_markdown(index=False) \
        if _has_tabulate() else art["results"].round(3).reset_index().to_string(index=False)
    (DOCS_DIR / "model_comparison.md").write_text(
        "# Model comparison (held-out chronological test set)\n\n"
        f"Train: {art['meta']['train_start']} -> {art['meta']['train_end']} ({art['meta']['n_train']} rows)\n\n"
        f"Test:  {art['meta']['test_start']} -> {art['meta']['test_end']} ({art['meta']['n_test']} rows)\n\n"
        f"```\n{table}\n```\n\nBest model by test RMSE: **{art['meta']['best_model']}**\n")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def load_artifacts(df: pd.DataFrame) -> dict:
    """Load saved models if present, otherwise train now (used by the Streamlit app)."""
    meta_path = MODELS_DIR / "metrics.json"
    try:
        meta = json.loads(meta_path.read_text())
        models = {n: joblib.load(MODELS_DIR / f"{n.lower().replace(' ', '_')}.joblib")
                  for n in meta["results"]}
        results = pd.DataFrame(meta["results"]).T.rename_axis("Model")
        return {"models": models, "results": results, "meta": meta}
    except Exception:
        art = train_all(df)
        try:
            save_artifacts(art)
        except OSError:
            pass
        return art


if __name__ == "__main__":
    data = dp.load_data()
    artifacts = train_all(data)
    save_artifacts(artifacts)
    print(artifacts["results"].round(3).to_string())
    print("\nBest model (lowest test RMSE):", artifacts["meta"]["best_model"])
    print("Demand thresholds:", artifacts["meta"]["thresholds"])

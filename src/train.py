"""Train, tune and compare models. Run from the project root:

    python src/train.py
"""
import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES, ROOT, TARGET, make_dataset

TEST_START = "2025-01-01"
SEED = 42
N_JOBS = max(1, min(8, (os.cpu_count() or 2) - 2))  # leave some cores free
N_CANDIDATES = 30
PARAM_GRID = {
    "iterations": [100, 200, 400],
    "depth": [2, 3, 4, 6],
    "learning_rate": [0.02, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 10, 30],
}


def linear():
    return make_pipeline(StandardScaler(), LinearRegression())


def catboost(**params):
    return CatBoostRegressor(
        loss_function="RMSE", random_seed=SEED, thread_count=1,
        verbose=False, allow_writing_files=False, **params,
    )


def fit_predict(model, target, train, test):
    """Fit on train and return arrivals predicted for test.

    target="raw"    learn the arrivals themselves.
    target="change" learn log(arrivals / same month last year). Tree models
                    cannot predict beyond the range they saw in training, and
                    this lets them follow growth.
    """
    if target == "raw":
        model.fit(train[FEATURES], train[TARGET])
        pred = model.predict(test[FEATURES])
    else:
        train = train[train["usable"]]
        model.fit(train[FEATURES], np.log(train[TARGET] / train["lag_12"]))
        pred = test["lag_12"] * np.exp(model.predict(test[FEATURES]))
    return np.clip(np.asarray(pred, dtype=float), 0, None)


def cv_mae(build, target, train):
    """Mean MAE over expanding-window folds (always train on the past).

    Closure months are left out of the score for every model alike.
    """
    scores = []
    for fit_idx, val_idx in TimeSeriesSplit(n_splits=5).split(train):
        val = train.iloc[val_idx]
        val = val[val["usable"]]
        if val.empty:
            continue
        pred = fit_predict(build(), target, train.iloc[fit_idx], val)
        scores.append(mean_absolute_error(val[TARGET], pred))
    return float(np.mean(scores))


def tune(train):
    candidates = [
        (target, params)
        for target in ("raw", "change")
        for params in ParameterSampler(PARAM_GRID, N_CANDIDATES, random_state=SEED)
    ]
    scores = Parallel(n_jobs=N_JOBS)(
        delayed(cv_mae)(lambda p=params: catboost(**p), target, train)
        for target, params in candidates
    )
    rows = [{"target": t, **p, "cv_mae": s} for (t, p), s in zip(candidates, scores)]
    return pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)


def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": r2_score(y, pred),
        "MAPE_%": float(np.mean(np.abs(y - pred) / y) * 100),
    }


def main():
    data = make_dataset()
    train = data[data["Date"] < TEST_START].reset_index(drop=True)
    test = data[data["Date"] >= TEST_START].reset_index(drop=True)
    print(f"Train: {len(train)} months, test: {len(test)} months")

    tuning = tune(train)
    print("\nBest CatBoost settings by cross-validation:")
    print(tuning.head().to_string(index=False))

    def best(target):
        row = tuning[tuning["target"] == target].iloc[0]
        params = {k: row[k].item() for k in PARAM_GRID}
        return params, float(row["cv_mae"])

    raw_params, raw_cv = best("raw")
    change_params, change_cv = best("change")

    folds = [train.iloc[v] for _, v in TimeSeriesSplit(n_splits=5).split(train)]
    folds = [f[f["usable"]] for f in folds]
    naive_cv = float(np.mean(
        [mean_absolute_error(f[TARGET], f["lag_12"]) for f in folds if len(f)]))

    # name: (predictions on the test months, cross-validation MAE)
    runs = {
        "Same month last year": (test["lag_12"].to_numpy(), naive_cv),
        "Linear Regression": (
            fit_predict(linear(), "raw", train, test), cv_mae(linear, "raw", train)),
        "Linear Regression (change)": (
            fit_predict(linear(), "change", train, test),
            cv_mae(linear, "change", train)),
        "CatBoost default": (
            fit_predict(catboost(), "raw", train, test),
            cv_mae(catboost, "raw", train)),
        "CatBoost tuned (raw)": (
            fit_predict(catboost(**raw_params), "raw", train, test), raw_cv),
        "CatBoost tuned (change)": (
            fit_predict(catboost(**change_params), "change", train, test), change_cv),
    }
    results = pd.DataFrame(
        {name: {"CV_MAE": cv, **metrics(test[TARGET], p)} for name, (p, cv) in runs.items()}
    ).T
    print(f"\nTest results ({TEST_START[:7]} onwards):")
    print(results.round(3).to_string())

    # Choose the CatBoost version on cross-validation, never on the test set.
    target = "change" if change_cv <= raw_cv else "raw"
    params = change_params if target == "change" else raw_params

    # Refit on all months so the app's model knows the latest data.
    final = catboost(**params)
    fit_predict(final, target, data, data.tail(1))

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    final.save_model(str(out / "catboost_model.cbm"))
    results.to_csv(out / "metrics.csv", index_label="model")
    tuning.to_csv(out / "tuning_results.csv", index=False)
    predictions = test[["Date", TARGET]].copy()
    for name, (p, _) in runs.items():
        predictions[name] = p
    predictions.to_csv(out / "test_predictions.csv", index=False)
    (out / "model_info.json").write_text(json.dumps({
        "target": target, "params": params, "features": FEATURES,
        "trained_through": str(data["Date"].max().date()),
        "test_start": TEST_START,
    }, indent=2))
    print(f"\nSaved model (target={target}, {params}) to {out}")


if __name__ == "__main__":
    main()

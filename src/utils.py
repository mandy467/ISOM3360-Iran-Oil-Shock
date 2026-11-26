"""Shared helpers: load the panel, split by time, score models, log results.

Use these in every notebook so all models are compared on exactly the same data.
"""
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit

from config import (INFLATION_STRESS_THRESHOLD, MODEL_LOG, PROCESSED,
                    TEST_START_YEAR, TRAIN_END_YEAR)


def load_panel(target="stress_next"):
    """Panel rows that have a target value."""
    panel = pd.read_csv(PROCESSED / "panel.csv")
    return panel.dropna(subset=[target]).reset_index(drop=True)


def time_split(df, features, target="stress_next"):
    """Train on years <= TRAIN_END_YEAR, test on years >= TEST_START_YEAR.

    No random shuffling: we must not use the future to predict the past.
    """
    train = df[df["year"] <= TRAIN_END_YEAR]
    test = df[df["year"] >= TEST_START_YEAR]
    return train[features], test[features], train[target], test[target]


def evaluate(y_true, y_pred, y_prob=None):
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_prob)
    return {k: round(v, 4) for k, v in out.items()}


def log_result(model_name, params, metrics, notes=""):
    """Record one experiment in results/model_log.csv (our 'effort' record).

    Re-running the same experiment (same name and params) replaces its old row,
    so notebooks can be rerun from scratch without creating duplicates.
    """
    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "model": model_name, "params": str(params),
           **metrics, "notes": notes}
    new = pd.DataFrame([row])
    if MODEL_LOG.exists():
        old = pd.read_csv(MODEL_LOG)
        repeat = (old["model"] == row["model"]) & (old["params"] == row["params"])
        new = pd.concat([old[~repeat], new], ignore_index=True)
    columns = [c for c in new.columns if c != "notes"] + ["notes"]
    new[columns].to_csv(MODEL_LOG, index=False)
    return row


def year_folds(years, n_splits=4):
    """Time-ordered cross-validation folds that keep each calendar year whole.

    Plain TimeSeriesSplit cuts by row, which puts part of a year on each side.
    Here we split the list of years, then find the rows belonging to those years.
    Returns (fit_rows, validation_rows) position pairs, usable as GridSearchCV's cv.
    """
    years = np.asarray(years)
    unique_years = np.sort(np.unique(years))
    folds = []
    for fit, val in TimeSeriesSplit(n_splits=n_splits).split(unique_years):
        fit_rows = np.where(np.isin(years, unique_years[fit]))[0]
        val_rows = np.where(np.isin(years, unique_years[val]))[0]
        folds.append((fit_rows, val_rows))
    return folds


def cv_probabilities(model, X, y, years):
    """Probabilities for each validation year, from models fitted only on earlier years."""
    rows = []
    for fold, (fit_rows, val_rows) in enumerate(year_folds(years)):
        fitted = clone(model).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        rows.append(pd.DataFrame({"fold": fold, "y": y.iloc[val_rows].values,
                                  "prob": fitted.predict_proba(X.iloc[val_rows])[:, 1]}))
    return pd.concat(rows, ignore_index=True)


def cv_scores(model, X, y, years, threshold=0.5):
    """Average F1 and ROC-AUC across the validation folds (training years only)."""
    oof = cv_probabilities(model, X, y, years)
    f1s, aucs = [], []
    for _, part in oof.groupby("fold"):
        f1s.append(f1_score(part["y"], part["prob"] >= threshold, zero_division=0))
        aucs.append(roc_auc_score(part["y"], part["prob"]))
    return {"cv_f1": round(float(np.mean(f1s)), 4), "cv_auc": round(float(np.mean(aucs)), 4)}


def new_onset_recall(y_true, y_pred, current_inflation):
    """Share of NEW stress cases caught: inflation at or below 10% now, above 10% next year."""
    new_case = (np.asarray(y_true) == 1) & (np.asarray(current_inflation) <= INFLATION_STRESS_THRESHOLD)
    if new_case.sum() == 0:
        return np.nan
    return round(float(np.asarray(y_pred)[new_case].mean()), 4)


def run_experiment(name, model, df, features, notes, params=None, threshold=0.5, train_end=None):
    """Main test: CV on the training years, fit, score the test set, and log the result.

    train_end optionally stops training earlier (e.g. 2020) while keeping the same test rows.
    """
    X_tr, X_te, y_tr, y_te = time_split(df, features)
    if train_end is not None:
        keep = df.loc[X_tr.index, "year"] <= train_end
        X_tr, y_tr = X_tr[keep], y_tr[keep]
    cv = cv_scores(model, X_tr, y_tr, df.loc[X_tr.index, "year"], threshold)
    fitted = clone(model).fit(X_tr, y_tr)
    prob = fitted.predict_proba(X_te)[:, 1]
    pred = (prob >= threshold).astype(int)
    metrics = {**evaluate(y_te, pred, prob), **cv, "test_set": "main_2022_24",
               "new_onset_recall": new_onset_recall(y_te, pred, df.loc[X_te.index, "inflation_pct"]),
               "n_features": len(features)}
    params = {"features": features, "threshold": threshold, "train_end": train_end, **(params or {})}
    log_result(name, params, metrics, notes)
    return {"model": name, **metrics}, fitted


def run_shock_test(name, model, df, features, notes, params=None, threshold=0.5):
    """Second test: train on rows up to 2020, test on the 2021 rows (labelled with 2022 inflation)."""
    train, test = df[df["year"] <= 2020], df[df["year"] == 2021]
    fitted = clone(model).fit(train[features], train["stress_next"])
    prob = fitted.predict_proba(test[features])[:, 1]
    pred = (prob >= threshold).astype(int)
    metrics = {**evaluate(test["stress_next"], pred, prob), "test_set": "shock_2021_rows",
               "new_onset_recall": new_onset_recall(test["stress_next"], pred, test["inflation_pct"]),
               "n_features": len(features)}
    params = {"features": features, "threshold": threshold, **(params or {})}
    log_result(name, params, metrics, notes)
    return {"model": name, **metrics}, fitted

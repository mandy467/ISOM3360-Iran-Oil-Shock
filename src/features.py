"""Phase 2 data cleaning and feature engineering.

Every feature here uses only information known in year t (the current year or earlier),
so nothing from the future leaks in. Blank values stay blank; the Pipeline handles them.
"""
import numpy as np
import pandas as pd

from config import PROCESSED


def signed_log(values):
    """Log that also works for negative values (e.g. deflation or a stronger currency)."""
    return np.sign(values) * np.log1p(values.abs())


def add_features(panel):
    """Clean obvious data errors and add log, lag, change and interaction features."""
    p = panel.sort_values(["iso3", "year"]).reset_index(drop=True).copy()

    # Cleaning, based on the EDA checks in 02_eda
    p.loc[p["trade_pct_gdp"] == 0, "trade_pct_gdp"] = np.nan  # Venezuela 2010-11: a gap, not a real 0
    p["production_total_tbpd"] = p["production_total_tbpd"].clip(lower=0)  # negative output is impossible

    # Log transforms: compress skewed columns and extreme crisis values
    p["log_gdp_per_capita"] = np.log(p["gdp_per_capita_usd"])
    p["log_import_burden"] = np.log1p(p["import_burden_pct_gdp"])
    p["log_export_dependence"] = np.log1p(p["export_dependence_pct_gdp"])
    p["log_oil_intensity"] = np.log1p(p["oil_intensity"])
    p["log_production_crude"] = np.log1p(p["production_crude_tbpd"])
    p["slog_inflation"] = signed_log(p["inflation_pct"])
    p["slog_fx_change"] = signed_log(p["fx_change_pct"])

    # Lags: last year's value of a column, within the same country
    g = p.groupby("iso3")
    p["slog_inflation_lag1"] = g["slog_inflation"].shift(1)
    p["gdp_growth_lag1"] = g["gdp_growth_pct"].shift(1)
    p["slog_fx_change_lag1"] = g["slog_fx_change"].shift(1)

    # Year-on-year changes: is the situation getting better or worse?
    p["inflation_change"] = p["slog_inflation"] - p["slog_inflation_lag1"]
    p["gdp_growth_change"] = p["gdp_growth_pct"] - p["gdp_growth_lag1"]
    p["import_burden_change"] = p["log_import_burden"] - g["log_import_burden"].shift(1)
    p["oil_consumption_growth"] = g["oil_consumption_twh"].pct_change(fill_method=None) * 100

    # Interactions: the same price move should matter more for more exposed countries
    brent = p["brent_yoy_pct"] / 100
    p["shock_x_log_import"] = brent * p["log_import_burden"]
    p["shock_x_log_export"] = brent * p["log_export_dependence"]
    p["shock_x_log_intensity"] = brent * p["log_oil_intensity"]
    return p


def load_features(target="stress_next", keep_unlabelled=False):
    """Like load_panel(), with Phase 2 features and cluster labels added.

    Features are built on the full panel BEFORE dropping unlabelled rows, so lags are not
    lost when a neighbouring year has no target. keep_unlabelled=True keeps the 2025 rows
    needed for the 2026 scoring.
    """
    p = add_features(pd.read_csv(PROCESSED / "panel.csv"))
    clusters_file = PROCESSED / "clusters.csv"
    if clusters_file.exists():
        clusters = pd.read_csv(clusters_file)
        p = p.merge(clusters[["iso3", "cluster"]], on="iso3", how="left")
        dummies = pd.get_dummies(p["cluster"], prefix="cluster", dtype=float)
        p = pd.concat([p, dummies], axis=1)
    if not keep_unlabelled:
        p = p.dropna(subset=[target]).reset_index(drop=True)
    return p

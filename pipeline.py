"""
Freight rate prediction pipeline.

Usage:
    python pipeline.py

Reads train-test.csv, validation.csv and december-chart-inputs.csv from the
project root, trains a gradient-boosted model, validates it with a
time-based split (train on earlier months, validate on the most recent
month, since the real validation/December sets are entirely in the future
relative to train-test.csv), and writes:
    - validation_predictions.csv
    - december-chart-inputs.csv (predicted_rate column filled in place)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

TARGET = "posted_rate"
CAT_FEATURES = ["pickup", "delivery", "equipment"]
NUM_FEATURES = [
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "month",
    "day_of_week",
    "day_of_year",
]
FEATURES = CAT_FEATURES + NUM_FEATURES


MEDIANS: dict[str, float] = {}


def clean(df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Data-quality fix: a small number of weight values are negative
    # (impossible for a shipment weight) -- these look like a sign-entry
    # error, so take the magnitude instead of dropping the rows.
    df["weight"] = df["weight"].abs()
    # Impute missing weight/market_index with the training median.
    # Medians come from the labeled data only (fit=True) and are reused for
    # validation / December rows, so no file is imputed from its own values.
    if fit:
        MEDIANS["weight"] = df["weight"].median()
        MEDIANS["market_index"] = df["market_index"].median()
    df["weight"] = df["weight"].fillna(MEDIANS["weight"])
    df["market_index"] = df["market_index"].fillna(MEDIANS["market_index"])
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_of_week
    df["day_of_year"] = df["date"].dt.day_of_year
    for c in CAT_FEATURES:
        df[c] = df[c].astype("category")
    return df


def build_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        categorical_features=[f in CAT_FEATURES for f in FEATURES],
        max_depth=8,
        learning_rate=0.06,
        max_iter=400,
        l2_regularization=0.1,
        random_state=42,
    )


def main() -> None:
    train_test = clean(pd.read_csv("train-test.csv"), fit=True)

    # Time-based validation: the real validation/December sets are future
    # months relative to train-test.csv (Jan-Oct 2025), so a random split
    # would leak future-like rows into training and overstate accuracy.
    # Train on Jan-Aug, validate on Sep-Oct (the two most recent months).
    cutoff = pd.Timestamp("2025-09-01")
    tr = train_test[train_test["date"] < cutoff]
    va = train_test[train_test["date"] >= cutoff]

    model = build_model()
    model.fit(tr[FEATURES], tr[TARGET])

    pred_va = model.predict(va[FEATURES])
    mae = mean_absolute_error(va[TARGET], pred_va)
    mape = mean_absolute_percentage_error(va[TARGET], pred_va)
    print(f"Time-based holdout (Sep-Oct 2025, n={len(va)}): MAE=${mae:.2f}  MAPE={mape:.2%}")

    # Refit on all available labeled data before producing final predictions.
    final_model = build_model()
    final_model.fit(train_test[FEATURES], train_test[TARGET])

    # --- validation.csv -> validation_predictions.csv ---
    validation = clean(pd.read_csv("validation.csv"))
    validation["predicted_rate"] = final_model.predict(validation[FEATURES])
    out = validation[["load_id", "predicted_rate"]]
    out.to_csv("validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv ({len(out)} rows)")

    # --- december-chart-inputs.csv (fixed lane, date-only variation) ---
    # This file has no lat/lon columns, so look up the fixed pickup/delivery
    # cities' coordinates from the labeled data (each city name maps to one
    # fixed lat/lon pair there).
    pickup_coords = train_test.loc[
        train_test["pickup"] == "Lexington", ["pickup_lat", "pickup_lon"]
    ].iloc[0]
    delivery_coords = train_test.loc[
        train_test["delivery"] == "Fort Wayne", ["delivery_lat", "delivery_lon"]
    ].iloc[0]

    # market_index / quote_signal are also absent from this file. They are
    # not static: validation.csv already has real, observed market_index /
    # quote_signal values for every day of December 2025 (hundreds of other
    # loads per day), and they show a clear weekly cycle (lower on Sundays,
    # higher mid-week). Using that actual daily market data -- instead of a
    # single flat full-year median -- is what lets the December chart show
    # real movement instead of an artificially flat line.
    validation["date"] = pd.to_datetime(validation["date"])
    daily_market = (
        validation[validation["date"].dt.month == 12]
        .groupby(validation["date"].dt.date)[["market_index", "quote_signal"]]
        .mean()
    )
    daily_market.index = pd.to_datetime(daily_market.index)

    december = pd.read_csv("december-chart-inputs.csv")
    december_feat = december.assign(
        pickup_lat=pickup_coords["pickup_lat"],
        pickup_lon=pickup_coords["pickup_lon"],
        delivery_lat=delivery_coords["delivery_lat"],
        delivery_lon=delivery_coords["delivery_lon"],
    )
    december_feat["date"] = pd.to_datetime(december_feat["date"])
    december_feat = december_feat.merge(
        daily_market, left_on="date", right_index=True, how="left"
    )
    december_feat = clean(december_feat)
    december["predicted_rate"] = final_model.predict(december_feat[FEATURES])
    december.to_csv("december-chart-inputs.csv", index=False)
    print("Filled predicted_rate in december-chart-inputs.csv")


if __name__ == "__main__":
    main()

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def build_features(
    df: pd.DataFrame,
    cfg: Dict,
) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
    data_cfg = cfg["data"]
    target_col = data_cfg["target_col"]
    group_cols = data_cfg["group_cols"]
    lags = data_cfg.get("lags", [1, 7, 14])
    rolling_windows = data_cfg.get("rolling_windows", [7, 14])

    feat = df.copy()
    feat = feat.sort_values(group_cols + ["date"]).reset_index(drop=True)

    feat["dayofweek"] = feat["date"].dt.dayofweek
    feat["day"] = feat["date"].dt.day
    feat["month"] = feat["date"].dt.month
    feat["weekofyear"] = feat["date"].dt.isocalendar().week.astype(int)
    feat["is_weekend"] = (feat["dayofweek"] >= 5).astype(int)

    for lag in lags:
        feat[f"{target_col}_lag_{lag}"] = feat.groupby(group_cols)[target_col].shift(lag)

    for w in rolling_windows:
        shifted = feat.groupby(group_cols)[target_col].shift(1)
        feat[f"{target_col}_roll_mean_{w}"] = shifted.rolling(w).mean()
        feat[f"{target_col}_roll_std_{w}"] = shifted.rolling(w).std()

    feat["price_lag_1"] = feat.groupby(group_cols)["price"].shift(1)
    feat["price_change_1d"] = (feat["price"] - feat["price_lag_1"]) / (feat["price_lag_1"] + 1e-6)
    feat["promo_x_holiday"] = feat["promo"] * feat["holiday"]

    lag_cols = [f"{target_col}_lag_{lag}" for lag in lags]
    roll_cols = []
    for w in rolling_windows:
        roll_cols.append(f"{target_col}_roll_mean_{w}")
        roll_cols.append(f"{target_col}_roll_std_{w}")
    must_not_na = lag_cols + roll_cols + ["price_lag_1"]
    feat = feat.dropna(subset=must_not_na).copy()

    categorical_cols = ["store_id", "sku_id"]
    numeric_cols = [
        "price",
        "promo",
        "holiday",
        "temperature",
        "dayofweek",
        "day",
        "month",
        "weekofyear",
        "is_weekend",
        "price_change_1d",
        "promo_x_holiday",
        *lag_cols,
        *roll_cols,
    ]
    feature_cols = categorical_cols + numeric_cols

    feat[numeric_cols] = feat[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feat, feature_cols, categorical_cols, numeric_cols

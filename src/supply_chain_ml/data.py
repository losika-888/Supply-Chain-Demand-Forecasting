from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


REQUIRED_COLUMNS = [
    "date",
    "store_id",
    "sku_id",
    "demand",
    "price",
    "promo",
    "holiday",
    "temperature",
]


def load_data(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Input data not found: {path}")
    df = pd.read_csv(path)
    return df


def ensure_output_dirs(paths_cfg: Dict[str, str]) -> Dict[str, Path]:
    out = {}
    for key, value in paths_cfg.items():
        p = Path(value)
        p.mkdir(parents=True, exist_ok=True)
        out[key] = p
    return out


def clean_data(df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data_cfg = cfg["data"]
    group_cols = data_cfg["group_cols"]
    target_col = data_cfg["target_col"]
    min_demand = float(data_cfg.get("min_demand", 0.0))
    q_low, q_high = data_cfg.get("outlier_clip_quantiles", [0.01, 0.99])

    clean = df.copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean = clean.dropna(subset=["date"])

    clean["promo"] = clean["promo"].fillna(0).astype(int).clip(0, 1)
    clean["holiday"] = clean["holiday"].fillna(0).astype(int).clip(0, 1)
    clean["store_id"] = clean["store_id"].astype(str)
    clean["sku_id"] = clean["sku_id"].astype(str)

    numeric_fill_cols = [target_col, "price", "temperature"]
    for col in numeric_fill_cols:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
        group_median = clean.groupby(group_cols)[col].transform("median")
        clean[col] = clean[col].fillna(group_median)
        clean[col] = clean[col].fillna(clean[col].median())

    clean[target_col] = clean[target_col].clip(lower=min_demand)
    low, high = clean[target_col].quantile([q_low, q_high]).tolist()
    clean[target_col] = clean[target_col].clip(lower=low, upper=high)

    clean = clean.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
    return clean


def split_by_time(df: pd.DataFrame, cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_cfg = cfg["data"]
    train_ratio = float(data_cfg["train_ratio"])
    val_ratio = float(data_cfg["val_ratio"])

    unique_dates = sorted(df["date"].unique())
    if len(unique_dates) < 10:
        raise ValueError("Not enough time points. Need at least 10 distinct dates.")

    train_end_idx = int(len(unique_dates) * train_ratio) - 1
    val_end_idx = int(len(unique_dates) * (train_ratio + val_ratio)) - 1
    train_end_idx = max(train_end_idx, 0)
    val_end_idx = max(val_end_idx, train_end_idx + 1)
    val_end_idx = min(val_end_idx, len(unique_dates) - 2)

    train_end = unique_dates[train_end_idx]
    val_end = unique_dates[val_end_idx]

    train = df[df["date"] <= train_end].copy()
    val = df[(df["date"] > train_end) & (df["date"] <= val_end)].copy()
    test = df[df["date"] > val_end].copy()

    if train.empty or val.empty or test.empty:
        raise ValueError("Time split failed. One of train/val/test is empty.")

    return train, val, test


def dump_json(obj: Dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

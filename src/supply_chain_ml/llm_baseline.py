from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .evaluate import regression_metrics


@dataclass
class LLMResult:
    model_name: str
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    note: str
    test_pred: np.ndarray


def _heuristic_predict(row: pd.Series, target_col: str) -> float:
    lag1 = float(row.get(f"{target_col}_lag_1", 0.0))
    lag7 = float(row.get(f"{target_col}_lag_7", lag1))
    lag14 = float(row.get(f"{target_col}_lag_14", lag7))
    promo = float(row.get("promo", 0.0))
    holiday = float(row.get("holiday", 0.0))
    base = 0.6 * lag1 + 0.3 * lag7 + 0.1 * lag14
    uplift = 1.0 + 0.12 * promo + 0.05 * holiday
    return max(base * uplift, 0.0)


def _extract_number(text: str) -> Optional[float]:
    match = re.search(r"[-+]?\d*\.?\d+", text or "")
    if not match:
        return None
    try:
        return float(match.group(0))
    except Exception:
        return None


def _llm_predict_with_openai(prompt: str, model: str) -> Optional[float]:
    try:
        from openai import OpenAI
    except Exception:
        return None

    if not os.getenv("OPENAI_API_KEY"):
        return None

    try:
        client = OpenAI()
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": "You are a demand forecasting assistant. Return only one non-negative number.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        text = getattr(response, "output_text", "")
        value = _extract_number(text)
        if value is None:
            return None
        return max(value, 0.0)
    except Exception:
        return None


def run_llm_baseline(feature_df: pd.DataFrame, cfg: Dict) -> Optional[LLMResult]:
    llm_cfg = cfg["models"]["llm"]
    if not bool(llm_cfg.get("enabled", False)):
        return None

    target_col = cfg["data"]["target_col"]
    train_ratio = float(cfg["data"]["train_ratio"])
    val_ratio = float(cfg["data"]["val_ratio"])
    max_samples = int(llm_cfg.get("max_samples", 100))
    llm_model = str(llm_cfg.get("model", "gpt-4.1-mini"))

    unique_dates = sorted(feature_df["date"].unique())
    train_end = unique_dates[max(int(len(unique_dates) * train_ratio) - 1, 0)]
    val_end = unique_dates[min(max(int(len(unique_dates) * (train_ratio + val_ratio)) - 1, 1), len(unique_dates) - 2)]

    val_df = feature_df[(feature_df["date"] > train_end) & (feature_df["date"] <= val_end)].copy()
    test_df = feature_df[feature_df["date"] > val_end].copy()

    if val_df.empty or test_df.empty:
        return None

    def predict_block(df: pd.DataFrame) -> np.ndarray:
        block = df.head(max_samples).copy()
        preds = []
        llm_available = os.getenv("OPENAI_API_KEY") is not None
        for _, row in block.iterrows():
            prompt = (
                f"Forecast next-day demand for store {row['store_id']}, sku {row['sku_id']}. "
                f"Recent signals: lag1={row.get(f'{target_col}_lag_1', 0)}, "
                f"lag7={row.get(f'{target_col}_lag_7', 0)}, lag14={row.get(f'{target_col}_lag_14', 0)}, "
                f"price={row.get('price', 0)}, promo={row.get('promo', 0)}, holiday={row.get('holiday', 0)}, "
                f"temperature={row.get('temperature', 0)}."
            )
            llm_value = _llm_predict_with_openai(prompt, llm_model) if llm_available else None
            preds.append(_heuristic_predict(row, target_col) if llm_value is None else llm_value)
        return np.array(preds, dtype=float)

    val_true = val_df.head(max_samples)[target_col].values
    test_true = test_df.head(max_samples)[target_col].values
    val_pred = np.clip(predict_block(val_df), 0.0, None)
    test_pred = np.clip(predict_block(test_df), 0.0, None)

    val_metrics = regression_metrics(val_true, val_pred)
    test_metrics = regression_metrics(test_true, test_pred)

    note = "openai_api_or_heuristic_fallback"
    if not os.getenv("OPENAI_API_KEY"):
        note = "heuristic_fallback_no_openai_api_key"

    return LLMResult(
        model_name="llm_baseline",
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        note=note,
        test_pred=test_pred,
    )

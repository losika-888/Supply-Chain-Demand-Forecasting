from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .evaluate import regression_metrics


@dataclass
class ModelRunResult:
    model_name: str
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    model_path: str
    note: str = ""


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _build_preprocessor(categorical_cols: List[str], numeric_cols: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", _make_one_hot_encoder(), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ],
        remainder="drop",
    )


def _build_xgb_or_fallback(params: Dict) -> Tuple[object, str]:
    n_jobs = _normalize_n_jobs(params.get("n_jobs", 1))
    try:
        from xgboost import XGBRegressor

        model = XGBRegressor(
            n_estimators=int(params.get("n_estimators", 500)),
            max_depth=int(params.get("max_depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            subsample=float(params.get("subsample", 0.9)),
            colsample_bytree=float(params.get("colsample_bytree", 0.9)),
            random_state=42,
            objective="reg:squarederror",
            n_jobs=n_jobs,
        )
        return model, "xgboost"
    except Exception:
        model = GradientBoostingRegressor(random_state=42)
        return model, "xgboost_not_installed_fallback_to_gbdt"


def _normalize_n_jobs(value: object) -> int:
    try:
        v = int(value)
    except Exception:
        return 1
    if v <= 0:
        return 1
    return v


def build_model_registry(cfg: Dict) -> Dict[str, Tuple[object, str]]:
    rf_cfg = cfg["models"]["rf"]
    xgb_cfg = cfg["models"]["xgb"]
    rf_n_jobs = _normalize_n_jobs(rf_cfg.get("n_jobs", 1))

    rf = RandomForestRegressor(
        n_estimators=int(rf_cfg.get("n_estimators", 300)),
        max_depth=int(rf_cfg.get("max_depth", 12)),
        min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 2)),
        random_state=42,
        n_jobs=rf_n_jobs,
    )

    xgb_or_fallback, note = _build_xgb_or_fallback(xgb_cfg)

    fusion = StackingRegressor(
        estimators=[
            ("rf", RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=1)),
            ("gbdt", GradientBoostingRegressor(random_state=42)),
        ],
        final_estimator=Ridge(alpha=1.0),
        passthrough=True,
        n_jobs=1,
    )

    return {
        "random_forest": (rf, ""),
        "xgboost": (xgb_or_fallback, note),
        "fusion_stacking": (fusion, ""),
    }


def train_sklearn_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    categorical_cols: List[str],
    numeric_cols: List[str],
    target_col: str,
    model_dir: str | Path,
    cfg: Dict,
) -> Tuple[pd.DataFrame, str, np.ndarray, Dict[str, np.ndarray]]:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = train_df[feature_cols], train_df[target_col].values
    X_val, y_val = val_df[feature_cols], val_df[target_col].values
    X_test, y_test = test_df[feature_cols], test_df[target_col].values

    registry = build_model_registry(cfg)
    results: List[ModelRunResult] = []
    predictions: Dict[str, np.ndarray] = {}

    for model_name, (estimator, note) in registry.items():
        preprocessor = _build_preprocessor(categorical_cols, numeric_cols)
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        pipe.fit(X_train, y_train)
        y_val_pred = np.clip(pipe.predict(X_val), 0.0, None)
        y_test_pred = np.clip(pipe.predict(X_test), 0.0, None)

        val_metrics = regression_metrics(y_val, y_val_pred)
        test_metrics = regression_metrics(y_test, y_test_pred)
        model_path = model_dir / f"{model_name}.joblib"
        joblib.dump(pipe, model_path)

        results.append(
            ModelRunResult(
                model_name=model_name,
                val_metrics=val_metrics,
                test_metrics=test_metrics,
                model_path=str(model_path),
                note=note,
            )
        )
        predictions[model_name] = y_test_pred

    table = []
    for r in results:
        row = {"model": r.model_name, "model_path": r.model_path, "note": r.note}
        row.update({f"val_{k}": v for k, v in r.val_metrics.items()})
        row.update({f"test_{k}": v for k, v in r.test_metrics.items()})
        table.append(row)
    result_df = pd.DataFrame(table).sort_values(["val_mape", "val_rmse"], ascending=[True, True])

    best_model_name = result_df.iloc[0]["model"]
    best_pred = predictions[best_model_name]
    return result_df, best_model_name, best_pred, predictions

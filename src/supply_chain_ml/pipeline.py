from __future__ import annotations

import random
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml

from .data import clean_data, dump_json, ensure_output_dirs, load_data, split_by_time
from .features import build_features
from .inventory import optimize_inventory_plan
from .llm_baseline import run_llm_baseline
from .lstm_model import run_lstm_experiment
from .modeling import train_sklearn_models


def load_config(config_path: str | Path) -> Dict:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def run_pipeline(config_path: str | Path, input_csv: str | Path) -> Dict:
    cfg = load_config(config_path)
    _seed_everything(int(cfg.get("random_seed", 42)))

    out_dirs = ensure_output_dirs(cfg["paths"])
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_data(input_csv)
    clean_df = clean_data(raw_df, cfg)
    feature_df, feature_cols, cat_cols, num_cols = build_features(clean_df, cfg)
    feature_df.to_csv(processed_dir / "feature_data.csv", index=False)

    train_df, val_df, test_df = split_by_time(feature_df, cfg)
    target_col = cfg["data"]["target_col"]

    sklearn_results, best_sklearn_model, best_sklearn_pred, pred_map = train_sklearn_models(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_cols=feature_cols,
        categorical_cols=cat_cols,
        numeric_cols=num_cols,
        target_col=target_col,
        model_dir=out_dirs["model_dir"],
        cfg=cfg,
    )

    all_rows = [sklearn_results]
    prediction_map = dict(pred_map)

    lstm_res = run_lstm_experiment(clean_df, cfg)
    if lstm_res is not None:
        row = {
            "model": lstm_res.model_name,
            "model_path": "",
            "note": lstm_res.note,
            "val_mae": lstm_res.val_metrics["mae"],
            "val_rmse": lstm_res.val_metrics["rmse"],
            "val_mape": lstm_res.val_metrics["mape"],
            "test_mae": lstm_res.test_metrics["mae"],
            "test_rmse": lstm_res.test_metrics["rmse"],
            "test_mape": lstm_res.test_metrics["mape"],
        }
        all_rows.append(pd.DataFrame([row]))
        prediction_map[lstm_res.model_name] = lstm_res.test_pred

    llm_res = run_llm_baseline(feature_df, cfg)
    if llm_res is not None:
        row = {
            "model": llm_res.model_name,
            "model_path": "",
            "note": llm_res.note,
            "val_mae": llm_res.val_metrics["mae"],
            "val_rmse": llm_res.val_metrics["rmse"],
            "val_mape": llm_res.val_metrics["mape"],
            "test_mae": llm_res.test_metrics["mae"],
            "test_rmse": llm_res.test_metrics["rmse"],
            "test_mape": llm_res.test_metrics["mape"],
        }
        all_rows.append(pd.DataFrame([row]))
        prediction_map[llm_res.model_name] = llm_res.test_pred

    comparison_df = pd.concat(all_rows, axis=0, ignore_index=True)
    comparison_df = comparison_df.sort_values(["val_mape", "val_rmse"], ascending=[True, True]).reset_index(drop=True)

    best_model = str(comparison_df.iloc[0]["model"])
    best_forecast = prediction_map.get(best_model, best_sklearn_pred)
    inventory_plan, inventory_summary = optimize_inventory_plan(best_forecast, cfg)

    comparison_path = out_dirs["report_dir"] / "model_comparison.csv"
    inventory_path = out_dirs["report_dir"] / "inventory_plan.csv"
    summary_path = out_dirs["report_dir"] / "best_model_summary.json"

    comparison_df.to_csv(comparison_path, index=False)
    inventory_plan.to_csv(inventory_path, index=False)

    summary = {
        "best_model": best_model,
        "best_model_metrics": comparison_df.iloc[0].to_dict(),
        "inventory_summary": inventory_summary,
        "files": {
            "comparison": str(comparison_path),
            "inventory_plan": str(inventory_path),
            "processed_feature_data": str(processed_dir / "feature_data.csv"),
        },
    }
    dump_json(summary, summary_path)

    return summary

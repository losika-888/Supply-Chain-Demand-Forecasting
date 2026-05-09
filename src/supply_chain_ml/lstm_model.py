from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .evaluate import regression_metrics


@dataclass
class LSTMResult:
    model_name: str
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    note: str
    test_pred: np.ndarray


def run_lstm_experiment(df: pd.DataFrame, cfg: Dict) -> Optional[LSTMResult]:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception:
        return None

    lstm_cfg = cfg["models"]["lstm"]
    if not bool(lstm_cfg.get("enabled", True)):
        return None

    seq_len = int(lstm_cfg.get("seq_len", 14))
    hidden_size = int(lstm_cfg.get("hidden_size", 64))
    num_layers = int(lstm_cfg.get("num_layers", 2))
    dropout = float(lstm_cfg.get("dropout", 0.1))
    epochs = int(lstm_cfg.get("epochs", 30))
    batch_size = int(lstm_cfg.get("batch_size", 64))
    lr = float(lstm_cfg.get("lr", 1e-3))

    target_col = cfg["data"]["target_col"]
    train_ratio = float(cfg["data"]["train_ratio"])
    val_ratio = float(cfg["data"]["val_ratio"])
    group_cols = cfg["data"]["group_cols"]

    feature_cols = [target_col, "price", "promo", "holiday", "temperature"]
    raw = df.sort_values(group_cols + ["date"]).copy()

    unique_dates = sorted(raw["date"].unique())
    if len(unique_dates) < 20:
        return None
    train_end = unique_dates[max(int(len(unique_dates) * train_ratio) - 1, 0)]
    val_end = unique_dates[min(max(int(len(unique_dates) * (train_ratio + val_ratio)) - 1, 1), len(unique_dates) - 2)]

    X_list, y_list, date_list = [], [], []
    for _, g in raw.groupby(group_cols):
        g = g.sort_values("date")
        if len(g) <= seq_len:
            continue
        values = g[feature_cols].values.astype(np.float32)
        targets = g[target_col].values.astype(np.float32)
        dates = g["date"].values
        for i in range(seq_len, len(g)):
            X_list.append(values[i - seq_len : i])
            y_list.append(targets[i])
            date_list.append(dates[i])

    if not X_list:
        return None

    X = np.stack(X_list)
    y = np.array(y_list, dtype=np.float32)
    d = np.array(date_list)

    train_mask = d <= train_end
    val_mask = (d > train_end) & (d <= val_end)
    test_mask = d > val_end

    if train_mask.sum() < batch_size or val_mask.sum() < 10 or test_mask.sum() < 10:
        return None

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0, keepdims=True)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0, keepdims=True) + 1e-6
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class DemandLSTM(nn.Module):
        def __init__(self, input_size: int) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            mid = max(hidden_size // 2, 16)
            self.head = nn.Sequential(nn.Linear(hidden_size, mid), nn.ReLU(), nn.Linear(mid, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    model = DemandLSTM(input_size=X_train.shape[-1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, device=device)
    y_val_t = torch.tensor(y_val, device=device)

    best_val = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = float(loss_fn(val_pred, y_val_t).cpu().item())
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_pred = model(torch.tensor(X_val, device=device)).cpu().numpy()
        test_pred = model(torch.tensor(X_test, device=device)).cpu().numpy()

    val_pred = np.clip(val_pred, 0.0, None)
    test_pred = np.clip(test_pred, 0.0, None)

    val_metrics = regression_metrics(y_val, val_pred)
    test_metrics = regression_metrics(y_test, test_pred)

    return LSTMResult(
        model_name="lstm",
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        note="pytorch_lstm",
        test_pred=test_pred,
    )

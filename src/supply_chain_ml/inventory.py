from __future__ import annotations

from statistics import NormalDist
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def _compute_safety_stock(forecast: np.ndarray, lead_time: int, service_level: float) -> float:
    std = float(np.std(forecast))
    z = NormalDist().inv_cdf(min(max(service_level, 1e-3), 0.999))
    return max(z * std * np.sqrt(max(lead_time, 1)), 0.0)


def _solve_inventory_lp(
    demand: np.ndarray,
    initial_inventory: float,
    lead_time: int,
    holding_cost: float,
    shortage_cost: float,
    order_cost: float,
    max_order: float,
    safety_stock: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, str]:
    t = len(demand)
    n_vars = 3 * t

    def q_idx(i: int) -> int:
        return i

    def inv_idx(i: int) -> int:
        return t + i

    def short_idx(i: int) -> int:
        return 2 * t + i

    c = np.zeros(n_vars, dtype=float)
    for i in range(t):
        c[q_idx(i)] = order_cost
        c[inv_idx(i)] = holding_cost
        c[short_idx(i)] = shortage_cost

    a_eq = np.zeros((t, n_vars), dtype=float)
    b_eq = np.zeros(t, dtype=float)

    for i in range(t):
        a_eq[i, inv_idx(i)] = 1.0
        a_eq[i, short_idx(i)] = -1.0
        arrival_time = i - lead_time
        if arrival_time >= 0:
            a_eq[i, q_idx(arrival_time)] = -1.0

        if i == 0:
            b_eq[i] = initial_inventory - demand[i]
        else:
            a_eq[i, inv_idx(i - 1)] = -1.0
            a_eq[i, short_idx(i - 1)] = 1.0
            b_eq[i] = -demand[i]

    # Inventory floor: inv_t >= safety_stock -> -inv_t <= -safety_stock
    a_ub = np.zeros((t, n_vars), dtype=float)
    b_ub = np.zeros(t, dtype=float)
    for i in range(t):
        a_ub[i, inv_idx(i)] = -1.0
        b_ub[i] = -safety_stock

    bounds = []
    for _ in range(t):
        bounds.append((0.0, max_order))
    for _ in range(t):
        bounds.append((0.0, None))
    for _ in range(t):
        bounds.append((0.0, None))

    res = linprog(
        c=c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not res.success:
        return (
            np.zeros(t),
            np.zeros(t),
            np.zeros(t),
            False,
            str(res.message),
        )

    x = res.x
    q = x[0:t]
    inv = x[t : 2 * t]
    short = x[2 * t : 3 * t]
    return q, inv, short, True, "optimal"


def _heuristic_plan(
    demand: np.ndarray,
    initial_inventory: float,
    max_order: float,
    safety_stock: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = len(demand)
    q = np.zeros(t, dtype=float)
    inv = np.zeros(t, dtype=float)
    short = np.zeros(t, dtype=float)

    stock = float(initial_inventory)
    for i in range(t):
        target = demand[i] + safety_stock
        order = max(target - stock, 0.0)
        order = min(order, max_order)
        q[i] = order

        available = stock + order
        sold = min(available, demand[i])
        short[i] = max(demand[i] - sold, 0.0)
        stock = max(available - demand[i], 0.0)
        inv[i] = stock

    return q, inv, short


def optimize_inventory_plan(forecast: np.ndarray, cfg: Dict) -> Tuple[pd.DataFrame, Dict]:
    inv_cfg = cfg["inventory"]
    horizon = int(inv_cfg.get("horizon_days", len(forecast)))
    demand = np.asarray(forecast, dtype=float)[:horizon]

    initial_inventory = float(inv_cfg.get("initial_inventory", 0.0))
    lead_time = int(inv_cfg.get("lead_time_days", 1))
    holding_cost = float(inv_cfg.get("holding_cost", 1.0))
    shortage_cost = float(inv_cfg.get("shortage_cost", 5.0))
    order_cost = float(inv_cfg.get("order_cost", 1.0))
    max_order = float(inv_cfg.get("max_order", 1e6))
    service_level = float(inv_cfg.get("service_level", 0.95))

    safety_stock = _compute_safety_stock(demand, lead_time=lead_time, service_level=service_level)
    q, inv, short, success, status = _solve_inventory_lp(
        demand=demand,
        initial_inventory=initial_inventory,
        lead_time=lead_time,
        holding_cost=holding_cost,
        shortage_cost=shortage_cost,
        order_cost=order_cost,
        max_order=max_order,
        safety_stock=safety_stock,
    )

    if not success:
        q, inv, short = _heuristic_plan(
            demand=demand,
            initial_inventory=initial_inventory,
            max_order=max_order,
            safety_stock=safety_stock,
        )

    total_holding = float(np.sum(inv) * holding_cost)
    total_shortage = float(np.sum(short) * shortage_cost)
    total_order = float(np.sum(q) * order_cost)
    total_cost = total_holding + total_shortage + total_order

    plan = pd.DataFrame(
        {
            "period": np.arange(1, len(demand) + 1),
            "forecast_demand": demand,
            "order_qty": q,
            "expected_ending_inventory": inv,
            "expected_shortage": short,
        }
    )
    summary = {
        "status": status,
        "used_solver": bool(success),
        "safety_stock": float(safety_stock),
        "total_cost": total_cost,
        "total_holding_cost": total_holding,
        "total_shortage_cost": total_shortage,
        "total_order_cost": total_order,
    }
    return plan, summary

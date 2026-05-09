from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_data(
    output: str,
    n_stores: int = 8,
    n_skus: int = 30,
    days: int = 420,
    start_date: str = "2024-01-01",
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=days, freq="D")

    records = []
    for s in range(1, n_stores + 1):
        for k in range(1, n_skus + 1):
            base = rng.uniform(20, 120)
            trend = rng.uniform(-0.02, 0.03)
            price_base = rng.uniform(8, 40)
            store_factor = rng.uniform(0.85, 1.25)
            sku_factor = rng.uniform(0.7, 1.4)

            for t, d in enumerate(dates):
                dow = d.dayofweek
                week_seasonality = 1.0 + 0.15 * np.sin(2 * np.pi * dow / 7)
                annual_seasonality = 1.0 + 0.08 * np.sin(2 * np.pi * d.dayofyear / 365)

                promo = 1 if rng.random() < 0.16 else 0
                holiday = 1 if dow >= 5 or rng.random() < 0.02 else 0
                temperature = 17 + 11 * np.sin(2 * np.pi * d.dayofyear / 365) + rng.normal(0, 3)

                price = price_base * (1 + 0.02 * np.sin(2 * np.pi * t / 30)) + rng.normal(0, 0.3)
                price = max(price, 1.0)

                promo_uplift = 1.22 if promo == 1 else 1.0
                holiday_uplift = 1.12 if holiday == 1 else 1.0
                temp_effect = 1.0 + 0.004 * (temperature - 17)
                trend_effect = 1.0 + trend * (t / days)
                noise = rng.normal(0, 6)

                demand = (
                    base
                    * store_factor
                    * sku_factor
                    * week_seasonality
                    * annual_seasonality
                    * promo_uplift
                    * holiday_uplift
                    * temp_effect
                    * trend_effect
                    + noise
                )
                demand = max(demand, 0.0)

                # 随机制造少量缺失值，模拟真实脏数据
                if rng.random() < 0.005:
                    demand = np.nan
                if rng.random() < 0.003:
                    temperature = np.nan

                records.append(
                    {
                        "date": d.strftime("%Y-%m-%d"),
                        "store_id": f"S{s:03d}",
                        "sku_id": f"K{k:04d}",
                        "demand": demand,
                        "price": price,
                        "promo": promo,
                        "holiday": holiday,
                        "temperature": temperature,
                    }
                )

    df = pd.DataFrame(records)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved demo data: {out_path}")
    print(f"Rows: {len(df)}, Stores: {n_stores}, SKUs: {n_skus}, Days: {days}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo demand data.")
    parser.add_argument("--output", type=str, default="data/raw/demand_data.csv")
    parser.add_argument("--n-stores", type=int, default=8)
    parser.add_argument("--n-skus", type=int, default=30)
    parser.add_argument("--days", type=int, default=420)
    parser.add_argument("--start-date", type=str, default="2024-01-01")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_data(
        output=args.output,
        n_stores=args.n_stores,
        n_skus=args.n_skus,
        days=args.days,
        start_date=args.start_date,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

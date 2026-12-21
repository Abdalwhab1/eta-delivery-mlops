from pathlib import Path
import numpy as np
import pandas as pd


def generate_orders(n_rows: int = 4000, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-10-01", periods=n_rows, freq="15min")
    hours = timestamps.hour
    is_weekend = (timestamps.dayofweek >= 4).astype(int)
    is_peak = (((hours >= 12) & (hours <= 15)) | ((hours >= 19) & (hours <= 23))).astype(int)

    zones = rng.choice(["Z1", "Z2", "Z3", "Z4", "Z5"], size=n_rows)
    distance_scale = 5.2 if drift else 3.8
    distance_km = np.clip(rng.gamma(shape=2.2, scale=distance_scale / 2.2, size=n_rows), 0.5, 20.0)
    prep_time_min = np.clip(rng.normal(loc=11.0 + 3.5 * is_peak, scale=2.5, size=n_rows), 4.0, 35.0)
    active_couriers = np.clip(rng.poisson(lam=14 - 4 * is_peak, size=n_rows), 2, 35)

    traffic_penalty = 6.5 * is_peak + (4.5 if drift else 0.0)
    noise = rng.normal(0.0, 2.2, size=n_rows)
    eta_minutes = np.clip(
        prep_time_min + 2.9 * distance_km + 1.8 * (distance_km / active_couriers) + traffic_penalty + noise,
        8.0,
        95.0,
    )

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:06d}" for i in range(n_rows)],
            "created_at": timestamps,
            "zone_id": zones,
            "distance_km": np.round(distance_km, 2),
            "prep_time_min": np.round(prep_time_min, 2),
            "active_couriers": active_couriers,
            "is_peak_hour": is_peak,
            "is_weekend": is_weekend,
            "eta_minutes": np.round(eta_minutes, 2),
        }
    ).sort_values("created_at")

    df["demand_supply_ratio"] = df["distance_km"] / df["active_couriers"].clip(lower=1)
    df["zone_rolling_eta"] = (
        df.groupby("zone_id")["eta_minutes"]
        .transform(lambda s: s.shift(1).rolling(20, min_periods=1).mean())
        .fillna(df["eta_minutes"].median())
    )
    return df.reset_index(drop=True)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    generate_orders(n_rows=4000, seed=42, drift=False).to_parquet("data/orders_train.parquet", index=False)
    generate_orders(n_rows=1000, seed=99, drift=True).to_parquet("data/orders_new_drift.parquet", index=False)
    print("Saved data/orders_train.parquet and data/orders_new_drift.parquet")

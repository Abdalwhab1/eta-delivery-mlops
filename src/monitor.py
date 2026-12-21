import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
from src.train import FEATURES, TARGET, train_and_tune


def check_and_retrain(
    train_path: str = "data/orders_train.parquet",
    new_path: str = "data/orders_new_drift.parquet",
    artifacts_dir: str = "artifacts",
) -> dict:
    ref_df = pd.read_parquet(train_path)
    new_df = pd.read_parquet(new_path)
    metrics = json.loads(Path(f"{artifacts_dir}/metrics.json").read_text())
    model = joblib.load(f"{artifacts_dir}/model.joblib")

    live_mae = mean_absolute_error(new_df[TARGET], model.predict(new_df[FEATURES]))
    mae_jump = (live_mae - metrics["cv_mae_min"]) / metrics["cv_mae_min"]
    dist_shift = abs(new_df["distance_km"].mean() - ref_df["distance_km"].mean()) / ref_df["distance_km"].mean()

    should_retrain = mae_jump > 0.15 or dist_shift > 0.20
    if should_retrain:
        combined = pd.concat([ref_df, new_df], ignore_index=True)
        train_and_tune(combined, out_dir=artifacts_dir)

    return {
        "baseline_cv_mae": metrics["cv_mae_min"],
        "live_mae": round(float(live_mae), 3),
        "mae_jump_pct": round(float(mae_jump * 100), 1),
        "distance_shift_pct": round(float(dist_shift * 100), 1),
        "retrained": should_retrain,
    }


if __name__ == "__main__":
    print(check_and_retrain())

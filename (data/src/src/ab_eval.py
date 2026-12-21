import joblib
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from src.train import FEATURES, TARGET


def run_ab_simulation(data_path: str = "data/orders_train.parquet", model_path: str = "artifacts/model.joblib") -> dict:
    df = pd.read_parquet(data_path).tail(800).copy()
    rng = np.random.default_rng(7)
    df["variant"] = rng.choice(["control", "treatment"], size=len(df))

    model = joblib.load(model_path)
    control_df = df[df["variant"] == "control"].copy()
    treatment_df = df[df["variant"] == "treatment"].copy()

    control_df["pred"] = control_df["prep_time_min"] + 3.2 * control_df["distance_km"]
    treatment_df["pred"] = model.predict(treatment_df[FEATURES])

    ctrl_err = np.abs(control_df[TARGET] - control_df["pred"])
    trt_err = np.abs(treatment_df[TARGET] - treatment_df["pred"])

    _, p_value = ttest_ind(trt_err, ctrl_err, equal_var=False)
    return {
        "control_mae_min": round(float(ctrl_err.mean()), 3),
        "treatment_mae_min": round(float(trt_err.mean()), 3),
        "p_value": round(float(p_value), 6),
        "control_late_over_10m_pct": round(float((ctrl_err > 10).mean() * 100), 2),
        "treatment_late_over_10m_pct": round(float((trt_err > 10).mean() * 100), 2),
        "ship_treatment": bool(trt_err.mean() < ctrl_err.mean() and p_value < 0.05),
    }


if __name__ == "__main__":
    print(run_ab_simulation())

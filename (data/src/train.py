import json
from pathlib import Path
import joblib
import lightgbm as lgb
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

FEATURES = [
    "distance_km",
    "prep_time_min",
    "active_couriers",
    "demand_supply_ratio",
    "is_peak_hour",
    "is_weekend",
    "zone_rolling_eta",
]
TARGET = "eta_minutes"

def train_and_tune(df: pd.DataFrame, out_dir: str = "artifacts") -> None:
    df = df.sort_values("created_at").reset_index(drop=True)
    X, y = df[FEATURES], df[TARGET]
    tscv = TimeSeriesSplit(n_splits=4)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "regression_l1",
            "metric": "mae",
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "n_estimators": 300,
            "random_state": 42,
            "verbose": -1,
        }
        scores = []
        for tr_idx, va_idx in tscv.split(X):
            model = lgb.LGBMRegressor(**params)
            model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            preds = model.predict(X.iloc[va_idx])
            scores.append(mean_absolute_error(y.iloc[va_idx], preds))
        return float(sum(scores) / len(scores))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=25)

    best_params = {
        **study.best_params,
        "objective": "regression_l1",
        "n_estimators": 300,
        "random_state": 42,
        "verbose": -1,
    }
    final_model = lgb.LGBMRegressor(**best_params).fit(X, y)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, f"{out_dir}/model.joblib")
    Path(f"{out_dir}/metrics.json").write_text(
        json.dumps({"cv_mae_min": round(study.best_value, 3), "best_params": best_params}, indent=2)
    )

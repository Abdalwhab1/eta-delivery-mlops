# eta-delivery-mlops

End-to-end delivery ETA forecasting and MLOps pipeline built on **synthetic order data** for engineering simulation. It demonstrates SQL rolling window features, time-aware LightGBM tuning with Optuna, Welch t-test A/B evaluation, drift-triggered retraining, FastAPI serving in Docker, and automated CI.

## Architecture

```text
Synthetic Orders (generate_data.py / orders_schema.sql)
        │
        ▼
TimeSeriesSplit + Optuna + LightGBM (train.py, MAE objective)
        │
        ├──▶ A/B Simulation & >10m Guardrail (ab_eval.py)
        ├──▶ Drift Check & Auto-Retrain Gate (monitor.py)
        └──▶ FastAPI /predict + Docker (api.py, Dockerfile)
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.generate_data
python -c "import pandas as pd; from src.train import train_and_tune; train_and_tune(pd.read_parquet('data/orders_train.parquet'))"
python -m src.ab_eval
python -m src.monitor
```

## Serve with Docker

```bash
docker build -t eta-delivery-mlops .
docker run -p 8080:8080 eta-delivery-mlops
```

Example request:

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "distance_km": 4.2,
    "prep_time_min": 12.0,
    "active_couriers": 10,
    "demand_supply_ratio": 0.42,
    "is_peak_hour": 1,
    "is_weekend": 0,
    "zone_rolling_eta": 25.3
  }'
```

## Testing & CI

```bash
pip install pytest httpx
pytest -q
```

GitHub Actions (`.github/workflows/ci.yml`) runs unit tests, trains a smoke model on 400 synthetic rows, and verifies the Docker image build on every push and pull request to `main`.

## Cloud Deployment Mapping

- **AWS:** Store datasets and model artifacts in `S3`, serve the Docker container on `ECS`, and schedule drift checks and retraining with `Step Functions` and `Lambda`.
- **GCP:** Compute rolling features in `BigQuery` and register/serve versioned models on `Vertex AI`.

## Notes

All datasets and evaluation outputs in this repository use synthetic data generated locally for simulation purposes.

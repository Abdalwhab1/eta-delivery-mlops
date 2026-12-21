import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ETA Delivery Service")
model = joblib.load("artifacts/model.joblib")

class OrderRequest(BaseModel):
    distance_km: float
    prep_time_min: float
    active_couriers: int
    demand_supply_ratio: float
    is_peak_hour: int
    is_weekend: int
    zone_rolling_eta: float

@app.post("/predict")
def predict(order: OrderRequest) -> dict:
    row = pd.DataFrame([order.model_dump()])
    eta = float(model.predict(row)[0])
    return {"predicted_eta_min": round(max(eta, 1.0), 2)}

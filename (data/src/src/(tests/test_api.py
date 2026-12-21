from fastapi.testclient import TestClient
import src.api as api_module


class DummyModel:
    def predict(self, df):
        return [24.567]


def test_predict_returns_valid_eta(monkeypatch):
    monkeypatch.setattr(api_module, "model", DummyModel())
    client = TestClient(api_module.app)

    payload = {
        "distance_km": 4.2,
        "prep_time_min": 12.0,
        "active_couriers": 10,
        "demand_supply_ratio": 0.42,
        "is_peak_hour": 1,
        "is_weekend": 0,
        "zone_rolling_eta": 25.3,
    }
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"predicted_eta_min": 24.57}


def test_predict_rejects_missing_field(monkeypatch):
    monkeypatch.setattr(api_module, "model", DummyModel())
    client = TestClient(api_module.app)

    response = client.post("/predict", json={"distance_km": 4.2})
    assert response.status_code == 422

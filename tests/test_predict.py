import io
import json
import math

import pytest
from fastapi.testclient import TestClient

from app.main import app, prediction_logger


@pytest.fixture
def booking():
    return {
        "drivers_nearby": 15,
        "distance_to_driver_km": 15.0,
        "hour": 12,
        "rain_mm": 0.0,
        "surge": 1.2,
        "road_closures": 0,
        "car_type": "mini",
        "zone": "Airport",
    }


def test_predict_accepts_bounds_and_logs_one_json_observation(booking, monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(prediction_logger.handlers[0], "stream", stream)

    with TestClient(app) as client:
        response = client.post("/predict", json=booking)

    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)
    assert math.isfinite(response.json()["prediction"])

    [line] = stream.getvalue().splitlines()
    log = json.loads(line)
    assert set(log) == {"timestamp", "level", "event", "prediction", "latency_ms"}
    assert log["event"] == "prediction"
    assert log["prediction"] == response.json()["prediction"]
    assert log["latency_ms"] >= 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("distance_to_driver_km", 15.01),
        ("rain_mm", -0.01),
        ("record_id", "not-a-prediction-field"),
    ],
)
def test_invalid_requests_never_reach_the_model(booking, field, value, monkeypatch):
    def unexpected_prediction(_):
        pytest.fail("Invalid requests must be rejected before the model runs")

    with TestClient(app) as client:
        monkeypatch.setattr(app.state.model, "predict", unexpected_prediction)
        response = client.post("/predict", json={**booking, field: value})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]

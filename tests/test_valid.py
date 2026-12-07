from fastapi.testclient import TestClient
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import app
client = TestClient(app)

def test_valid_prediction():
    r = client.post("/predict", json={
        "record_id":"VALID_1", "active_chargers":12, "mean_charging_power":65,
        "queued_vehicles":8, "ambient_temperature":34, "transformer_load":72,
        "cooling_efficiency":70, "solar_contribution":25, "peak_tariff_period":1
    })
    assert r.status_code == 200
    assert r.json()["prediction"] in (0,1)
    assert r.json()["status"] in ("Curtailment Required", "Normal Operation")

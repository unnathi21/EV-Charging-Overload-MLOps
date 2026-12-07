from fastapi.testclient import TestClient
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import app
client = TestClient(app)

def test_rejects_chargers_out_of_range():
    payload = {"active_chargers":25, "mean_charging_power":65, "queued_vehicles":8,
      "ambient_temperature":34, "transformer_load":72, "cooling_efficiency":70,
      "solar_contribution":25, "peak_tariff_period":1}
    assert client.post("/predict", json=payload).status_code == 422

def test_rejects_efficiency_out_of_range():
    payload = {"active_chargers":12, "mean_charging_power":65, "queued_vehicles":8,
      "ambient_temperature":34, "transformer_load":72, "cooling_efficiency":101,
      "solar_contribution":25, "peak_tariff_period":1}
    assert client.post("/predict", json=payload).status_code == 422

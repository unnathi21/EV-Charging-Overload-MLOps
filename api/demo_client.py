
import requests

URL = "http://127.0.0.1:8000"

# Test 1: Valid request
valid_1 = {
    "active_chargers": 10,
    "mean_charging_power": 50,
    "queued_vehicles": 5,
    "ambient_temperature": 30,
    "transformer_load": 60,
    "cooling_efficiency": 80,
    "solar_contribution": 40,
    "peak_tariff_period": 1
}

# Test 2: Another valid request
valid_2 = {
    "active_chargers": 15,
    "mean_charging_power": 70,
    "queued_vehicles": 12,
    "ambient_temperature": 40,
    "transformer_load": 85,
    "cooling_efficiency": 60,
    "solar_contribution": 10,
    "peak_tariff_period": 1
}

# Test 3: Invalid request (active_chargers exceeds 24)
invalid = valid_1.copy()
invalid["active_chargers"] = 25

for name, data in [
    ("Valid Request 1", valid_1),
    ("Valid Request 2", valid_2),
    ("Invalid Request", invalid)
]:
    response = requests.post(f"{URL}/predict", json=data)
    print(f"\n{name}")
    print("Status:", response.status_code)
    print("Response:", response.json())

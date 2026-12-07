"""Generate the assignment's reproducible V1 and V2 synthetic datasets."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RANGES = {
    "active_chargers": (2, 24),
    "mean_charging_power": (15, 90),
    "queued_vehicles": (0, 20),
    "ambient_temperature": (20, 46),
    "transformer_load": (20, 90),
    "cooling_efficiency": (45, 100),
    "solar_contribution": (0, 120),
    "peak_tariff_period": (0, 1),
}

def generate(version: str, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = list(RANGES)
    x = rng.uniform(0, 1, size=(n, len(cols)))
    if version == "V2":
        # Changed operating conditions: hotter, busier, and less effective cooling.
        x[:, 0] = rng.uniform(0.25, 1.0, n)  # a
        x[:, 2] = rng.uniform(0.25, 1.0, n)  # c
        x[:, 3] = rng.uniform(0.25, 1.0, n)  # d
        x[:, 5] = rng.uniform(0.0, 0.75, n)  # f
    # Binary input is sampled independently as Bernoulli(0.5).
    x[:, 7] = rng.binomial(1, 0.5, n)
    physical = {}
    normalized = {}
    for j, col in enumerate(cols):
        lo, hi = RANGES[col]
        if col == "peak_tariff_period":
            vals = x[:, j].astype(int)
        else:
            vals = lo + x[:, j] * (hi - lo)
            if col in ("active_chargers", "queued_vehicles"):
                vals = np.rint(vals).astype(int)
        physical[col] = vals
        # Recompute normalized values from the realized physical values,
        # including rounded integer count features.
        normalized[col] = (vals - lo) / (hi - lo)
    a = normalized["active_chargers"]
    b = normalized["mean_charging_power"]
    c = normalized["queued_vehicles"]
    d = normalized["ambient_temperature"]
    e = normalized["transformer_load"]
    f = normalized["cooling_efficiency"]
    g = normalized["solar_contribution"]
    h = normalized["peak_tariff_period"]
    score = (0.18*a + 0.15*b + 0.12*c + 0.09*d + 0.16*e
             + 0.10*(1-f) + 0.08*(1-g) + 0.05*h + 0.16*a*b)
    noise = rng.normal(0, 0.09, n)  # independent record-level noise
    y = ((score + noise) >= 0.53).astype(int)
    df = pd.DataFrame(physical)
    df.insert(0, "record_id", [f"{version}_{i+1:04d}" for i in range(n)])
    df["curtailment_required"] = y
    return df

if __name__ == "__main__":
    out = ROOT / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    generate("V1", 800, 42).to_csv(out / "ev_data_v1.csv", index=False)
    generate("V2", 400, 43).to_csv(out / "ev_data_v2.csv", index=False)
    print("Generated V1 (800) and V2 (400).")

"""Leakage-safe data splitting and preprocessing pipeline."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from feature_engineering import FeatureBuilder

ROOT = Path(__file__).resolve().parents[1]
TARGET = "curtailment_required"
ID = "record_id"
RAW = ["active_chargers", "mean_charging_power", "queued_vehicles",
       "ambient_temperature", "transformer_load", "cooling_efficiency",
       "solar_contribution", "peak_tariff_period"]

def create_splits():
    raw_dir, split_dir = ROOT/"data/raw", ROOT/"data/splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for version in ("v1", "v2"):
        df = pd.read_csv(raw_dir/f"ev_data_{version}.csv")
        train, hold = train_test_split(df, test_size=0.4, random_state=21,
                                       stratify=df[TARGET])
        val, test = train_test_split(hold, test_size=0.5, random_state=21,
                                     stratify=hold[TARGET])
        for name, part in [("train", train), ("validation", val), ("test", test)]:
            part.to_csv(split_dir/f"{version}_{name}.csv", index=False)

def build_pipeline(estimator, use_engineered=True):
    # FeatureBuilder is stateless; StandardScaler learns ONLY from fit() data.
    return Pipeline([("features", FeatureBuilder(include_derived=use_engineered)),
                     ("scaler", StandardScaler()),
                     ("model", estimator)])

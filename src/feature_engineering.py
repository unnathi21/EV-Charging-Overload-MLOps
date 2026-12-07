"""Shared feature transformations for both training and inference."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "active_chargers", "mean_charging_power", "queued_vehicles",
    "ambient_temperature", "transformer_load", "cooling_efficiency",
    "solar_contribution", "peak_tariff_period"
]

class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Create domain features without target, noise, or simulation score."""
    def __init__(self, include_derived=True):
        self.include_derived = include_derived

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=RAW_FEATURES).copy()
        if self.include_derived:
            frame["estimated_charging_demand_kw"] = (
                frame["active_chargers"] * frame["mean_charging_power"]
            )
            frame["queue_per_charger"] = (
                frame["queued_vehicles"] / frame["active_chargers"].clip(lower=1)
            )
            frame["thermal_cooling_stress"] = (
                frame["ambient_temperature"] * (1 - frame["cooling_efficiency"] / 100)
            )
            frame["net_grid_pressure"] = (
                frame["transformer_load"] - frame["solar_contribution"] / 120 * 10
            )
        return frame

def make_feature_frame(df):
    return FeatureBuilder().fit_transform(df[RAW_FEATURES])

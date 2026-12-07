from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from joblib import load
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT/"models/final_pipeline.joblib"
app = FastAPI(title="EV Charging Curtailment Risk API", version="1.0")
model = load(MODEL_PATH) if MODEL_PATH.exists() else None

class ChargingInput(BaseModel):
    record_id: str = "API_RECORD"
    active_chargers: int = Field(ge=2, le=24)
    mean_charging_power: float = Field(ge=15, le=90)
    queued_vehicles: int = Field(ge=0, le=20)
    ambient_temperature: float = Field(ge=20, le=46)
    transformer_load: float = Field(ge=20, le=90)
    cooling_efficiency: float = Field(ge=45, le=100)
    solar_contribution: float = Field(ge=0, le=120)
    peak_tariff_period: int = Field(ge=0, le=1)

@app.get("/health")
def health():
    return {"status": "healthy" if model is not None else "model_not_loaded"}

@app.post("/predict")
def predict(payload: ChargingInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not trained")
    row = pd.DataFrame([payload.model_dump()]).drop(columns=["record_id"])
    pred = int(model.predict(row)[0])
    return {"record_id": payload.record_id, "prediction": pred,
            "status": "Curtailment Required" if pred == 1 else "Normal Operation"}

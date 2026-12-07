# Smart EV Charging Hub – Overload Curtailment MLOps

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the lab in order
```bash
python src/generate_data.py
python src/train.py
pytest -q
```
The training script creates deterministic 60/20/20 splits, compares Logistic Regression,
Random Forest (GridSearchCV) and HistGradientBoosting using validation macro-F1, refits
the selected model on train+validation, evaluates once on locked test data, saves
`models/final_pipeline.joblib`, and attempts MLflow tracking/registration.

## Start the Prefect workflow
```bash
python workflows/prefect_flow.py
```

## Start the API
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Use a REST client or curl (not Swagger UI):
```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"record_id":"DEMO_1","active_chargers":12,"mean_charging_power":65,"queued_vehicles":8,"ambient_temperature":34,"transformer_load":72,"cooling_efficiency":70,"solar_contribution":25,"peak_tariff_period":1}'
```
Try a second valid payload with different values, then an invalid payload using
`active_chargers:25` or `cooling_efficiency:101`; expect HTTP 422.

## Batch prediction
```bash
python src/predict.py --input sample_input.csv --output predictions.csv
```
Input CSV must contain the eight model input columns. `record_id` is optional and
will be generated if absent. Output contains `record_id,prediction`.

## Important experimental notes
- `record_id` is never passed to the estimator.
- Target and latent random noise are never model inputs.
- FeatureBuilder is shared by training and inference and is inside the saved pipeline.
- StandardScaler is fitted by Pipeline.fit on training data only during model selection.
- The locked test split is used only after candidate selection. Final refit uses train+validation.
- Macro F1 is the primary selection metric; precision, recall, accuracy and confusion
  matrices are also recorded.
- This is a synthetic benchmark, not a validated real-world electrical safety controller.
  A real deployment requires sensor validation, engineering limits, fail-safe controls
  and monitoring by qualified power-system personnel.

"""Batch inference: python src/predict.py --input input.csv --output predictions.csv"""
import argparse
from pathlib import Path
import pandas as pd
from joblib import load
from preprocessing import ROOT, RAW

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    missing = [c for c in RAW if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    if "record_id" not in df:
        df.insert(0, "record_id", [f"INFER_{i+1:04d}" for i in range(len(df))])
    model = load(ROOT/"models/final_pipeline.joblib")
    pred = model.predict(df[RAW]).astype(int)
    pd.DataFrame({"record_id": df.record_id, "prediction": pred}).to_csv(args.output, index=False)

if __name__ == "__main__":
    main()

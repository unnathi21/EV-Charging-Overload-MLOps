"""Train, tune on validation data, log MLflow runs, and evaluate locked tests."""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             accuracy_score, confusion_matrix, classification_report)
from joblib import dump
from preprocessing import ROOT, RAW, TARGET, create_splits, build_pipeline

def load_parts(part):
    frames = []
    for version in ("v1", "v2"):
        p = ROOT/"data/splits"/f"{version}_{part}.csv"
        frames.append(pd.read_csv(p).assign(data_version=version.upper()))
    return pd.concat(frames, ignore_index=True)

def metrics(y, pred):
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0,1]).tolist()
    }

def main():
    create_splits()
    tr, va, te = load_parts("train"), load_parts("validation"), load_parts("test")
    Xtr, ytr = tr[RAW], tr[TARGET]
    Xva, yva = va[RAW], va[TARGET]
    Xte, yte = te[RAW], te[TARGET]

    candidates = {
        # Explicit raw-vs-engineered comparison for the Logistic Regression baseline.
        "logistic_regression_raw": build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced"), use_engineered=False),
        "logistic_regression_engineered": build_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced"), use_engineered=True),
        "random_forest": build_pipeline(
            RandomForestClassifier(random_state=21, class_weight="balanced"), use_engineered=True),
        "hist_gradient_boosting": build_pipeline(
            HistGradientBoostingClassifier(random_state=21), use_engineered=True)
    }
    results, fitted = {}, {}
    # Candidate comparisons are performed on validation only.
    for name, pipe in candidates.items():
        if name == "random_forest":
            search = GridSearchCV(pipe, {
                "features__include_derived": [True, False],
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 8],
                "model__min_samples_leaf": [1, 3]
            }, scoring="f1_macro", cv=3, n_jobs=-1)
            search.fit(Xtr, ytr)
            best = search.best_estimator_
            params = search.best_params_
        else:
            best = pipe.fit(Xtr, ytr)
            params = best.get_params()
        pred = best.predict(Xva)
        results[name] = {"validation": metrics(yva, pred),
                         "parameters": {k: str(v) for k,v in params.items()
                                        if k.startswith("model__") or k == "model"}}
        fitted[name] = best

    # Choose highest validation macro-F1; test data is not involved in selection.
    selected_name = max(results, key=lambda k: results[k]["validation"]["macro_f1"])
    baseline_name = "logistic_regression_engineered"
    # Freeze selection, then refit selected and baseline on train+validation.
    Xfit = pd.concat([Xtr, Xva], ignore_index=True)
    yfit = pd.concat([ytr, yva], ignore_index=True)
    final_model = fitted[selected_name]
    final_model.fit(Xfit, yfit)
    baseline = candidates[baseline_name].fit(Xfit, yfit)

    reports = {"selected_model": selected_name, "validation_results": results,
               "locked_test": {}}
    for label, mask in {
        "V1": te.data_version.eq("V1"),
        "V2": te.data_version.eq("V2"),
        "POOLED": pd.Series(True, index=te.index)
    }.items():
        reports["locked_test"][label] = {
            "selected": metrics(yte[mask], final_model.predict(Xte[mask])),
            "logistic_regression_baseline": metrics(yte[mask], baseline.predict(Xte[mask]))
        }
    (ROOT/"reports").mkdir(exist_ok=True)
    (ROOT/"reports/metrics.json").write_text(json.dumps(reports, indent=2))
    dump(final_model, ROOT/"models/final_pipeline.joblib")
    dump(baseline, ROOT/"models/baseline_pipeline.joblib")

    # Optional MLflow tracking. Training remains usable if MLflow is not installed.
    try:
        import mlflow
        import mlflow.sklearn
        mlflow.set_experiment("EV-Charging-Overload-Risk")
        for name, result in results.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_param("data_versions", "V1+V2")
                mlflow.log_param("split_seed", 21)
                mlflow.log_param("selected_candidate", name == selected_name)
                mlflow.log_metric("validation_macro_f1", result["validation"]["macro_f1"])
                mlflow.log_metric("validation_accuracy", result["validation"]["accuracy"])
                mlflow.log_dict(result, "validation_metrics.json")
                if name == selected_name:
                    mlflow.sklearn.log_model(final_model, "model",
                        registered_model_name="EVChargingCurtailmentModel")
        print("MLflow runs logged; selected model registered when registry is available.")
    except Exception as exc:
        print(f"MLflow logging skipped/unavailable: {exc}")
    print(json.dumps(reports, indent=2))

if __name__ == "__main__":
    main()

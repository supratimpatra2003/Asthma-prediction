#!/usr/bin/env python3
import argparse, json, joblib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "asthma_dataset.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True, parents=True)

def train():
    df = pd.read_csv(DATA)
    X = df.drop(columns=["Has_Asthma","Patient_ID","Asthma_Control_Level"])
    y = df["Has_Asthma"].astype(int)

    num_cols = X.select_dtypes(include=["int64","float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object","bool","category"]).columns.tolist()

    preprocess = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    model = LogisticRegression(max_iter=200, class_weight="balanced")
    pipe = Pipeline([("preprocess", preprocess), ("clf", model)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe.fit(X_train, y_train)

    y_proba = pipe.predict_proba(X_test)[:,1]
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = {
        "test_accuracy": float(accuracy_score(y_test, y_pred) * 100.0),
        "test_auc": float(roc_auc_score(y_test, y_proba) * 100.0),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    joblib.dump({"pipeline": pipe, "feature_order": X.columns.tolist(), "metrics": metrics}, MODELS / "model_pipeline.pkl")
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved:", MODELS / "model_pipeline.pkl")
    print("Metrics:", metrics)

def evaluate():
    blob = joblib.load(MODELS / "model_pipeline.pkl")
    metrics = blob.get("metrics", {})
    print(json.dumps(metrics, indent=2))

def main():
    parser = argparse.ArgumentParser(description="Manage the Asthma Prediction project.")
    parser.add_argument("command", choices=["train","evaluate"], help="train or evaluate the model")
    args = parser.parse_args()
    if args.command == "train":
        train()
    elif args.command == "evaluate":
        evaluate()

if __name__ == "__main__":
    main()

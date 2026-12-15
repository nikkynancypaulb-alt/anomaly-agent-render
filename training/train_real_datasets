"""
Offline Training Script for Real Dataset CSVs:
1. Edge-IIoTset
2. CIC-IoT2023
3. ToN-IoT
4. BoT-IoT
5. MQTT-IoT-IDS2020

Run locally or in Google Colab to replace the auto-bootstrapped artifacts
in artifacts/<dataset_id>/bundle.joblib and artifacts/<dataset_id>/samples.json
with models trained on your full local CSV files before pushing to GitHub/Render.
"""
import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from app.inference import DATASET_CONFIGS, ARTIFACTS_DIR


def train_from_csv(dataset_id: str, csv_path: str, label_col: str = "Attack_type"):
    cfg = DATASET_CONFIGS[dataset_id]
    features = cfg["features"]

    df = pd.read_csv(csv_path, low_memory=False)
    df = df.dropna(subset=features + [label_col]).sample(n=min(len(df), 50000), random_state=42)

    X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    rf = RandomForestClassifier(n_estimators=150, max_depth=15, class_weight="balanced", random_state=42)
    svm = SVC(kernel="rbf", C=10.0, gamma=0.01, probability=True, class_weight="balanced", random_state=42)
    nb = GaussianNB()

    rf.fit(X_train_s, y_train)
    svm.fit(X_train_s, y_train)
    nb.fit(X_train_s, y_train)

    ds_dir = os.path.join(ARTIFACTS_DIR, dataset_id)
    os.makedirs(ds_dir, exist_ok=True)
    joblib.dump({"scaler": scaler, "rf": rf, "svm": svm, "nb": nb, "classes": list(le.classes_)}, os.path.join(ds_dir, "bundle.joblib"))
    print(f"Saved trained bundle for {dataset_id} -> {ds_dir}/bundle.joblib")


if __name__ == "__main__":
    print("Update CSV paths below and run: python -m training.train_real_datasets")
    # Example:
    # train_from_csv("edge_iiotset", "raw_data/Edge-IIoTset.csv", label_col="Attack_type")

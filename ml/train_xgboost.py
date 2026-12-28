"""Train the binary (Benign=0 / DDoS=1) XGBoost model on CICIDS2017 + optional local data.

Usage:
    python ml/train_xgboost.py                  # reads CSVs from ./data
    python ml/train_xgboost.py --data-dir data

Outputs (ml/artifacts/): xgboost_model.pkl, features.json (if absent)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.train import ARTIFACTS, FEATURES, load_cicids, load_local  # noqa: E402


def train_xgboost_model(
    X_train: pd.DataFrame, y_train: pd.Series
) -> XGBClassifier:
    """Fit an XGBClassifier with balanced positive class weighting."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    print("Loading data...")
    data = load_cicids(args.data_dir)
    local = load_local(args.data_dir)
    if local is not None:
        data = pd.concat([data, local], ignore_index=True)

    counts = data["label"].value_counts().to_dict()
    print(f"Total rows: {len(data):,} (Benign={counts.get(0, 0):,}, DDoS={counts.get(1, 0):,})")
    if len(counts) < 2:
        sys.exit("Need both Benign and DDoS rows to train.")

    X, y = data[FEATURES], data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = train_xgboost_model(X_train, y_train)

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, pred)
    print("\n--- XGBoost held-out test metrics ---")
    print(f"Accuracy : {accuracy_score(y_test, pred):.4f}")
    print(f"Precision: {precision_score(y_test, pred):.4f}")
    print(f"Recall   : {recall_score(y_test, pred):.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, prob):.4f}")
    if f1 <= 0.95:
        print("WARNING: F1 <= 0.95 (target not met).")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS / "xgboost_model.pkl")
    features_path = ARTIFACTS / "features.json"
    if not features_path.exists():
        features_path.write_text(json.dumps(FEATURES, indent=2))
    print(f"\nSaved xgboost_model.pkl to {ARTIFACTS}")


if __name__ == "__main__":
    main()

"""Compare Random Forest (ml/train.py) and XGBoost (ml/train_xgboost.py) on the same test split.

Usage:
    python ml/compare_models.py
    python ml/compare_models.py --data-dir data --output ml/artifacts/comparison_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.train import ARTIFACTS, FEATURES, load_cicids, load_local  # noqa: E402
from ml.train_xgboost import train_xgboost_model  # noqa: E402


def load_or_train_models(
    X_train: pd.DataFrame, y_train: pd.Series, retrain: bool = False
) -> dict[str, object]:
    """Load saved Random Forest and XGBoost models, or train them if missing."""
    rf_path = ARTIFACTS / "model.pkl"
    xgb_path = ARTIFACTS / "xgboost_model.pkl"

    if not retrain and rf_path.exists():
        rf_model = joblib.load(rf_path)
    else:
        print("Training Random Forest model...")
        rf_model = RandomForestClassifier(
            n_estimators=100, max_depth=15, class_weight="balanced", random_state=42, n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf_model, rf_path)

    if not retrain and xgb_path.exists():
        xgb_model = joblib.load(xgb_path)
    else:
        print("Training XGBoost model...")
        xgb_model = train_xgboost_model(X_train, y_train)
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        joblib.dump(xgb_model, xgb_path)

    return {"Random Forest": rf_model, "XGBoost": xgb_model}


def evaluate_model(name: str, model: object, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute classification metrics, confusion matrix, inference speed, and top features."""
    start = time.perf_counter()
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    importances = sorted(
        zip(FEATURES, model.feature_importances_), key=lambda item: item[1], reverse=True
    )

    return {
        "name": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "inference_ms": elapsed_ms,
        "top_features": importances[:5],
    }


def format_markdown(results: list[dict], total_rows: int, test_rows: int) -> str:
    """Render a Markdown comparison report for the evaluated models."""
    rf, xgb = results[0], results[1]
    winner = max(results, key=lambda r: (r["f1"], r["roc_auc"], -r["inference_ms"]))

    lines = [
        "# Model Comparison: Random Forest vs XGBoost",
        "",
        f"- **Dataset rows**: {total_rows:,} (held-out test set: {test_rows:,} rows, 20% stratified split)",
        f"- **Features ({len(FEATURES)})**: {', '.join(f'`{f}`' for f in FEATURES)}",
        "",
        "## Metrics Summary",
        "",
        "| Metric | Random Forest | XGBoost | Winner |",
        "| --- | ---: | ---: | --- |",
    ]

    metric_rows = [
        ("Accuracy", "accuracy", True),
        ("Precision", "precision", True),
        ("Recall", "recall", True),
        ("F1-Score", "f1", True),
        ("ROC-AUC", "roc_auc", True),
        ("Inference Time (ms)", "inference_ms", False),
    ]
    for label, key, higher_is_better in metric_rows:
        rf_val, xgb_val = rf[key], xgb[key]
        if abs(rf_val - xgb_val) < 1e-6:
            row_winner = "Tie"
        elif higher_is_better:
            row_winner = "Random Forest" if rf_val > xgb_val else "XGBoost"
        else:
            row_winner = "Random Forest" if rf_val < xgb_val else "XGBoost"
        fmt = ".2f" if key == "inference_ms" else ".4f"
        lines.append(f"| {label} | {rf_val:{fmt}} | {xgb_val:{fmt}} | {row_winner} |")

    lines.extend([
        "",
        "## Confusion Matrix (Test Set)",
        "",
        "| Model | True Benign (TN) | False Alarm (FP) | Missed DDoS (FN) | True DDoS (TP) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for r in results:
        lines.append(f"| {r['name']} | {r['tn']:,} | {r['fp']:,} | {r['fn']:,} | {r['tp']:,} |")

    lines.extend(["", "## Top 5 Feature Importances", ""])
    for r in results:
        top_str = ", ".join(f"`{feat}` ({imp:.4f})" for feat, imp in r["top_features"])
        lines.append(f"- **{r['name']}**: {top_str}")

    lines.extend([
        "",
        f"## Overall Recommendation",
        "",
        f"**{winner['name']}** leads on held-out F1-Score ({winner['f1']:.4f}) and ROC-AUC ({winner['roc_auc']:.4f}).",
        "",
    ])
    return "\n".join(lines)


def build_json_payload(results: list[dict], total_rows: int, test_rows: int) -> dict:
    """Build a JSON-serializable summary of model evaluation metrics."""
    rf, xgb = results[0], results[1]
    higher_acc_model = max(results, key=lambda r: r["accuracy"])["name"]
    acc_diff = abs(rf["accuracy"] - xgb["accuracy"])

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_rows": total_rows,
        "test_rows": test_rows,
        "features": FEATURES,
        "higher_accuracy_model": higher_acc_model,
        "accuracy_difference": acc_diff,
        "models": [
            {
                "name": r["name"],
                "accuracy": r["accuracy"],
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1"],
                "roc_auc": r["roc_auc"],
                "inference_ms": round(r["inference_ms"], 2),
                "confusion_matrix": {
                    "tn": r["tn"],
                    "fp": r["fp"],
                    "fn": r["fn"],
                    "tp": r["tp"],
                },
                "top_features": [
                    {"feature": feat, "importance": float(imp)}
                    for feat, imp in r["top_features"]
                ],
            }
            for r in results
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACTS / "comparison_report.md",
        help="Path to write the Markdown comparison report",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=ARTIFACTS / "comparison.json",
        help="Path to write the JSON comparison summary",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain both models instead of loading existing artifacts",
    )
    args = parser.parse_args()

    print("Loading data...")
    data = load_cicids(args.data_dir)
    local = load_local(args.data_dir)
    if local is not None:
        data = pd.concat([data, local], ignore_index=True)

    counts = data["label"].value_counts().to_dict()
    if len(counts) < 2:
        sys.exit("Need both Benign and DDoS rows to compare models.")

    X, y = data[FEATURES], data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = load_or_train_models(X_train, y_train, retrain=args.retrain)
    results = [evaluate_model(name, model, X_test, y_test) for name, model in models.items()]

    report = format_markdown(results, total_rows=len(data), test_rows=len(X_test))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")

    payload = build_json_payload(results, total_rows=len(data), test_rows=len(X_test))
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + report)
    print(f"Saved comparison report to {args.output}")
    print(f"Saved comparison JSON to {args.json_output}")


if __name__ == "__main__":
    main()

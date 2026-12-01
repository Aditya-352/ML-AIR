"""
Model Evaluation and Diagnostic Reporting Engine.

Generates:
1. Detailed Classification Reports (Accuracy, Precision, Recall, F1 per class).
2. Confusion Matrices for all 3 algorithms.
3. Feature Importance Analysis from Random Forest.
4. Cross-algorithm performance comparison plots.
"""

from pathlib import Path
import sys
import json
from typing import Dict, Any
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from utils.helpers import extract_features_from_dataset
from visualization.charts import (
    plot_confusion_matrix,
    plot_feature_importances,
    plot_model_comparison
)


def evaluate_all_models() -> Dict[str, Any]:
    print("=" * 65)
    print("EVALUATING TRAINED MODELS ON UNSEEN TEST DATASET")
    print("=" * 65)

    # 1. Load test features
    X_test_df, y_test, test_paths = extract_features_from_dataset(split="test")
    scaler = joblib.load(config.MODEL_FILENAMES["scaler"])
    X_test_scaled = scaler.transform(X_test_df)

    # 2. Load models
    models = {
        "random_forest": joblib.load(config.MODEL_FILENAMES["random_forest"]),
        "svm": joblib.load(config.MODEL_FILENAMES["svm"]),
        "logistic_regression": joblib.load(config.MODEL_FILENAMES["logistic_regression"])
    }

    # Load training metrics for comparison
    metrics_path = config.MODELS_DIR / "training_metrics.json"
    with open(metrics_path, "r") as f:
        training_summary = json.load(f)

    evaluation_reports = {}

    for name, model in models.items():
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(
            y_test,
            y_pred,
            target_names=[config.HAZE_CLASS_LABELS[i] for i in range(5)],
            output_dict=True
        )

        evaluation_reports[name] = {
            "accuracy": round(float(acc), 4),
            "confusion_matrix": cm.tolist(),
            "report": report
        }

        print(f"\n--- {name.upper()} CLASSIFICATION REPORT ---")
        print(f"Test Accuracy: {acc * 100:.2f}%\n")
        print(classification_report(
            y_test,
            y_pred,
            target_names=[config.HAZE_CLASS_LABELS[i] for i in range(5)]
        ))

        # Save confusion matrix plot
        cm_path = config.VISUALIZATION_DIR / f"confusion_matrix_{name}.png"
        plot_confusion_matrix(
            cm,
            class_names=[config.HAZE_CLASS_LABELS[i] for i in range(5)],
            title=f"Confusion Matrix: {name.replace('_', ' ').title()}",
            save_path=cm_path
        )
        print(f"[+] Saved confusion matrix to: {cm_path.name}")

    # Plot Random Forest Feature Importances
    rf_model = models["random_forest"]
    importances = rf_model.feature_importances_
    feat_imp_path = config.VISUALIZATION_DIR / "feature_importances.png"
    plot_feature_importances(
        feature_names=config.FEATURE_NAMES if hasattr(config, 'FEATURE_NAMES') else X_test_df.columns.tolist(),
        importances=importances,
        save_path=feat_imp_path
    )
    print(f"[+] Saved feature importances plot to: {feat_imp_path.name}")

    # Plot Comparative Benchmark
    comp_path = config.VISUALIZATION_DIR / "model_comparison.png"
    plot_model_comparison(training_summary["results"], save_path=comp_path)
    print(f"[+] Saved benchmark comparison plot to: {comp_path.name}")

    # Save detailed evaluation JSON
    eval_json_path = config.MODELS_DIR / "detailed_evaluation.json"
    with open(eval_json_path, "w") as f:
        json.dump(evaluation_reports, f, indent=4)

    print("=" * 65)
    print("ALL EVALUATION REPORTS & VISUALIZATIONS GENERATED SUCCESSFULLY")
    print("=" * 65)

    return evaluation_reports


if __name__ == "__main__":
    evaluate_all_models()

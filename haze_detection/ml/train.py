"""
Machine Learning Training Engine for Atmospheric Haze Detection (v2.0).

Algorithms Implemented:
1. Random Forest Classifier
2. Support Vector Machine (RBF Kernel)
3. Multinomial Logistic Regression

Features:
- Region-aware and percentile-based atmospheric feature representations.
- Stratified 5-Fold Cross Validation.
- Scaler fitting strictly on training set (Zero Data Leakage).
- Physical Haze Index Weight Calibration via Constrained Optimization.
- Joblib Serialization of Models, Scaler, and Metrics.
"""

import sys
from pathlib import Path
import json
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from utils.helpers import extract_features_from_dataset


def calibrate_haze_index_weights(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray
) -> Dict[str, float]:
    """
    Calibrates weights (W1, W2, W3, W4) for the physical Haze Index formula:
        HI = 100 * [ W1 * D_eff + W2 * Veil_ratio + W3 * C_deficit_bg + W4 * S_deficit ]

    Ground-truth target mapping:
    - 0 (Clear):        Target HI = 15
    - 1 (Low Haze):     Target HI = 35
    - 2 (Moderate Haze):Target HI = 55
    - 3 (High Haze):    Target HI = 75
    - 4 (Severe Haze):  Target HI = 95
    """
    target_map = {0: 15.0, 1: 35.0, 2: 55.0, 3: 75.0, 4: 95.0}
    y_targets = np.array([target_map[c] for c in y_train], dtype=np.float32) / 100.0

    # Extract the 4 normalized components
    d_eff = np.maximum(X_train_df["dark_channel_bg"].to_numpy(), X_train_df["dark_channel_p85"].to_numpy())
    veil = np.clip(X_train_df["haze_veil_ratio"].to_numpy(), 0.0, 1.0)
    c_def = np.clip(X_train_df["contrast_deficit_bg"].to_numpy(), 0.0, 1.0)
    s_def = np.clip(X_train_df["saturation_deficit"].to_numpy(), 0.0, 1.0)

    # Design matrix for linear calibration
    A = np.column_stack([d_eff, veil, c_def, s_def])

    # Fit non-negative ridge regression
    reg = Ridge(alpha=0.5, positive=True, fit_intercept=False)
    reg.fit(A, y_targets)

    raw_weights = np.maximum(reg.coef_, 0.10)
    normalized_weights = raw_weights / np.sum(raw_weights)

    calibrated = {
        "W1_effective_dark_channel": round(float(normalized_weights[0]), 3),
        "W2_haze_veil_ratio": round(float(normalized_weights[1]), 3),
        "W3_background_contrast_deficit": round(float(normalized_weights[2]), 3),
        "W4_saturation_deficit": round(float(normalized_weights[3]), 3)
    }

    print(f"[+] Calibrated Physical Haze Index Weights: {calibrated}")
    return calibrated


def train_and_evaluate_models() -> Dict[str, Any]:
    """
    Executes full training pipeline across all three ML models.
    """
    print("=" * 65)
    print("ATMOSPHERIC HAZE DETECTION: MACHINE LEARNING TRAINING (v2.0)")
    print("=" * 65)

    # Force recompute to incorporate the new region-aware features
    X_train_df, y_train, _ = extract_features_from_dataset(split="train", force_recompute=True)
    X_test_df, y_test, _ = extract_features_from_dataset(split="test", force_recompute=True)

    # 2. Calibrate Haze Index Weights
    calibrated_weights = calibrate_haze_index_weights(X_train_df, y_train)
    with open(config.MODEL_FILENAMES["calibrated_weights"], "w") as f:
        json.dump(calibrated_weights, f, indent=4)

    # 3. Fit Scaler strictly on X_train (Zero Data Leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_test_scaled = scaler.transform(X_test_df)
    joblib.dump(scaler, config.MODEL_FILENAMES["scaler"])
    print(f"[+] Scaler fitted and serialized to: {config.MODEL_FILENAMES['scaler'].name}")

    # 4. Initialize ML Models
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_split=2,
            class_weight="balanced",
            random_state=config.RANDOM_STATE
        ),
        "svm": SVC(
            kernel="rbf",
            C=15.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=config.RANDOM_STATE
        ),
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=config.RANDOM_STATE
        )
    }

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    model_results = {}
    best_model_name = None
    best_val_f1 = -1.0

    print("\n" + "-" * 65)
    print("5-FOLD STRATIFIED CROSS VALIDATION & TEST SET EVALUATION")
    print("-" * 65)

    for name, model in models.items():
        # Stratified Cross Validation on Training Set
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")
        mean_cv_acc = float(np.mean(cv_scores))
        std_cv_acc = float(np.std(cv_scores))

        # Train on full training split
        model.fit(X_train_scaled, y_train)

        # Evaluate on completely unseen test partition
        y_pred = model.predict(X_test_scaled)
        test_acc = float(accuracy_score(y_test, y_pred))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted", zero_division=0
        )

        # Save trained model to disk
        joblib.dump(model, config.MODEL_FILENAMES[name])

        model_results[name] = {
            "cv_accuracy_mean": round(mean_cv_acc, 4),
            "cv_accuracy_std": round(std_cv_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "test_precision": round(float(precision), 4),
            "test_recall": round(float(recall), 4),
            "test_f1": round(float(f1), 4)
        }

        print(f"[{name.upper()}]")
        print(f"  * 5-Fold CV Accuracy:  {mean_cv_acc * 100:.2f}% (+/- {std_cv_acc * 100:.2f}%)")
        print(f"  * Test Accuracy:       {test_acc * 100:.2f}%")
        print(f"  * Test Weighted F1:    {f1 * 100:.2f}%")

        if f1 > best_val_f1:
            best_val_f1 = f1
            best_model_name = name

    print("-" * 65)
    print(f"[+] BEST PERFORMING MODEL: {best_model_name.upper()} (Test F1: {best_val_f1 * 100:.2f}%)")
    print("=" * 65)

    # Save summary metrics
    metrics_path = config.MODELS_DIR / "training_metrics.json"
    summary = {
        "best_model": best_model_name,
        "results": model_results,
        "calibrated_weights": calibrated_weights
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=4)

    return summary


if __name__ == "__main__":
    train_and_evaluate_models()

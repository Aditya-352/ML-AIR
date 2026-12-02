"""
End-to-End Prediction and Physical Explanation Engine for Atmospheric Haze Detection.

Pipeline Flow:
Input image -> Preprocessing -> Formula calculations -> Feature extraction ->
Feature normalization -> ML prediction -> Haze classification -> Diagnostic Explanation.
"""

from pathlib import Path
import sys
import json
from typing import Union, Dict, Any, Optional, Sequence
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from preprocessing.image_preprocessing import preprocess_image
from features.feature_extraction import extract_all_features, FEATURE_NAMES


# Piecewise-linear optical severity -> India NAQI (0-500) calibration knots (Option A)
_SEVERITY_KNOTS = np.array([0.00, 0.12, 0.35, 0.58, 0.80, 1.00], dtype=np.float64)
_INDIA_AQI_KNOTS = np.array([15.0, 38.0, 95.0, 170.0, 275.0, 435.0], dtype=np.float64)


def get_india_aqi_category(aqi_score: float) -> Dict[str, Any]:
    """Returns the matching India CPCB NAQI category metadata for a score in [0, 500]."""
    clamped = int(np.clip(round(aqi_score), 0, 500))
    for cat in config.INDIA_AQI_CATEGORIES:
        if cat["min"] <= clamped <= cat["max"]:
            return cat
    return config.INDIA_AQI_CATEGORIES[-1]


def estimate_indian_aqi_range(
    haze_index: float,
    probabilities: Sequence[float],
    confidence: float
) -> Dict[str, Any]:
    """
    Estimates an India NAQI (0-500) score range from the physical Haze Index
    and classifier posterior probabilities using piecewise calibration.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    prob_sum = float(np.sum(probs))
    if prob_sum > 0.0:
        probs = probs / prob_sum
    else:
        probs = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Expected tier normalized to [0, 1] across the 5 haze classes (0..4)
    tier_indices = np.arange(len(probs), dtype=np.float64)
    max_tier = max(1.0, float(len(probs) - 1))
    prob_severity = float(np.dot(tier_indices, probs)) / max_tier

    hi_norm = float(np.clip(haze_index / 100.0, 0.0, 1.0))
    severity = float(np.clip(0.65 * prob_severity + 0.35 * hi_norm, 0.0, 1.0))

    aqi_midpoint = int(np.clip(round(float(np.interp(severity, _SEVERITY_KNOTS, _INDIA_AQI_KNOTS))), 0, 500))

    # Range half-width scales with AQI magnitude and classifier uncertainty
    clamped_conf = float(np.clip(confidence, 0.0, 1.0))
    half_width = int(round(18.0 + 0.04 * aqi_midpoint + 30.0 * (1.0 - clamped_conf)))

    aqi_low = max(0, aqi_midpoint - half_width)
    aqi_high = min(500, aqi_midpoint + half_width)

    mid_cat = get_india_aqi_category(aqi_midpoint)
    low_cat = get_india_aqi_category(aqi_low)
    high_cat = get_india_aqi_category(aqi_high)

    if low_cat["label"] == high_cat["label"]:
        range_category = low_cat["label"]
    else:
        range_category = f"{low_cat['label']} - {high_cat['label']}"

    return {
        "aqi_low": aqi_low,
        "aqi_high": aqi_high,
        "aqi_midpoint": aqi_midpoint,
        "aqi_range_str": f"{aqi_low} - {aqi_high}",
        "aqi_category": mid_cat["label"],
        "aqi_range_category": range_category,
        "aqi_color": mid_cat["color"],
        "aqi_health_impact": mid_cat["health_impact"]
    }


class HazePredictor:
    """Singleton predictor that caches model weights, scaler, and calibrated parameters."""

    def __init__(self, model_name: str = "random_forest"):
        self.model_name = model_name
        self.scaler = None
        self.model = None
        self.calibrated_weights = None
        self._load_artifacts()

    def _load_artifacts(self):
        # 1. Load scaler
        scaler_path = config.MODEL_FILENAMES["scaler"]
        if not scaler_path.exists():
            raise FileNotFoundError(f"Scaler not found at {scaler_path}. Please train models first.")
        self.scaler = joblib.load(scaler_path)

        # 2. Load model
        model_path = config.MODEL_FILENAMES.get(self.model_name)
        if model_path is None or not model_path.exists():
            # Fallback to random forest
            model_path = config.MODEL_FILENAMES["random_forest"]
            self.model_name = "random_forest"
        self.model = joblib.load(model_path)

        # 3. Load calibrated weights if available
        weights_path = config.MODEL_FILENAMES["calibrated_weights"]
        if weights_path.exists():
            with open(weights_path, "r") as f:
                self.calibrated_weights = json.load(f)
        else:
            self.calibrated_weights = config.DEFAULT_HI_WEIGHTS

    def set_model(self, model_name: str):
        """Allows dynamic switching between Random Forest, SVM, and Logistic Regression."""
        if model_name in config.MODEL_FILENAMES and config.MODEL_FILENAMES[model_name].exists():
            self.model_name = model_name
            self.model = joblib.load(config.MODEL_FILENAMES[model_name])

    def generate_explanation(
        self,
        predicted_label: str,
        haze_index: float,
        dark_channel_mean: float,
        rms_contrast: float,
        saturation_mean: float,
        entropy: float,
        confidence: float,
        features_dict: Optional[Dict[str, float]] = None
    ) -> str:
        """
        Synthesizes human-interpretable domain explanation for the classification.
        """
        reasons = []
        feat = features_dict or {}
        veil_ratio = feat.get("haze_veil_ratio", 0.0)
        dc_bg = feat.get("dark_channel_bg", dark_channel_mean)
        dc_p85 = feat.get("dark_channel_p85", dark_channel_mean)
        c_deficit_bg = feat.get("contrast_deficit_bg", 0.0)

        # Region-aware veil analysis
        if veil_ratio > 0.70:
            reasons.append(
                f"Severe atmospheric veil blankets {veil_ratio * 100:.1f}% of the scene, with high background airlight ({dc_bg:.2f})."
            )
        elif veil_ratio > 0.40:
            reasons.append(
                f"Significant haze veil ({veil_ratio * 100:.1f}% coverage) severely degrades visibility of distant structures while foreground objects retain local contrast."
            )
        elif veil_ratio < 0.15:
            reasons.append(
                f"Minimal haze veil ({veil_ratio * 100:.1f}% coverage) confirms clear optical transmission with deep unscattered shadow preservation."
            )

        # Contrast degradation
        if c_deficit_bg > 0.50:
            reasons.append(
                f"Background dynamic range is severely compressed ({c_deficit_bg * 100:.1f}% contrast deficit), obscuring horizon details."
            )
        elif rms_contrast < 0.10:
            reasons.append(
                f"Global RMS contrast is heavily compressed ({rms_contrast:.3f}), characteristic of dense scattering."
            )

        # Saturation loss
        if saturation_mean < 0.30:
            reasons.append(
                f"Low color saturation ({saturation_mean:.2f}) indicates Mie wavelength-uniform daylight scattering causing prominent chromatic washout."
            )
        elif saturation_mean > 0.45:
            reasons.append(
                f"Vibrant chromatic saturation ({saturation_mean:.2f}) confirms high spectral fidelity without white airlight saturation."
            )

        summary_reason = " ".join(reasons)
        explanation = (
            f"Image is classified as '{predicted_label}' with {confidence * 100:.1f}% confidence "
            f"and a physical Haze Index of {haze_index:.1f}/100. {summary_reason}"
        )
        return explanation

    def predict(
        self,
        image_source: Union[str, Path, np.ndarray, bytes]
    ) -> Dict[str, Any]:
        """
        Runs complete inference pipeline on an input image.
        """
        # 1. Preprocess Image
        processed_rgb, prep_report = preprocess_image(
            image_source,
            target_size=config.IMAGE_TARGET_SIZE,
            denoise=True
        )

        # 2. Extract Mathematical Features & Calibrated Haze Index
        extraction_res = extract_all_features(processed_rgb, weights=self.calibrated_weights)
        features_dict = extraction_res["features_dict"]
        feature_vector = extraction_res["feature_vector"]
        haze_index = extraction_res["haze_index"]

        # 3. Standardize Feature Vector using fitted Scaler
        df_single = pd.DataFrame([features_dict])[FEATURE_NAMES]
        X_scaled = self.scaler.transform(df_single)

        # 4. Model Prediction & Probabilities
        predicted_class_id = int(self.model.predict(X_scaled)[0])
        probabilities = self.model.predict_proba(X_scaled)[0]
        confidence = float(probabilities[predicted_class_id])

        predicted_label = config.HAZE_CLASS_LABELS[predicted_class_id]
        class_probabilities = {
            config.HAZE_CLASS_LABELS[i]: round(float(probabilities[i]) * 100, 1)
            for i in range(5)
        }

        # 5. Estimate India NAQI (0-500) Score Range from optical severity
        india_aqi = estimate_indian_aqi_range(
            haze_index=haze_index,
            probabilities=probabilities,
            confidence=confidence
        )

        # 6. Generate Explanation
        explanation = self.generate_explanation(
            predicted_label=predicted_label,
            haze_index=haze_index,
            dark_channel_mean=features_dict["dark_channel_mean"],
            rms_contrast=features_dict["rms_contrast"],
            saturation_mean=features_dict["saturation_mean"],
            entropy=features_dict["entropy_global"],
            confidence=confidence,
            features_dict=features_dict
        )
        explanation += (
            f" Estimated India NAQI range is {india_aqi['aqi_range_str']} "
            f"({india_aqi['aqi_range_category']})."
        )

        # Environmental Regulatory Disclaimer
        aqi_disclaimer = (
            "NOTICE: The optical Haze Index (HI 0-100) and Estimated India AQI Range (0-500) are derived from optical "
            "atmospheric scattering and visual degradation in the image. While correlated with airborne particulate matter, "
            "they are not official CPCB sensor measurements of PM2.5/PM10 or gaseous pollutants. For official health advisories, "
            "consult certified local air quality monitoring stations."
        )

        return {
            "predicted_category": predicted_label,
            "predicted_class_id": predicted_class_id,
            "confidence": round(confidence, 4),
            "class_probabilities": class_probabilities,
            "haze_index": haze_index,
            "india_aqi": india_aqi,
            "aqi_low": india_aqi["aqi_low"],
            "aqi_high": india_aqi["aqi_high"],
            "aqi_midpoint": india_aqi["aqi_midpoint"],
            "aqi_range_str": india_aqi["aqi_range_str"],
            "aqi_category": india_aqi["aqi_category"],
            "aqi_range_category": india_aqi["aqi_range_category"],
            "aqi_color": india_aqi["aqi_color"],
            "aqi_health_impact": india_aqi["aqi_health_impact"],
            "dark_channel_value": round(features_dict["dark_channel_mean"], 4),
            "contrast_value": round(features_dict["rms_contrast"], 4),
            "saturation_value": round(features_dict["saturation_mean"], 4),
            "entropy_value": round(features_dict["entropy_global"], 4),
            "brightness_value": round(features_dict["brightness_mean"], 4),
            "atmospheric_light_value": round(features_dict["atmospheric_light_scalar"], 4),
            "features_dict": features_dict,
            "explanation": explanation,
            "aqi_disclaimer": aqi_disclaimer,
            "processed_image": processed_rgb,
            "maps": extraction_res["maps"],
            "model_used": self.model_name
        }


# Global default predictor instance
_predictor = None

def predict_haze(image_source: Union[str, Path, np.ndarray, bytes], model_name: str = "random_forest") -> Dict[str, Any]:
    """Functional convenience wrapper for HazePredictor."""
    global _predictor
    if _predictor is None:
        _predictor = HazePredictor(model_name=model_name)
    else:
        _predictor.set_model(model_name)
    return _predictor.predict(image_source)

"""
Master Feature Extraction Pipeline and Physical Haze Index (HI) Calculator.

Aggregates:
1. Region-aware Dark Channel Prior (Background D_bg, 85th percentile D_85, Veil ratio)
2. Contrast metrics (Global & Background dynamic range deficit)
3. Saturation metrics (HSV Saturation & Chroma deficit)
4. Shannon Information Entropy (Histogram texture complexity)
5. Brightness & Atmospheric Light (Airlight pedestal & shadow elevation)
6. Physical Calibrated Haze Index (HI):
   HI = 100 * [ W1 * D_eff + W2 * Veil_ratio + W3 * (1 - C_bg) + W4 * (1 - S) ]
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from .dark_channel import extract_dark_channel_features
from .contrast import extract_contrast_features
from .saturation import extract_saturation_features
from .entropy import extract_entropy_features
from .brightness import extract_brightness_features


# Canonical ordered feature list used across ML models
FEATURE_NAMES: List[str] = [
    "dark_channel_mean",
    "dark_channel_p85",
    "dark_channel_p95",
    "dark_channel_bg",
    "haze_depth_gradient",
    "haze_veil_ratio",
    "shadow_floor",
    "atmospheric_light_scalar",
    "michelson_contrast",
    "michelson_contrast_bg",
    "contrast_deficit_bg",
    "rms_contrast",
    "local_contrast",
    "edge_energy",
    "saturation_mean",
    "saturation_deficit",
    "chroma_mean",
    "entropy_global",
    "entropy_normalized",
    "brightness_mean",
    "brightness_p10"
]


def calculate_haze_index(
    d_effective: float,
    veil_ratio: float,
    contrast_deficit_bg: float,
    sat_deficit: float,
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Computes the physically grounded atmospheric Haze Index (HI) on a 0-100 scale:

    HI = 100 * [ W1 * D_eff + W2 * Veil_ratio + W3 * C_deficit_bg + W4 * S_deficit ]

    Where:
    - D_eff: Effective dark channel max(D_bg, D_85) [0, 1] (elevated by airlight scattering)
    - Veil_ratio: Fraction of pixels with D(x) > 0.35 [0, 1] (extent of haze blanket)
    - C_deficit_bg: Background dynamic range deficit [0, 1] (vanishing distant structures)
    - S_deficit: Color saturation loss [0, 1] (chromatic washout)
    - W1, W2, W3, W4: Normalized physics weights (sum to 1.0)
    """
    if weights is None:
        weights = {
            "W1_effective_dark_channel": 0.35,
            "W2_haze_veil_ratio": 0.25,
            "W3_background_contrast_deficit": 0.20,
            "W4_saturation_deficit": 0.20
        }

    w1 = weights.get("W1_effective_dark_channel", 0.35)
    w2 = weights.get("W2_haze_veil_ratio", 0.25)
    w3 = weights.get("W3_background_contrast_deficit", 0.20)
    w4 = weights.get("W4_saturation_deficit", 0.20)

    # Normalize inputs to ensure strict [0, 1] domain
    d_norm = float(np.clip(d_effective, 0.0, 1.0))
    v_norm = float(np.clip(veil_ratio, 0.0, 1.0))
    c_norm = float(np.clip(contrast_deficit_bg, 0.0, 1.0))
    s_norm = float(np.clip(sat_deficit, 0.0, 1.0))

    raw_score = (w1 * d_norm) + (w2 * v_norm) + (w3 * c_norm) + (w4 * s_norm)
    haze_index = float(np.clip(raw_score * 100.0, 0.0, 100.0))

    return round(haze_index, 2)


def extract_all_features(
    image_rgb: np.ndarray,
    weights: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Extracts all mathematical formula features from an image,
    computes the calibrated physical Haze Index, and formats outputs for ML training/prediction.
    """
    # 1. Dark Channel Prior & Atmospheric Light
    dcp_data = extract_dark_channel_features(image_rgb)

    # 2. Contrast Metrics (Global & Background)
    contrast_data = extract_contrast_features(image_rgb)

    # 3. Saturation Metrics
    saturation_data = extract_saturation_features(image_rgb)

    # 4. Information Entropy Metrics
    entropy_data = extract_entropy_features(image_rgb)

    # 5. Brightness & Luminance Distribution
    brightness_data = extract_brightness_features(image_rgb)

    # 6. Effective Dark Channel (Combines background mean and 85th percentile)
    # Immune to close foreground dark objects (cars, bikes, clothes)
    d_eff = max(dcp_data["dark_channel_bg"], dcp_data["dark_channel_p85"])

    # 7. Calculate Mathematical Haze Index (HI)
    hi_score = calculate_haze_index(
        d_effective=d_eff,
        veil_ratio=dcp_data["haze_veil_ratio"],
        contrast_deficit_bg=contrast_data["contrast_deficit_bg"],
        sat_deficit=saturation_data["saturation_deficit"],
        weights=weights
    )

    # Compile flat feature dictionary matching FEATURE_NAMES
    features_dict = {
        "dark_channel_mean": dcp_data["dark_channel_mean"],
        "dark_channel_p85": dcp_data["dark_channel_p85"],
        "dark_channel_p95": dcp_data["dark_channel_p95"],
        "dark_channel_bg": dcp_data["dark_channel_bg"],
        "haze_depth_gradient": dcp_data["haze_depth_gradient"],
        "haze_veil_ratio": dcp_data["haze_veil_ratio"],
        "shadow_floor": dcp_data["shadow_floor"],
        "atmospheric_light_scalar": dcp_data["atmospheric_light_scalar"],
        "michelson_contrast": contrast_data["michelson_contrast"],
        "michelson_contrast_bg": contrast_data["michelson_contrast_bg"],
        "contrast_deficit_bg": contrast_data["contrast_deficit_bg"],
        "rms_contrast": contrast_data["rms_contrast"],
        "local_contrast": contrast_data["local_contrast"],
        "edge_energy": contrast_data["edge_energy"],
        "saturation_mean": saturation_data["saturation_mean"],
        "saturation_deficit": saturation_data["saturation_deficit"],
        "chroma_mean": saturation_data["chroma_mean"],
        "entropy_global": entropy_data["entropy_global"],
        "entropy_normalized": entropy_data["entropy_normalized"],
        "brightness_mean": brightness_data["brightness_mean"],
        "brightness_p10": brightness_data["brightness_p10"]
    }

    feature_vector = [features_dict[name] for name in FEATURE_NAMES]

    return {
        "features_dict": features_dict,
        "feature_vector": feature_vector,
        "feature_names": FEATURE_NAMES,
        "haze_index": hi_score,
        "maps": {
            "dark_channel": dcp_data["dark_channel_map"],
            "saturation": saturation_data["saturation_map"],
            "luminance": contrast_data["luminance_map"]
        }
    }


def features_to_dataframe(feature_list: List[Dict[str, float]]) -> pd.DataFrame:
    """Converts a list of feature dictionaries into an ordered pandas DataFrame."""
    df = pd.DataFrame(feature_list)
    return df[FEATURE_NAMES]

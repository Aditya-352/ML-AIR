"""
Global Configuration & Constants for Atmospheric Haze Detection System.
"""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
MODELS_DIR = BASE_DIR / "models"
VISUALIZATION_DIR = BASE_DIR / "visualization"

# Haze Intensity Categories (0 to 4)
HAZE_CLASSES = [
    "clear",
    "low_haze",
    "moderate_haze",
    "high_haze",
    "severe_haze"
]

HAZE_CLASS_LABELS = {
    0: "Clear Atmosphere",
    1: "Low Haze",
    2: "Moderate Haze",
    3: "High Haze",
    4: "Severe Haze"
}

# India National Air Quality Index (NAQI / CPCB) Categories (0 to 500)
INDIA_AQI_CATEGORIES = [
    {
        "min": 0,
        "max": 50,
        "label": "Good",
        "color": "#00B050",
        "health_impact": "Minimal impact."
    },
    {
        "min": 51,
        "max": 100,
        "label": "Satisfactory",
        "color": "#66BB6A",
        "health_impact": "Minor breathing discomfort to sensitive people."
    },
    {
        "min": 101,
        "max": 200,
        "label": "Moderate",
        "color": "#E6A800",
        "health_impact": "Breathing discomfort to people with lungs, asthma, and heart diseases."
    },
    {
        "min": 201,
        "max": 300,
        "label": "Poor",
        "color": "#FF7F00",
        "health_impact": "Breathing discomfort to most people on prolonged exposure."
    },
    {
        "min": 301,
        "max": 400,
        "label": "Very Poor",
        "color": "#E53935",
        "health_impact": "Respiratory illness on prolonged exposure."
    },
    {
        "min": 401,
        "max": 500,
        "label": "Severe",
        "color": "#990000",
        "health_impact": "Affects healthy people and seriously impacts those with existing diseases."
    }
]

# Image Preprocessing Standard Parameters
IMAGE_TARGET_SIZE = (512, 512)   # Standardized resolution for feature extraction
DENOISE_FILTER = "bilateral"     # Preserves critical edges while removing sensor noise
BILATERAL_D = 9                  # Diameter of each pixel neighborhood
BILATERAL_SIGMA_COLOR = 75       # Filter sigma in the color space
BILATERAL_SIGMA_SPACE = 75       # Filter sigma in the coordinate space

# Feature Extraction Parameters
DARK_CHANNEL_PATCH_SIZE = 15     # Local window size Omega(x) for Dark Channel Prior
ATMOSPHERIC_LIGHT_TOP_RATIO = 0.001  # Top 0.1% brightest pixels in dark channel
EPSILON = 1e-6                   # Numerical stability constant against zero-division

# Default Calibrated Haze Index (HI) Weights (Phase 1 Baseline)
# HI = 100 * (W1*D + W2*(1-C) + W3*(1-S) + W4*N)
DEFAULT_HI_WEIGHTS = {
    "W1_dark_channel": 0.40,
    "W2_contrast_deficit": 0.25,
    "W3_saturation_deficit": 0.20,
    "W4_brightness": 0.15
}

# Machine Learning Constants
RANDOM_STATE = 42
CV_FOLDS = 5
MODEL_FILENAMES = {
    "random_forest": MODELS_DIR / "rf_haze_model.joblib",
    "svm": MODELS_DIR / "svm_haze_model.joblib",
    "logistic_regression": MODELS_DIR / "logreg_haze_model.joblib",
    "scaler": MODELS_DIR / "feature_scaler.joblib",
    "calibrated_weights": MODELS_DIR / "calibrated_weights.json"
}

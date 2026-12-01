"""
Features Package Initialization.
"""

from .dark_channel import compute_dark_channel, estimate_atmospheric_light, extract_dark_channel_features
from .contrast import (
    compute_michelson_contrast,
    compute_rms_contrast,
    compute_local_contrast,
    compute_laplacian_edge_energy,
    extract_contrast_features
)
from .saturation import compute_hsv_saturation_map, compute_chroma_difference, extract_saturation_features
from .entropy import compute_shannon_entropy, compute_local_entropy_map, extract_entropy_features
from .brightness import extract_brightness_features
from .feature_extraction import (
    FEATURE_NAMES,
    calculate_haze_index,
    extract_all_features,
    features_to_dataframe
)

__all__ = [
    "compute_dark_channel",
    "estimate_atmospheric_light",
    "extract_dark_channel_features",
    "compute_michelson_contrast",
    "compute_rms_contrast",
    "compute_local_contrast",
    "compute_laplacian_edge_energy",
    "extract_contrast_features",
    "compute_hsv_saturation_map",
    "compute_chroma_difference",
    "extract_saturation_features",
    "compute_shannon_entropy",
    "compute_local_entropy_map",
    "extract_entropy_features",
    "extract_brightness_features",
    "FEATURE_NAMES",
    "calculate_haze_index",
    "extract_all_features",
    "features_to_dataframe"
]

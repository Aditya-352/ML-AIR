"""
Mathematical Implementation of Color Saturation for Atmospheric Haze Detection.

Physical Principles:
Atmospheric haze consists of suspended particles that scatter daylight uniformly across
all visible wavelengths (Mie scattering). This white airlight combines additively with
the colored light reflected from scene objects:

    I(x) = J(x) * t(x) + A * (1 - t(x))

Because airlight A is near-white (equal R, G, and B intensities), as haze concentration increases:
- The spread between R, G, and B shrinks towards zero.
- The color saturation S fades from vibrant color to pale, washed-out grayish-white.

Mathematical Formulas:
1. HSV Saturation:
   S_hsv = (max(R, G, B) - min(R, G, B)) / (max(R, G, B) + epsilon)

2. Channel Difference / Chroma:
   Chroma = max(R, G, B) - min(R, G, B)

3. Saturation Deficit:
   S_deficit = 1.0 - S_mean
"""

from typing import Dict, Any
import numpy as np
import cv2


def compute_hsv_saturation_map(image_rgb: np.ndarray) -> np.ndarray:
    """
    Converts RGB image to HSV color space and extracts the Saturation channel.

    Args:
        image_rgb: RGB image (uint8 or float)

    Returns:
        np.ndarray: 2D Saturation map in range [0, 1] (float32)
    """
    if image_rgb.dtype != np.uint8:
        img_uint8 = (np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        img_uint8 = image_rgb

    # cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV) returns H in [0, 179], S in [0, 255], V in [0, 255]
    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    return saturation


def compute_chroma_difference(image_rgb: np.ndarray) -> np.ndarray:
    """
    Computes direct RGB channel difference:
    Chroma(x) = max(R, G, B) - min(R, G, B)

    In clear air, vegetation (high green, low red/blue) and sky (high blue, lower red)
    yield high chroma. Under heavy haze, airlight pulls all channels toward parity.
    """
    if image_rgb.dtype == np.uint8:
        img_float = image_rgb.astype(np.float32) / 255.0
    else:
        img_float = np.clip(image_rgb.astype(np.float32), 0.0, 1.0)

    max_c = np.max(img_float, axis=2)
    min_c = np.min(img_float, axis=2)
    chroma = max_c - min_c
    return chroma


def extract_saturation_features(
    image_rgb: np.ndarray
) -> Dict[str, Any]:
    """
    Extracts statistical color saturation metrics from an RGB image.

    Features extracted:
    - saturation_mean: Average color purity in [0, 1] (High = clear, Low = hazy)
    - saturation_std: Spatial variance of saturation
    - saturation_deficit: (1 - saturation_mean) directly proportional to haze
    - chroma_mean: Average RGB channel spread
    - saturation_map: 2D saturation array for visualization
    """
    sat_map = compute_hsv_saturation_map(image_rgb)
    chroma_map = compute_chroma_difference(image_rgb)

    sat_mean = float(np.mean(sat_map))
    sat_std = float(np.std(sat_map))
    sat_deficit = float(np.clip(1.0 - sat_mean, 0.0, 1.0))
    chroma_mean = float(np.mean(chroma_map))

    return {
        "saturation_mean": sat_mean,
        "saturation_std": sat_std,
        "saturation_deficit": sat_deficit,
        "chroma_mean": chroma_mean,
        "saturation_map": sat_map
    }

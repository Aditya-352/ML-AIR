"""
Mathematical Implementation of Brightness and Luminance Distribution Features.

Physical Principles:
Atmospheric haze produces scattered ambient light that uniformly illuminates the sensor,
raising the minimum intensity pedestal (black level) and compressing the dynamic range.
Measuring the mean luminance, upper-quartile luminance, and distribution spread
provides key statistical evidence of atmospheric light scattering.
"""

from typing import Dict, Any
import numpy as np
import cv2


def extract_brightness_features(image_rgb: np.ndarray) -> Dict[str, Any]:
    """
    Computes brightness and luminance distribution features from an RGB image.

    Features extracted:
    - brightness_mean: Average luminance in [0, 1]
    - brightness_std: Standard deviation of luminance
    - brightness_p10: 10th percentile (shadow baseline; higher in dense haze)
    - brightness_p90: 90th percentile (highlights)
    - bright_pixel_ratio: Fraction of pixels with luminance > 0.8 (sky/airlight zone)
    - dark_pixel_ratio: Fraction of pixels with luminance < 0.2 (shadow zones)
    """
    if image_rgb.dtype == np.uint8:
        img_float = image_rgb.astype(np.float32) / 255.0
    else:
        img_float = np.clip(image_rgb.astype(np.float32), 0.0, 1.0)

    # Standard ITU-R BT.601 perceptual luminance formula
    luminance = 0.299 * img_float[:, :, 0] + 0.587 * img_float[:, :, 1] + 0.114 * img_float[:, :, 2]

    b_mean = float(np.mean(luminance))
    b_std = float(np.std(luminance))
    b_p10 = float(np.percentile(luminance, 10))
    b_p90 = float(np.percentile(luminance, 90))

    bright_ratio = float(np.mean(luminance > 0.8))
    dark_ratio = float(np.mean(luminance < 0.2))

    return {
        "brightness_mean": b_mean,
        "brightness_std": b_std,
        "brightness_p10": b_p10,
        "brightness_p90": b_p90,
        "bright_pixel_ratio": bright_ratio,
        "dark_pixel_ratio": dark_ratio
    }

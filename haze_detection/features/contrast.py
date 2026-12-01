"""
Mathematical Implementation of Image Contrast Metrics for Haze Analysis.

Mathematical Formulas:
1. Global Michelson Contrast:
   C_michelson = (I_max - I_min) / (I_max + I_min + epsilon)
   Measures the dynamic range spread normalized by intensity sum.

2. RMS Contrast (Root Mean Square / Standard Deviation Contrast):
   C_rms = sqrt( (1 / (N - 1)) * sum( (I(x, y) - I_bar)^2 ) )
   Directly represents the perceptual contrast sensitivity of human vision.

3. Local Patch-Based Contrast:
   Evaluated over local tiles or via Laplacian gradient energy.
   As haze blankets a scene, high-frequency edge gradients fade to zero.
"""

from typing import Dict, Any
import numpy as np
import cv2


def compute_michelson_contrast(
    luminance: np.ndarray,
    epsilon: float = 1e-6
) -> float:
    """
    Computes global Michelson Contrast:
    C = (I_max - I_min) / (I_max + I_min + epsilon)

    Intuition:
    Clear images have bright highlights and deep shadows, giving high Michelson contrast (closer to 1.0).
    Haze elevates shadows and softens highlights, compressing the range and lowering C.

    Args:
        luminance: 2D array of grayscale luminance in range [0, 1]
        epsilon: Small numerical stability term preventing division by zero

    Returns:
        float: Michelson contrast value in range [0, 1]
    """
    # Use 99th and 1st percentiles to avoid single outlier/hot-pixel sensitivity
    i_max = float(np.percentile(luminance, 99.0))
    i_min = float(np.percentile(luminance, 1.0))

    contrast = (i_max - i_min) / (i_max + i_min + epsilon)
    return float(np.clip(contrast, 0.0, 1.0))


def compute_rms_contrast(luminance: np.ndarray) -> float:
    """
    Computes Root Mean Square (RMS) contrast, defined as the standard deviation
    of pixel intensities normalized across the scene.

    RMS contrast does not rely on extreme pixel values and is robust against sensor noise.
    """
    rms = float(np.std(luminance))
    return rms


def compute_local_contrast(
    luminance: np.ndarray,
    tile_size: int = 16
) -> float:
    """
    Computes mean local contrast across spatial tiles using fast vectorized block reshaping.

    Args:
        luminance: 2D array [0, 1]
        tile_size: Window dimension for local contrast evaluation

    Returns:
        float: Mean local standard deviation across all tiles
    """
    h, w = luminance.shape
    h_crop = (h // tile_size) * tile_size
    w_crop = (w // tile_size) * tile_size
    if h_crop < tile_size or w_crop < tile_size:
        return float(np.std(luminance))

    lum_crop = luminance[:h_crop, :w_crop]
    # Reshape into (num_h, tile_size, num_w, tile_size) and swap to (num_h, num_w, tile_size, tile_size)
    blocks = lum_crop.reshape(h_crop // tile_size, tile_size, w_crop // tile_size, tile_size).swapaxes(1, 2)
    stds = np.std(blocks, axis=(2, 3))
    return float(np.mean(stds))


def compute_laplacian_edge_energy(luminance: np.ndarray) -> float:
    """
    Computes edge energy using the variance of the Laplacian filter:
    Var(Delta(I)) = Var( (d^2 I / dx^2) + (d^2 I / dy^2) )

    Intuition:
    Clear images have crisp sharp edges resulting in high Laplacian variance.
    Atmospheric haze blurs edges, severely reducing edge energy.
    """
    # Scale to 0-255 uint8 for standard OpenCV Laplacian
    lum_uint8 = (luminance * 255.0).clip(0, 255).astype(np.uint8)
    laplacian = cv2.Laplacian(lum_uint8, cv2.CV_64F)
    variance = float(laplacian.var())

    # Normalize roughly to a [0, 1] scale using log-transform
    # log1p(variance) / 10 is well-conditioned
    norm_energy = np.log1p(variance) / 10.0
    return float(np.clip(norm_energy, 0.0, 1.0))


def extract_contrast_features(
    image_rgb: np.ndarray,
    epsilon: float = 1e-6
) -> Dict[str, Any]:
    """
    Computes contrast features from an RGB image, including global and background-specific metrics.

    Features extracted:
    - michelson_contrast: Global dynamic range spread
    - rms_contrast: Global standard deviation of luminance
    - local_contrast: Mean local tile standard deviation
    - edge_energy: Normalized Laplacian variance
    - michelson_contrast_bg: Dynamic range in background / horizon zone (upper 55%)
    - contrast_deficit_bg: (1 - michelson_contrast_bg)
    """
    # Convert RGB to grayscale luminance in [0, 1]
    if image_rgb.dtype == np.uint8:
        img_float = image_rgb.astype(np.float32) / 255.0
    else:
        img_float = image_rgb.astype(np.float32)
        if img_float.max() > 1.0:
            img_float = img_float / 255.0

    luminance = cv2.cvtColor((img_float * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    h = luminance.shape[0]
    split_y = int(h * 0.55)
    lum_bg = luminance[:split_y, :]

    c_michelson = compute_michelson_contrast(luminance, epsilon=epsilon)
    c_rms = compute_rms_contrast(luminance)
    c_local = compute_local_contrast(luminance, tile_size=16)
    c_edge = compute_laplacian_edge_energy(luminance)
    c_mic_bg = compute_michelson_contrast(lum_bg, epsilon=epsilon)
    c_deficit_bg = float(np.clip(1.0 - c_mic_bg, 0.0, 1.0))

    return {
        "michelson_contrast": c_michelson,
        "rms_contrast": c_rms,
        "local_contrast": c_local,
        "edge_energy": c_edge,
        "michelson_contrast_bg": c_mic_bg,
        "contrast_deficit_bg": c_deficit_bg,
        "luminance_map": luminance
    }

"""
Mathematical Implementation of Shannon Information Entropy for Haze Detection.

Mathematical Formula:
1. Shannon Entropy:
   H = - sum_{i=0}^{255} p(i) * log2( p(i) )
   where p(i) is the probability distribution of gray level i in the image histogram.

2. Normalized Entropy:
   H_norm = H / log2(256) = H / 8.0
   Bound strictly within [0, 1].

Intuition:
In a clear outdoor landscape, there is rich visual information: intricate tree foliage,
rock textures, architectural lines, and shadows. The histogram is dispersed across many bins,
yielding high entropy.
When dense haze blankets the scene, subtle textures are smoothed out, and pixel values
cluster around the atmospheric airlight color. The distribution collapses into fewer bins,
leading to a noticeable drop in entropy.
"""

from typing import Dict, Any
import numpy as np
import cv2


def compute_shannon_entropy(luminance_uint8: np.ndarray) -> float:
    """
    Computes global Shannon Entropy of an 8-bit grayscale image.

    Args:
        luminance_uint8: 2D uint8 image with values in [0, 255]

    Returns:
        float: Entropy in bits (range [0, 8.0])
    """
    # Compute normalized histogram
    hist, _ = np.histogram(luminance_uint8, bins=256, range=(0, 256), density=True)

    # Filter out empty bins to avoid log2(0)
    non_zero_probs = hist[hist > 0]

    # H = - sum( p * log2(p) )
    entropy = -float(np.sum(non_zero_probs * np.log2(non_zero_probs)))
    return entropy


def compute_local_entropy_map(
    luminance_uint8: np.ndarray,
    tile_size: int = 64
) -> float:
    """
    Computes average local block entropy across the scene using fast bincount.

    Args:
        luminance_uint8: Grayscale uint8 array
        tile_size: Size of local patch (default 64x64)

    Returns:
        float: Mean local entropy across tiles
    """
    h, w = luminance_uint8.shape
    h_crop = (h // tile_size) * tile_size
    w_crop = (w // tile_size) * tile_size
    if h_crop < tile_size or w_crop < tile_size:
        return compute_shannon_entropy(luminance_uint8)

    # Reshape into tiles
    tiles = luminance_uint8[:h_crop, :w_crop].reshape(
        h_crop // tile_size, tile_size, w_crop // tile_size, tile_size
    ).swapaxes(1, 2).reshape(-1, tile_size * tile_size)

    entropies = []
    tile_len = float(tile_size * tile_size)
    for tile_flat in tiles:
        counts = np.bincount(tile_flat, minlength=256)
        probs = counts[counts > 0] / tile_len
        entropies.append(-float(np.sum(probs * np.log2(probs))))

    return float(np.mean(entropies)) if entropies else 0.0


def extract_entropy_features(image_rgb: np.ndarray) -> Dict[str, Any]:
    """
    Extracts information entropy features from an RGB image.

    Features extracted:
    - entropy_global: Global Shannon entropy in bits [0, 8]
    - entropy_normalized: Scaled to [0, 1] range (H / 8.0)
    - entropy_local_mean: Mean block entropy across spatial regions
    """
    if image_rgb.dtype != np.uint8:
        img_uint8 = (np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        img_uint8 = image_rgb

    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)

    h_global = compute_shannon_entropy(gray)
    h_norm = float(np.clip(h_global / 8.0, 0.0, 1.0))
    h_local = compute_local_entropy_map(gray, tile_size=32)

    return {
        "entropy_global": h_global,
        "entropy_normalized": h_norm,
        "entropy_local_mean": h_local
    }

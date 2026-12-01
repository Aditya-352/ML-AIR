"""
Mathematical Implementation of Dark Channel Prior and Atmospheric Light Estimation.

Reference:
Kaiming He, Jian Sun, Xiaoou Tang. "Single Image Haze Removal Using Dark Channel Prior."
IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2011.

Mathematical Formula:
1. Minimum Color Channel:
   I_min(x) = min_{c in {R, G, B}} I^c(x)

2. Dark Channel with local patch Omega(x):
   D(x) = min_{y in Omega(x)} ( I_min(y) )

3. Atmospheric Light (A):
   Pick the top 0.1% brightest pixels in the dark channel D(x).
   Among these pixels, select the maximum intensity in the original input image I.
"""

from typing import Tuple, Dict, Any
import numpy as np
import cv2


def compute_dark_channel(
    image_rgb: np.ndarray,
    patch_size: int = 15
) -> np.ndarray:
    """
    Computes the Dark Channel Prior of an RGB image.

    Intuition:
    In most outdoor non-sky patches, at least one color channel has very low intensity
    (close to zero) due to colorful objects, dark shadows, or foliage.
    However, when atmospheric haze is present, scattered airlight illuminates these dark areas.
    Therefore, the darker channel intensity directly correlates with haze concentration!

    Args:
        image_rgb: RGB image (uint8 [0, 255] or float [0, 1])
        patch_size: Size of the local square window Omega(x). Must be an odd integer.

    Returns:
        np.ndarray: 2D dark channel map (float32 in range [0, 1]).
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {image_rgb.shape}")

    # Ensure float representation in [0, 1]
    if image_rgb.dtype == np.uint8:
        img_float = image_rgb.astype(np.float32) / 255.0
    else:
        img_float = image_rgb.astype(np.float32)
        if img_float.max() > 1.0:
            img_float = img_float / 255.0

    # Step 1: Minimum across color channels (R, G, B)
    # min_c I^c(x)
    min_channel = np.min(img_float, axis=2)

    # Step 2: Minimum over local spatial neighborhood Omega(x)
    # In mathematical morphology, minimum filter over a rectangular structuring element
    # is equivalent to erosion: cv2.erode()
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)

    return dark_channel.astype(np.float32)


def estimate_atmospheric_light(
    image_rgb: np.ndarray,
    dark_channel: np.ndarray,
    top_ratio: float = 0.001
) -> Tuple[np.ndarray, float]:
    """
    Estimates global atmospheric light A from the dark channel and RGB image.

    Intuition:
    The brightest pixels in the dark channel correspond to the most haze-opaque regions
    (e.g., deep sky or distant horizon). We take the top 0.1% brightest pixels in D(x),
    and within that subset, locate the pixel with the highest luminance in the RGB image.

    Args:
        image_rgb: RGB image (uint8 or float)
        dark_channel: 2D dark channel map [0, 1]
        top_ratio: Proportion of highest dark channel pixels to inspect (default 0.001 = 0.1%)

    Returns:
        Tuple[np.ndarray, float]:
            - atmospheric_light_rgb: [A_r, A_g, A_b] in range [0, 1]
            - atmospheric_light_scalar: Average scalar intensity of A in [0, 1]
    """
    if image_rgb.dtype == np.uint8:
        img_float = image_rgb.astype(np.float32) / 255.0
    else:
        img_float = image_rgb.astype(np.float32)
        if img_float.max() > 1.0:
            img_float = img_float / 255.0

    h, w = dark_channel.shape
    num_pixels = h * w
    num_top = max(1, int(num_pixels * top_ratio))

    # Flatten dark channel and find indices of top pixels
    flat_dark = dark_channel.ravel()
    # argpartition places the top num_top elements at the end
    top_indices = np.argpartition(flat_dark, -num_top)[-num_top:]

    # Reshape original image to (num_pixels, 3)
    flat_img = img_float.reshape(-1, 3)
    candidate_pixels = flat_img[top_indices]

    # Find the candidate with maximum luminance (or maximum L1/L2 norm)
    # Luminance formula: 0.299 R + 0.587 G + 0.114 B
    luminances = (
        0.299 * candidate_pixels[:, 0] +
        0.587 * candidate_pixels[:, 1] +
        0.114 * candidate_pixels[:, 2]
    )
    best_candidate_idx = np.argmax(luminances)
    atmospheric_light_rgb = candidate_pixels[best_candidate_idx]

    # Bound to valid range [0, 1]
    atmospheric_light_rgb = np.clip(atmospheric_light_rgb, 0.0, 1.0)
    atmospheric_light_scalar = float(np.mean(atmospheric_light_rgb))

    return atmospheric_light_rgb, atmospheric_light_scalar


def extract_dark_channel_features(
    image_rgb: np.ndarray,
    patch_size: int = 15
) -> Dict[str, Any]:
    """
    Computes summary statistical and region-aware features derived from the Dark Channel Prior.

    Features extracted:
    - dark_channel_mean: Overall average dark channel
    - dark_channel_std: Spatial variance of dark channel
    - dark_channel_p75: 75th percentile (resistant to dark foreground objects)
    - dark_channel_p85: 85th percentile (focuses on atmospheric haze layer)
    - dark_channel_p95: 95th percentile intensity
    - dark_channel_max: Peak dark channel value
    - dark_channel_bg: Mean dark channel in background / horizon zone (upper 55%)
    - dark_channel_fg: Mean dark channel in immediate foreground zone (lower 45%)
    - haze_depth_gradient: Difference between background and foreground (D_bg - D_fg)
    - haze_veil_ratio: Fraction of pixels with dark channel > 0.35 (direct measure of haze cover)
    - shadow_floor: 5th percentile intensity (near 0 in clear air, elevated in haze)
    - atmospheric_light_scalar: Estimated atmospheric light intensity A
    - atmospheric_light_rgb: 3-channel atmospheric light
    - dark_channel_map: The full 2D map for visualization
    """
    dark_map = compute_dark_channel(image_rgb, patch_size=patch_size)
    atm_rgb, atm_scalar = estimate_atmospheric_light(image_rgb, dark_map)

    h, w = dark_map.shape
    split_y = int(h * 0.55)
    bg_dc = dark_map[:split_y, :]
    fg_dc = dark_map[split_y:, :]

    dc_mean = float(np.mean(dark_map))
    dc_bg = float(np.mean(bg_dc))
    dc_fg = float(np.mean(fg_dc))
    dc_p75 = float(np.percentile(dark_map, 75))
    dc_p85 = float(np.percentile(dark_map, 85))
    dc_p95 = float(np.percentile(dark_map, 95))
    shadow_floor = float(np.percentile(dark_map, 5))
    veil_ratio = float(np.mean(dark_map > 0.35))

    return {
        "dark_channel_mean": dc_mean,
        "dark_channel_std": float(np.std(dark_map)),
        "dark_channel_p75": dc_p75,
        "dark_channel_p85": dc_p85,
        "dark_channel_p95": dc_p95,
        "dark_channel_max": float(np.max(dark_map)),
        "dark_channel_bg": dc_bg,
        "dark_channel_fg": dc_fg,
        "haze_depth_gradient": float(dc_bg - dc_fg),
        "haze_veil_ratio": veil_ratio,
        "shadow_floor": shadow_floor,
        "atmospheric_light_scalar": atm_scalar,
        "atmospheric_light_rgb": atm_rgb.tolist(),
        "dark_channel_map": dark_map
    }

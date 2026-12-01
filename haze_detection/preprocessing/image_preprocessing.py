"""
Image Preprocessing Pipeline for Atmospheric Haze Detection.

Key Responsibilities:
1. Robust image loading (handles path strings, Path objects, numpy arrays, and byte streams).
2. Color-space standardization: BGR -> RGB (preventing channel swaps common in OpenCV).
3. Scale normalization: Standardized resolution (512x512) for consistent spatial feature calculation.
4. Edge-preserving noise suppression: Bilateral filtering removes sensor noise without destroying
   atmospheric edge gradients.
5. Image sanity and quality validation: Detects corrupted, pure-black, or clipped/overexposed inputs.
"""

import os
from pathlib import Path
from typing import Union, Tuple, Optional, Dict, Any
import cv2
import numpy as np


class ImageQualityError(ValueError):
    """Raised when an input image fails quality or sanity checks."""
    pass


def load_and_validate_image(
    image_source: Union[str, Path, np.ndarray, bytes],
    min_resolution: Tuple[int, int] = (64, 64)
) -> np.ndarray:
    """
    Loads an image from various source formats and validates basic structural integrity.

    Args:
        image_source: File path, Path object, numpy array, or raw bytes.
        min_resolution: (min_width, min_height) acceptable boundary.

    Returns:
        np.ndarray: Validated RGB image with pixel values in range [0, 255] (uint8).

    Raises:
        FileNotFoundError: If a given file path does not exist.
        ImageQualityError: If image cannot be decoded, has invalid channels, or is below min resolution.
    """
    image_rgb = None

    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found at: {path.resolve()}")
        # cv2.imread loads in BGR
        img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ImageQualityError(f"Failed to decode image at path: {path.name}. File may be corrupted.")
        image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    elif isinstance(image_source, bytes):
        nparr = np.frombuffer(image_source, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ImageQualityError("Failed to decode image from provided byte stream.")
        image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    elif isinstance(image_source, np.ndarray):
        # Validate array dimensions
        if image_source.ndim == 2:
            # Grayscale provided -> convert to 3-channel RGB
            image_rgb = cv2.cvtColor(image_source, cv2.COLOR_GRAY2RGB)
        elif image_source.ndim == 3 and image_source.shape[2] == 3:
            image_rgb = image_source.copy()
        elif image_source.ndim == 3 and image_source.shape[2] == 4:
            # RGBA -> drop alpha channel
            image_rgb = image_source[:, :, :3].copy()
        else:
            raise ImageQualityError(f"Unsupported array shape: {image_source.shape}. Expected (H, W, 3).")
    else:
        raise TypeError(f"Unsupported image_source type: {type(image_source)}")

    # Ensure correct dtype
    if image_rgb.dtype != np.uint8:
        if np.max(image_rgb) <= 1.0:
            image_rgb = (image_rgb * 255.0).clip(0, 255).astype(np.uint8)
        else:
            image_rgb = image_rgb.clip(0, 255).astype(np.uint8)

    # Validate resolution
    h, w = image_rgb.shape[:2]
    if w < min_resolution[0] or h < min_resolution[1]:
        raise ImageQualityError(
            f"Image dimensions ({w}x{h}) fall below minimum required resolution: {min_resolution}"
        )

    return image_rgb


def check_image_health(image_rgb: np.ndarray) -> Dict[str, Any]:
    """
    Performs data quality checks on the RGB image:
    - Dynamic range (spread between minimum and maximum pixel intensity)
    - Mean and standard deviation of luminance
    - Degenerate cases (completely pitch black or completely white)

    Args:
        image_rgb: RGB image (uint8, shape [H, W, 3])

    Returns:
        dict: Diagnostic metrics with 'is_healthy' boolean flag and status message.
    """
    # Convert to grayscale to evaluate overall luminance
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    min_val, max_val = int(np.min(gray)), int(np.max(gray))
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))

    is_healthy = True
    issues = []

    # Check 1: Zero dynamic range (completely uniform image)
    if max_val - min_val < 5:
        is_healthy = False
        issues.append("Image is virtually uniform with negligible dynamic range.")

    # Check 2: Total darkness (underexposed/blackout sensor failure)
    if mean_val < 3.0 and max_val < 15:
        is_healthy = False
        issues.append("Image is severely underexposed or completely dark.")

    # Check 3: Total saturation (blown out / whiteout)
    if mean_val > 252.0 and min_val > 240:
        is_healthy = False
        issues.append("Image is severely blown out / saturated pure white.")

    return {
        "is_healthy": is_healthy,
        "min_luminance": min_val,
        "max_luminance": max_val,
        "mean_luminance": round(mean_val, 2),
        "std_luminance": round(std_val, 2),
        "issues": issues
    }


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (512, 512),
    maintain_aspect_ratio: bool = True
) -> np.ndarray:
    """
    Resizes the image to target_size (width, height).
    If maintain_aspect_ratio is True, the image is scaled proportionally and padded
    with reflection/edge borders to avoid aspect distortion of geometric structures.

    Args:
        image: Input RGB image (np.ndarray)
        target_size: (target_width, target_height) tuple
        maintain_aspect_ratio: Whether to preserve aspect ratio

    Returns:
        np.ndarray: Resized image with shape (target_height, target_width, channels)
    """
    target_w, target_h = target_size
    h, w = image.shape[:2]

    if (w, h) == (target_w, target_h):
        return image

    if not maintain_aspect_ratio:
        return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Compute aspect-preserving scale factor
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_scaled = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    # Pad evenly to target dimensions
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left

    # Border replication prevents artificial hard black frames from distorting dark channel & contrast
    padded = cv2.copyMakeBorder(
        resized_scaled,
        pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_REFLECT_101
    )
    return padded


def apply_edge_preserving_denoise(
    image_rgb: np.ndarray,
    filter_type: str = "bilateral",
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0
) -> np.ndarray:
    """
    Applies edge-preserving noise reduction.

    Why bilateral filtering instead of Gaussian blur?
    - Gaussian blur treats all pixels identically in space, which smooths out sharp edges.
    - Bilateral filter weights neighbors by BOTH geometric closeness (space) AND photometric similarity (color).
      This removes high-frequency camera noise while keeping scene object edges intact,
      which is critical because haze detection relies on measuring the true sharpness of scene edges.

    Args:
        image_rgb: Input RGB image (uint8)
        filter_type: 'bilateral' or 'gaussian' or 'none'
        d: Diameter of each pixel neighborhood
        sigma_color: Filter sigma in color space
        sigma_space: Filter sigma in coordinate space

    Returns:
        np.ndarray: Denoised RGB image (uint8)
    """
    if filter_type == "none":
        return image_rgb

    if filter_type == "bilateral":
        # Bilateral filter operates on 8-bit or floating point
        return cv2.bilateralFilter(image_rgb, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    elif filter_type == "gaussian":
        return cv2.GaussianBlur(image_rgb, (5, 5), sigmaX=1.0)

    else:
        raise ValueError(f"Unknown filter_type '{filter_type}'. Expected 'bilateral', 'gaussian', or 'none'.")


def preprocess_image(
    image_source: Union[str, Path, np.ndarray, bytes],
    target_size: Tuple[int, int] = (512, 512),
    denoise: bool = True,
    maintain_aspect_ratio: bool = True,
    strict_health_check: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Complete end-to-end preprocessing stage:
    1. Loads source into validated RGB uint8 format.
    2. Runs quality/health sanity diagnostic.
    3. Resizes standardizing resolution to target_size.
    4. Applies bilateral edge-preserving smoothing.

    Args:
        image_source: Path, bytes, or numpy array.
        target_size: (width, height) resolution tuple.
        denoise: Whether to apply bilateral filtering.
        maintain_aspect_ratio: Whether to preserve aspect ratio with edge-reflected padding.
        strict_health_check: If True, raises ImageQualityError on unhealthy images.

    Returns:
        Tuple[np.ndarray, dict]: (Preprocessed RGB image [512, 512, 3], diagnostic_report)
    """
    # 1. Load & validate basic type and channels
    raw_rgb = load_and_validate_image(image_source)

    # 2. Run diagnostic health inspection
    health = check_image_health(raw_rgb)
    if strict_health_check and not health["is_healthy"]:
        raise ImageQualityError(f"Image health check failed: {'; '.join(health['issues'])}")

    # 3. Standardize dimensions
    resized_rgb = resize_image(raw_rgb, target_size=target_size, maintain_aspect_ratio=maintain_aspect_ratio)

    # 4. Suppress sensor noise while preserving structural edges
    if denoise:
        processed_rgb = apply_edge_preserving_denoise(resized_rgb, filter_type="bilateral")
    else:
        processed_rgb = resized_rgb

    report = {
        "original_shape": raw_rgb.shape,
        "processed_shape": processed_rgb.shape,
        "health": health,
        "denoise_applied": denoise
    }

    return processed_rgb, report

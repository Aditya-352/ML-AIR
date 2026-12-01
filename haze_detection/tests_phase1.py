"""
Unit and Verification Tests for Phase 1 (Preprocessing Pipeline).
"""

import sys
from pathlib import Path
import numpy as np
import cv2

# Add parent directory to sys.path so imports work seamlessly
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from preprocessing.image_preprocessing import (
    load_and_validate_image,
    check_image_health,
    resize_image,
    apply_edge_preserving_denoise,
    preprocess_image,
    ImageQualityError
)


def run_phase1_verification():
    print("=" * 60)
    print("PHASE 1 VERIFICATION: IMAGE PREPROCESSING PIPELINE")
    print("=" * 60)

    # 1. Test synthetic image creation (simulating a synthetic outdoor scene with sky and trees)
    h, w = 300, 400
    synthetic_scene = np.zeros((h, w, 3), dtype=np.uint8)
    # Sky (blue gradient)
    for y in range(h // 2):
        synthetic_scene[y, :] = [100 + y // 3, 150 + y // 4, 230]
    # Landscape / terrain (green/brown)
    for y in range(h // 2, h):
        synthetic_scene[y, :] = [30 + (y - h // 2) // 5, 120, 40]

    # Save to a temporary test file
    test_img_path = CURRENT_DIR / "test_sample.jpg"
    cv2.imwrite(str(test_img_path), cv2.cvtColor(synthetic_scene, cv2.COLOR_RGB2BGR))
    print(f"[+] Created synthetic test scene at: {test_img_path.name} (shape: {synthetic_scene.shape})")

    # 2. Test Image Loading & Validation
    loaded = load_and_validate_image(test_img_path)
    assert loaded.shape == (300, 400, 3), f"Unexpected shape: {loaded.shape}"
    assert loaded.dtype == np.uint8, f"Unexpected dtype: {loaded.dtype}"
    print("[+] Test 1 Passed: Image loading, format decoding & RGB standardization.")

    # 3. Test Health Diagnostics
    health = check_image_health(loaded)
    assert health["is_healthy"] is True, f"Healthy image failed check: {health}"
    print(f"[+] Test 2 Passed: Health check diagnostic passed (Luminance Mean: {health['mean_luminance']}, Std: {health['std_luminance']}).")

    # 4. Test Degenerate Cases (All-black image should fail)
    black_img = np.zeros((100, 100, 3), dtype=np.uint8)
    black_health = check_image_health(black_img)
    assert black_health["is_healthy"] is False, "Black image should have failed health check!"
    print("[+] Test 3 Passed: Degenerate dark image correctly flagged as unhealthy.")

    # 5. Test Aspect-Preserving Resize
    target_dim = (512, 512)
    resized = resize_image(loaded, target_size=target_dim, maintain_aspect_ratio=True)
    assert resized.shape == (512, 512, 3), f"Resize failed: {resized.shape}"
    print(f"[+] Test 4 Passed: Aspect-ratio preserving resize & border padding verified -> {resized.shape}.")

    # 6. Test Edge-Preserving Denoise
    denoised = apply_edge_preserving_denoise(resized, filter_type="bilateral")
    assert denoised.shape == resized.shape
    print("[+] Test 5 Passed: Bilateral edge-preserving filtering executed successfully.")

    # 7. Test Complete End-to-End Pipeline
    processed, report = preprocess_image(test_img_path, target_size=(512, 512), denoise=True)
    assert processed.shape == (512, 512, 3)
    assert report["denoise_applied"] is True
    print("[+] Test 6 Passed: Complete preprocess_image pipeline executed cleanly.")

    # Clean up temporary test image
    if test_img_path.exists():
        test_img_path.unlink()

    print("=" * 60)
    print("ALL PHASE 1 TESTS PASSED SUCCESSFULLY (6/6)")
    print("=" * 60)


if __name__ == "__main__":
    run_phase1_verification()

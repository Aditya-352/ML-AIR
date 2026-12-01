"""
Unit and Verification Tests for Phase 2 (Mathematical Feature Extractors).
"""

import sys
from pathlib import Path
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from features.feature_extraction import extract_all_features, FEATURE_NAMES


def run_phase2_verification():
    print("=" * 60)
    print("PHASE 2 VERIFICATION: MATHEMATICAL FEATURE EXTRACTORS")
    print("=" * 60)

    # Create two test images: one simulating clear vibrant outdoor scene, one hazy
    np.random.seed(42)
    h, w = 256, 256

    # 1. Clear scene: High saturation, sharp edges, dark shadows
    clear_img = np.zeros((h, w, 3), dtype=np.uint8)
    clear_img[:h//2, :, 0] = 50   # Blue sky (low R)
    clear_img[:h//2, :, 1] = 130  # Blue sky (med G)
    clear_img[:h//2, :, 2] = 230  # Blue sky (high B)
    # Ground with shadows and foliage
    clear_img[h//2:, :, 0] = np.random.randint(10, 60, (h//2, w), dtype=np.uint8)   # Low R
    clear_img[h//2:, :, 1] = np.random.randint(90, 180, (h//2, w), dtype=np.uint8)  # High G
    clear_img[h//2:, :, 2] = np.random.randint(20, 70, (h//2, w), dtype=np.uint8)   # Low B

    # 2. Hazy scene: Koschmieder scattering applied (washed out, low contrast, high dark channel)
    # I = J * t + A * (1 - t)
    t = 0.25 # heavy haze transmission
    A = np.array([210, 215, 220], dtype=np.float32)
    hazy_img = (clear_img.astype(np.float32) * t + A * (1.0 - t)).clip(0, 255).astype(np.uint8)

    # Extract features for both
    res_clear = extract_all_features(clear_img)
    res_hazy = extract_all_features(hazy_img)

    f_clear = res_clear["features_dict"]
    f_hazy = res_hazy["features_dict"]

    print("\nFeature Comparison (Clear vs Hazy Scene):")
    print(f"1. Dark Channel Mean:   Clear={f_clear['dark_channel_mean']:.4f} | Hazy={f_hazy['dark_channel_mean']:.4f}")
    assert f_hazy['dark_channel_mean'] > f_clear['dark_channel_mean'], "Hazy dark channel should be higher than clear!"

    print(f"2. RMS Contrast:         Clear={f_clear['rms_contrast']:.4f} | Hazy={f_hazy['rms_contrast']:.4f}")
    assert f_hazy['rms_contrast'] < f_clear['rms_contrast'], "Hazy contrast should be lower than clear!"

    print(f"3. Saturation Mean:      Clear={f_clear['saturation_mean']:.4f} | Hazy={f_hazy['saturation_mean']:.4f}")
    assert f_hazy['saturation_mean'] < f_clear['saturation_mean'], "Hazy saturation should be lower than clear!"

    print(f"4. Shannon Entropy:      Clear={f_clear['entropy_global']:.4f} | Hazy={f_hazy['entropy_global']:.4f}")

    print(f"5. Calibrated Haze Index: Clear={res_clear['haze_index']} | Hazy={res_hazy['haze_index']}")
    assert res_hazy['haze_index'] > res_clear['haze_index'], "Haze Index must be significantly higher for hazy image!"

    assert len(res_clear["feature_vector"]) == len(FEATURE_NAMES), "Feature vector length mismatch!"
    print(f"\n[+] Total features extracted per image: {len(FEATURE_NAMES)}")
    print("=" * 60)
    print("ALL PHASE 2 TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_phase2_verification()

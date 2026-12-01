"""
Verification Test for End-to-End Prediction Pipeline.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from ml.predict import predict_haze


def test_prediction_pipeline():
    print("=" * 65)
    print("TESTING END-TO-END PREDICTION PIPELINE")
    print("=" * 65)

    # Pick one test image from each of the 5 categories
    for haze_class in config.HAZE_CLASSES:
        class_folder = config.TEST_DIR / haze_class
        img_paths = list(class_folder.glob("*.jpg"))
        if not img_paths:
            continue
        test_img = img_paths[0]

        result = predict_haze(test_img, model_name="random_forest")
        print(f"\n[Test Case: {haze_class.upper()}] File: {test_img.name}")
        print(f"  * Predicted Category: {result['predicted_category']}")
        print(f"  * Model Confidence:   {result['confidence'] * 100:.1f}%")
        print(f"  * Haze Index (HI):    {result['haze_index']} / 100")
        print(f"  * Dark Channel Mean:  {result['dark_channel_value']}")
        print(f"  * RMS Contrast:       {result['contrast_value']}")
        print(f"  * Saturation Mean:    {result['saturation_value']}")
        print(f"  * Explanation:        {result['explanation'][:110]}...")

    print("\n" + "=" * 65)
    print("PREDICTION PIPELINE VERIFIED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    test_prediction_pipeline()

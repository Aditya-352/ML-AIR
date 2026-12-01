"""
Helper Utilities for Dataset Loading, Caching, and Metric Conversions.
"""

from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import os
import glob
import pandas as pd
import numpy as np
import cv2

from preprocessing.image_preprocessing import preprocess_image
from features.feature_extraction import extract_all_features, FEATURE_NAMES, features_to_dataframe
import config


def get_dataset_image_paths(split: str = "train") -> List[Tuple[Path, int, str]]:
    """
    Scans the dataset directory for images organized by class subfolders:
    dataset/<split>/<class_name>/*.jpg

    Returns:
        List of tuples: (image_path, class_idx, class_name)
    """
    split_dir = config.DATASET_DIR / split
    image_entries = []

    for class_idx, class_name in enumerate(config.HAZE_CLASSES):
        class_folder = split_dir / class_name
        if not class_folder.exists():
            continue
        # Support common image formats
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            for img_path in class_folder.glob(ext):
                image_entries.append((img_path, class_idx, class_name))

    return image_entries


def extract_features_from_dataset(
    split: str = "train",
    cache_csv: Optional[Path] = None,
    force_recompute: bool = False
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """
    Extracts 20-dimensional mathematical feature vectors across all images in a dataset split.
    Optionally caches the extracted tabular data to CSV for rapid experimentation.

    Args:
        split: 'train' or 'test'
        cache_csv: Path to save/load CSV cache
        force_recompute: If True, ignores cached CSV

    Returns:
        Tuple[pd.DataFrame, np.ndarray, List[str]]: (X_df, y_array, file_paths)
    """
    if cache_csv is None:
        cache_csv = config.DATASET_DIR / f"{split}_features.csv"

    if cache_csv.exists() and not force_recompute:
        print(f"[+] Loading cached features from: {cache_csv.name}")
        df = pd.read_csv(cache_csv)
        feature_cols = [c for c in FEATURE_NAMES if c in df.columns]
        X = df[feature_cols]
        y = df["label"].to_numpy(dtype=int)
        paths = df["file_path"].tolist() if "file_path" in df.columns else []
        return X, y, paths

    entries = get_dataset_image_paths(split=split)
    if not entries:
        raise FileNotFoundError(f"No images found in {config.DATASET_DIR / split}. Please populate dataset first.")

    print(f"[*] Extracting mathematical features for '{split}' dataset split ({len(entries)} images)...", flush=True)
    rows = []
    labels = []
    paths = []

    for idx, (img_path, class_idx, class_name) in enumerate(entries, 1):
        try:
            # Preprocess image
            processed_rgb, _ = preprocess_image(
                img_path,
                target_size=config.IMAGE_TARGET_SIZE,
                denoise=True
            )
            # Extract features
            res = extract_all_features(processed_rgb)
            row = res["features_dict"]
            row["label"] = class_idx
            row["class_name"] = class_name
            row["haze_index"] = res["haze_index"]
            row["file_path"] = str(img_path)

            rows.append(row)
            labels.append(class_idx)
            paths.append(str(img_path))

            if idx % 25 == 0 or idx == len(entries):
                print(f"    -> Processed {idx}/{len(entries)} images ({idx*100//len(entries)}%)", flush=True)
        except Exception as e:
            print(f"[!] Warning: Failed processing {img_path.name}: {e}", flush=True)

    df = pd.DataFrame(rows)
    # Ensure cache directory exists and save
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    print(f"[+] Saved {len(df)} samples with {len(FEATURE_NAMES)} features to {cache_csv.name}")

    X = df[FEATURE_NAMES]
    y = np.array(labels, dtype=int)
    return X, y, paths

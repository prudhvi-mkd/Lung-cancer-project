"""
data_loader.py
==============
Dataset loading pipeline for the LIDC-IDRI Kaggle preprocessed slices.

Responsibilities:
  - Walk the LIDC-IDRI-slices directory tree
  - Extract the MIDDLE slice from each nodule's "images/" folder
  - Assign binary malignancy label (0 = Benign, 1 = Malignant) using:
      1. metadata.csv  (preferred, if it exists)
      2. Numeric suffix in the nodule folder name (fallback)
  - Return NumPy arrays ready for sklearn train/val/test splitting

Dataset: LIDC-IDRI (Kaggle preprocessed slices)
"""

import os
import re
import numpy as np
import pandas as pd
from PIL import Image
from typing import Tuple, List, Optional

from src.utils.config import (
    DATASET_ROOT,
    METADATA_CSV,
    IMAGE_SIZE,
    BENIGN_MAX,
    MALIGNANT_MIN,
    RANDOM_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Label helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rating_to_label(rating: int) -> Optional[int]:
    """
    Convert an integer LIDC malignancy rating (1–5) to a binary label.

    Returns
    -------
    0  → Benign  (rating 1, 2, 3)
    1  → Malignant (rating 4, 5)
    None → Ambiguous / missing (rating 0, or unexpected value)
    """
    if 1 <= rating <= BENIGN_MAX:
        return 0
    elif MALIGNANT_MIN <= rating <= 5:
        return 1
    return None   # skip ambiguous samples


def _label_from_folder_name(nodule_folder: str) -> Optional[int]:
    """
    Extract a malignancy rating from the nodule folder name.

    Naming conventions handled:
      • "nodule-3"          → rating 3
      • "nodule_mal_4"      → rating 4
      • "N0003_mal3"        → rating 3
      • Any trailing digit  → last digit treated as rating

    Returns binary label or None if unparseable.
    """
    # Priority: look for "_mal" keyword
    mal_match = re.search(r"mal[_\-\s]*(\d)", nodule_folder, re.IGNORECASE)
    if mal_match:
        return _rating_to_label(int(mal_match.group(1)))

    # Fall back: last integer found in the folder name
    digits = re.findall(r"\d+", nodule_folder)
    if digits:
        # Use the trailing number; map 4,5 → malignant, 0-3 → benign
        rating = int(digits[-1])
        if rating > 5:
            # Might be an index; not meaningful as a rating — skip
            return None
        return _rating_to_label(rating)

    return None


def _load_metadata_csv(csv_path: str) -> Optional[pd.DataFrame]:
    """
    Attempt to load an optional metadata CSV.

    Expected columns (case-insensitive): patient_id, nodule_id, malignancy

    Returns
    -------
    DataFrame with columns [patient_id, nodule_id, malignancy] or None.
    """
    if not os.path.isfile(csv_path):
        log.info("No metadata CSV found at '%s'. Using folder-name label strategy.", csv_path)
        return None

    try:
        df = pd.read_csv(csv_path)
        df.columns = [c.lower().strip() for c in df.columns]
        required = {"patient_id", "nodule_id", "malignancy"}
        if not required.issubset(df.columns):
            log.warning("CSV missing required columns %s. Falling back to folder names.", required)
            return None
        log.info("Loaded metadata CSV: %d rows from '%s'", len(df), csv_path)
        return df
    except Exception as exc:
        log.warning("Failed to read CSV '%s': %s. Falling back to folder names.", csv_path, exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Image loading helper
# ─────────────────────────────────────────────────────────────────────────────

def _get_middle_slice_path(images_dir: str) -> Optional[str]:
    """
    Return the path of the middle slice image from a nodule images folder.

    Slices are expected to be named slice-0.png, slice-1.png, etc.
    The function sorts them naturally and picks the middle one.

    Returns
    -------
    Absolute path string or None if the folder is empty.
    """
    try:
        files = sorted(
            [f for f in os.listdir(images_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))],
            key=lambda x: int(re.search(r"\d+", x).group()) if re.search(r"\d+", x) else 0,
        )
        if not files:
            return None
        return os.path.join(images_dir, files[len(files) // 2])   # middle slice
    except Exception as exc:
        log.debug("Could not list '%s': %s", images_dir, exc)
        return None


def load_image(path: str) -> np.ndarray:
    """
    Load a single LIDC CT slice image.

    Steps:
      1. Open with PIL
      2. Convert to RGB (grayscale PNG → 3-channel)
      3. Resize to IMAGE_SIZE (224 × 224)
      4. Normalise to [0, 1]

    Returns
    -------
    np.ndarray of shape (224, 224, 3), dtype float32.
    """
    img = Image.open(path).convert("RGB")
    img = img.resize(IMAGE_SIZE, Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# Main dataset builder
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset(
    dataset_root: str = DATASET_ROOT,
    metadata_csv: str = METADATA_CSV,
) -> Tuple[List[str], List[int]]:
    """
    Walk the LIDC-IDRI-slices tree and build a labelled dataset.

    For each patient → each nodule, we:
      1. Find the 'images/' subfolder
      2. Extract the middle CT slice path
      3. Assign a binary label (Benign=0 / Malignant=1)

    Labels are resolved via:
      A. metadata.csv (if available and correctly formatted)
      B. Numeric suffix of the nodule folder name (fallback)

    Parameters
    ----------
    dataset_root : Path to the LIDC-IDRI-slices directory.
    metadata_csv : Path to an optional labels CSV.

    Returns
    -------
    image_paths : List[str]  — absolute paths to middle slices
    labels      : List[int]  — binary labels (0 or 1)
    """
    log.info("Building dataset from: %s", dataset_root)

    # ── Optional CSV lookup ────────────────────────────────────────────────
    meta_df = _load_metadata_csv(metadata_csv)

    def _lookup_csv_label(patient_id: str, nodule_id: str) -> Optional[int]:
        if meta_df is None:
            return None
        rows = meta_df[
            (meta_df["patient_id"].astype(str) == patient_id) &
            (meta_df["nodule_id"].astype(str)  == nodule_id)
        ]
        if rows.empty:
            return None
        rating = int(rows.iloc[0]["malignancy"])
        return _rating_to_label(rating)

    # ── Walk directory tree ────────────────────────────────────────────────
    image_paths: List[str] = []
    labels:      List[int] = []

    skipped_no_images = 0
    skipped_no_label  = 0
    total_nodules     = 0

    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(
            f"Dataset root not found: {dataset_root}\n"
            "Please verify the path in src/utils/config.py → DATASET_ROOT"
        )

    for patient_folder in sorted(os.listdir(dataset_root)):
        patient_path = os.path.join(dataset_root, patient_folder)
        if not os.path.isdir(patient_path):
            continue   # skip files at root level (e.g. lidc_structure.txt)

        for nodule_folder in sorted(os.listdir(patient_path)):
            nodule_path = os.path.join(patient_path, nodule_folder)
            if not os.path.isdir(nodule_path):
                continue

            total_nodules += 1
            images_dir = os.path.join(nodule_path, "images")

            # ── 1. Get middle slice ────────────────────────────────────────
            slice_path = _get_middle_slice_path(images_dir)
            if slice_path is None:
                log.debug("Skipping %s/%s — no images found.", patient_folder, nodule_folder)
                skipped_no_images += 1
                continue

            # ── 2. Get label ───────────────────────────────────────────────
            # Try CSV first, then folder name
            label = _lookup_csv_label(patient_folder, nodule_folder)
            if label is None:
                label = _label_from_folder_name(nodule_folder)

            if label is None:
                log.debug("Skipping %s/%s — could not determine label.", patient_folder, nodule_folder)
                skipped_no_label += 1
                continue

            image_paths.append(slice_path)
            labels.append(label)

    # ── Summary ───────────────────────────────────────────────────────────
    benign    = labels.count(0)
    malignant = labels.count(1)

    log.info(
        "Dataset built: %d samples total  |  Benign=%d  Malignant=%d",
        len(image_paths), benign, malignant,
    )
    log.info(
        "Skipped — no images: %d  |  no label: %d  |  (out of %d nodules)",
        skipped_no_images, skipped_no_label, total_nodules,
    )

    if len(image_paths) == 0:
        raise RuntimeError(
            "No samples were loaded! Check DATASET_ROOT and folder naming conventions."
        )

    return image_paths, labels


def get_dataset_splits(
    image_paths: List[str],
    labels:      List[int],
) -> Tuple:
    """
    Perform a stratified 70 / 15 / 15 train-val-test split.

    Returns
    -------
    (X_train, X_val, X_test, y_train, y_val, y_test)
    Each X_* is a list of image paths; each y_* is a list of int labels.
    """
    from sklearn.model_selection import train_test_split

    # First split: train (70%) vs temp (30%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, labels,
        test_size=(1.0 - TRAIN_RATIO),
        stratify=labels,
        random_state=RANDOM_SEED,
    )

    # Second split: val (50% of temp = 15%) vs test (50% of temp = 15%)
    val_ratio_adjusted = VAL_RATIO / (1.0 - TRAIN_RATIO)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1.0 - val_ratio_adjusted),
        stratify=y_temp,
        random_state=RANDOM_SEED,
    )

    log.info(
        "Splits -> Train: %d | Val: %d | Test: %d",
        len(X_train), len(X_val), len(X_test),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

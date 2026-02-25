"""
config.py
=========
Central configuration file for the XAI-Enabled CNN Lung Nodule Diagnosis project.
All hyper-parameters and paths are defined here for easy modification.

Author : Final Year B.E. Computer Science Project
Dataset: LIDC-IDRI (Kaggle preprocessed version)
"""

import os

# ── Force TF 2.16+ to use the legacy tf.keras API (via tf-keras package) ──────
# Must be set BEFORE any tensorflow import anywhere in the project.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────

# Root of the dataset (Kaggle preprocessed LIDC-IDRI slices)
DATASET_ROOT = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "Lung cancer project",
    "LIDC-IDRI-slices",
)

# Optional: path to a CSV metadata file that contains malignancy labels.
# The CSV must have columns: 'patient_id', 'nodule_id', 'malignancy'
# If this file does NOT exist, labels will be inferred from the folder name.
METADATA_CSV = os.path.join(
    os.path.dirname(DATASET_ROOT), "metadata.csv"
)

# Output directory for plots, reports, and Grad-CAM images
PROJECT_ROOT = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "Lung cancer project",
    "xai-lung-nodule-diagnosis",
)

OUTPUTS_DIR  = os.path.join(PROJECT_ROOT, "outputs")
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models")

# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_SIZE   = (224, 224)      # ResNet50 default input resolution
IMAGE_SHAPE  = (224, 224, 3)   # H × W × C
NUM_CLASSES  = 1               # Binary classification → single sigmoid output

# ─────────────────────────────────────────────────────────────────────────────
# LABEL THRESHOLDS (LIDC-IDRI Malignancy scale: 1–5)
# ─────────────────────────────────────────────────────────────────────────────
BENIGN_MAX    = 3   # Ratings 1, 2, 3 → Benign  (label = 0)
MALIGNANT_MIN = 4   # Ratings 4, 5    → Malignant (label = 1)
CLASS_NAMES   = ["BENIGN", "MALIGNANT"]

# ─────────────────────────────────────────────────────────────────────────────
# DATASET SPLIT RATIOS
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING HYPER-PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
BATCH_SIZE      = 16       # Keeps RAM usage under 8 GB
EPOCHS          = 25       # With EarlyStopping this is a max ceiling
LEARNING_RATE   = 1e-4     # Adam default; reduced via ReduceLROnPlateau
DROPOUT_RATE    = 0.5
DENSE_UNITS     = 256

# Grad-CAM target layer (last convolutional block of ResNet50)
GRADCAM_LAYER   = "conv5_block3_out"

# ─────────────────────────────────────────────────────────────────────────────
# SAVED MODEL FILE
# ─────────────────────────────────────────────────────────────────────────────
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "best_model.h5")

# ─────────────────────────────────────────────────────────────────────────────
# DATA AUGMENTATION PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
AUGMENTATION_CONFIG = {
    "rotation_range"      : 15,
    "horizontal_flip"     : True,
    "zoom_range"          : 0.15,
    "width_shift_range"   : 0.05,
    "height_shift_range"  : 0.05,
    "fill_mode"           : "nearest",
    "rescale"             : 1.0 / 255.0,  # Normalise to [0, 1]
}

# Validation / test generators use ONLY rescaling (no augmentation)
EVAL_AUGMENTATION_CONFIG = {
    "rescale": 1.0 / 255.0,
}

"""
train.py
========
Main training script for the XAI-Enabled CNN Lung Nodule Classifier.

What this script does:
  1. Load and split the LIDC-IDRI dataset (70/15/15)
  2. Create augmented/non-augmented Keras Sequence generators
  3. Build the ResNet50 transfer-learning model
  4. Train with EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
  5. Save the best model to models/best_model.h5
  6. Save training history to outputs/history.pkl

Usage:
    python src/models/train.py
    python src/models/train.py --epochs 5 --batch-size 8

Author : Final Year B.E. Computer Science Project
"""

import os
import sys
import pickle
import argparse

# ── Ensure project root on path ───────────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger,
)

from src.utils.config import (
    EPOCHS,
    BATCH_SIZE,
    MODELS_DIR,
    OUTPUTS_DIR,
    MODEL_SAVE_PATH,
)
from src.utils.logger import get_logger
from src.preprocessing.data_loader import build_dataset, get_dataset_splits
from src.preprocessing.augmentation import (
    get_train_generator,
    get_val_generator,
)
from src.models.resnet_model import build_model

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing (supports --epochs, --batch-size for smoke tests)
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train XAI Lung Nodule CNN")
    parser.add_argument("--epochs",     type=int, default=EPOCHS,      help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,  help="Batch size")
    parser.add_argument("--smoke-test", action="store_true",           help="Quick sanity check (2 epochs, 20 samples)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────

def build_callbacks(model_save_path: str, csv_log_path: str) -> list:
    """Return a list of Keras training callbacks."""
    return [
        # Save best model based on validation AUC (higher is better)
        ModelCheckpoint(
            filepath        = model_save_path,
            monitor         = "val_auc",
            save_best_only  = True,
            mode            = "max",
            verbose         = 1,
        ),

        # Stop training early if val_loss stagnates for 7 epochs
        EarlyStopping(
            monitor   = "val_loss",
            patience  = 7,
            restore_best_weights = True,
            verbose   = 1,
        ),

        # Halve the learning rate if val_loss plateaus for 4 epochs
        ReduceLROnPlateau(
            monitor   = "val_loss",
            factor    = 0.5,
            patience  = 4,
            min_lr    = 1e-7,
            verbose   = 1,
        ),

        # Log per-epoch metrics to a CSV for later plotting
        CSVLogger(csv_log_path, append=False),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Create necessary output directories
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    log.info("=" * 60)
    log.info(" XAI-Enabled CNN Lung Nodule Diagnosis — Training")
    log.info("=" * 60)
    log.info("TensorFlow version: %s", tf.__version__)
    log.info("GPUs available    : %s", tf.config.list_physical_devices("GPU") or "None (CPU mode)")

    # ── Limit GPU memory growth (prevents OOM on 8 GB systems) ───────────
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    # ─── 1. Load dataset ──────────────────────────────────────────────────
    log.info("[Step 1/4] Loading LIDC-IDRI dataset …")
    image_paths, labels = build_dataset()

    if args.smoke_test:
        log.info("SMOKE TEST MODE: Using only first 40 samples, 2 epochs.")
        image_paths = image_paths[:40]
        labels      = labels[:40]
        args.epochs = 2

    # ─── 2. Split ─────────────────────────────────────────────────────────
    log.info("[Step 2/4] Splitting dataset: 70 / 15 / 15 ...")
    X_train, X_val, X_test, y_train, y_val, y_test = get_dataset_splits(image_paths, labels)

    # Save test split paths/labels for the evaluation script
    with open(os.path.join(OUTPUTS_DIR, "test_split.pkl"), "wb") as f:
        pickle.dump({"X_test": X_test, "y_test": y_test}, f)

    # ─── 3. Create generators ──────────────────────────────────────────────
    log.info("[Step 3/4] Creating data generators ...")
    train_gen = get_train_generator(X_train, y_train)
    val_gen   = get_val_generator(X_val, y_val)

    # Compute class weights to handle imbalanced labels
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np
    class_weights_arr = compute_class_weight(
        class_weight = "balanced",
        classes      = np.unique(y_train),
        y            = y_train,
    )
    class_weights = {i: w for i, w in enumerate(class_weights_arr)}
    log.info("Class weights: %s", class_weights)

    # ─── 4. Build & train model ───────────────────────────────────────────
    log.info("[Step 4/4] Building model and starting training ...")
    model = build_model()
    model.summary()  # Print directly to stdout to avoid logging encoding issues on Windows

    csv_log_path = os.path.join(OUTPUTS_DIR, "training_log.csv")
    callbacks    = build_callbacks(MODEL_SAVE_PATH, csv_log_path)

    history = model.fit(
        train_gen,
        validation_data  = val_gen,
        epochs           = args.epochs,
        callbacks        = callbacks,
        class_weight     = class_weights,
    )

    # ── Save training history for plotting ────────────────────────────────
    history_path = os.path.join(OUTPUTS_DIR, "history.pkl")
    with open(history_path, "wb") as f:
        pickle.dump(history.history, f)
    log.info("Training history saved to %s", history_path)

    log.info("=" * 60)
    log.info("Training complete!  Best model saved to: %s", MODEL_SAVE_PATH)
    log.info("=" * 60)

    return history


if __name__ == "__main__":
    main()

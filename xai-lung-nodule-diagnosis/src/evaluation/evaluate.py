"""
evaluate.py
===========
Post-training evaluation script that generates:
  - Confusion matrix          → outputs/confusion_matrix.png
  - ROC curve                 → outputs/roc_curve.png
  - Accuracy & Loss curves    → outputs/accuracy_loss_curves.png
  - Classification report     → outputs/classification_report.txt
  - Sample Grad-CAM images    → outputs/gradcam_*.png

Loads the best model (models/best_model.h5) and test split
(outputs/test_split.pkl) created by train.py.

Usage:
    python src/evaluation/evaluate.py

Author : Final Year B.E. Computer Science Project
"""

import os
import sys
import pickle
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — safe for Windows without display
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    roc_curve, auc,
    classification_report,
    f1_score,
)

from src.utils.config import (
    MODEL_SAVE_PATH,
    OUTPUTS_DIR,
    CLASS_NAMES,
)
from src.utils.logger import get_logger
from src.preprocessing.augmentation import get_test_generator
from src.explainability.gradcam import generate_gradcam_for_sample

log = get_logger(__name__)

# Matplotlib style — academic publication look
plt.rcParams.update({
    "figure.dpi"       : 150,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "font.family"      : "DejaVu Sans",
})


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: str):
    """Plot and save a seaborn confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot      = True,
        fmt        = "d",
        cmap       = "Blues",
        xticklabels = CLASS_NAMES,
        yticklabels = CLASS_NAMES,
        linewidths = 0.5,
        ax         = ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label",      fontsize=11)
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    log.info("Confusion matrix saved: %s", save_path)


def plot_roc_curve(y_true: np.ndarray, y_probs: np.ndarray, save_path: str):
    """Plot and save the ROC curve with AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}", color="steelblue")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title("ROC Curve",            fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    log.info("ROC curve saved (AUC=%.4f): %s", roc_auc, save_path)
    return roc_auc


def plot_accuracy_loss(history: dict, save_path: str):
    """Plot training & validation accuracy and loss on two sub-plots."""
    epochs = range(1, len(history["accuracy"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # ── Accuracy ──────────────────────────────────────────────────────────
    ax1.plot(epochs, history["accuracy"],     "b-o", markersize=3, label="Train Accuracy")
    ax1.plot(epochs, history["val_accuracy"], "r-o", markersize=3, label="Val Accuracy")
    ax1.set_title("Model Accuracy",   fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    # ── Loss ─────────────────────────────────────────────────────────────
    ax2.plot(epochs, history["loss"],     "b-o", markersize=3, label="Train Loss")
    ax2.plot(epochs, history["val_loss"], "r-o", markersize=3, label="Val Loss")
    ax2.set_title("Model Loss",   fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Binary Cross-Entropy")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    log.info("Accuracy/Loss curves saved: %s", save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation routine
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    log.info("=" * 60)
    log.info(" XAI-Enabled CNN Lung Nodule Diagnosis — Evaluation")
    log.info("=" * 60)

    # ── 1. Load model ─────────────────────────────────────────────────────
    if not os.path.isfile(MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_SAVE_PATH}'. "
            "Please run src/models/train.py first."
        )
    log.info("Loading model from: %s", MODEL_SAVE_PATH)
    model = tf.keras.models.load_model(MODEL_SAVE_PATH)

    # ── 2. Load test split ────────────────────────────────────────────────
    test_split_path = os.path.join(OUTPUTS_DIR, "test_split.pkl")
    if not os.path.isfile(test_split_path):
        raise FileNotFoundError(
            f"Test split not found at '{test_split_path}'. "
            "Please run src/models/train.py first."
        )
    with open(test_split_path, "rb") as f:
        split = pickle.load(f)
    X_test, y_test = split["X_test"], split["y_test"]
    log.info("Test set size: %d samples", len(X_test))

    # ── 3. Run inference ──────────────────────────────────────────────────
    log.info("Running inference on test set …")
    test_gen = get_test_generator(X_test, y_test)
    y_probs  = model.predict(test_gen, verbose=1).flatten()
    y_pred   = (y_probs >= 0.5).astype(int)
    y_true   = np.array(y_test)

    # ── 4. Metrics ────────────────────────────────────────────────────────
    f1  = f1_score(y_true, y_pred, zero_division=0)
    log.info("F1-Score on test set: %.4f", f1)

    report = classification_report(
        y_true, y_pred,
        target_names = CLASS_NAMES,
        zero_division = 0,
    )
    print("\nClassification Report:\n", report)

    # Save text report
    report_path = os.path.join(OUTPUTS_DIR, "classification_report.txt")
    with open(report_path, "w") as fp:
        fp.write("XAI-Enabled CNN Lung Nodule Classification — Test Report\n")
        fp.write("=" * 55 + "\n\n")
        fp.write(report)
    log.info("Classification report saved: %s", report_path)

    # ── 5. Plots ──────────────────────────────────────────────────────────
    plot_confusion_matrix(
        y_true, y_pred,
        save_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png"),
    )
    roc_auc = plot_roc_curve(
        y_true, y_probs,
        save_path = os.path.join(OUTPUTS_DIR, "roc_curve.png"),
    )

    # ── 6. Training curves (if history available) ─────────────────────────
    history_path = os.path.join(OUTPUTS_DIR, "history.pkl")
    if os.path.isfile(history_path):
        with open(history_path, "rb") as f:
            history = pickle.load(f)
        plot_accuracy_loss(
            history,
            save_path = os.path.join(OUTPUTS_DIR, "accuracy_loss_curves.png"),
        )
    else:
        log.warning("history.pkl not found — skipping accuracy/loss plots.")

    # ── 7. Grad-CAM samples (3 benign + 3 malignant) ──────────────────────
    log.info("Generating sample Grad-CAM explanations …")
    benign_indices    = [i for i, l in enumerate(y_test) if l == 0][:3]
    malignant_indices = [i for i, l in enumerate(y_test) if l == 1][:3]
    sample_indices    = benign_indices + malignant_indices

    for idx in sample_indices:
        try:
            generate_gradcam_for_sample(
                model      = model,
                image_path = X_test[idx],
                label      = y_test[idx],
                save_dir   = OUTPUTS_DIR,
            )
        except Exception as exc:
            log.warning("Grad-CAM failed for sample %d: %s", idx, exc)

    log.info("=" * 60)
    log.info("Evaluation complete.  ROC-AUC = %.4f | F1 = %.4f", roc_auc, f1)
    log.info("All outputs saved in: %s", OUTPUTS_DIR)
    log.info("=" * 60)


if __name__ == "__main__":
    main()

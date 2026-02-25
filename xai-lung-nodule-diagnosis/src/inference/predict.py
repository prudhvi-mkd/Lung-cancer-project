"""
predict.py
==========
Single-image inference pipeline for the XAI Lung Nodule Classifier.

Used by:
  - The Streamlit web application
  - Command-line standalone inference

Returns:
  - Prediction label : "BENIGN" / "MALIGNANT"
  - Confidence score : float in [0.0, 1.0]
  - Grad-CAM overlay : np.ndarray (224, 224, 3) uint8

Author : Final Year B.E. Computer Science Project
"""

import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image
from typing import Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.utils.config import IMAGE_SIZE, MODEL_SAVE_PATH, CLASS_NAMES
from src.utils.logger import get_logger
from src.explainability.gradcam import GradCAM

log = get_logger(__name__)

def load_model(model_path: str = MODEL_SAVE_PATH) -> tf.keras.Model:
    """
    Load the trained Keras model.

    Parameters
    ----------
    model_path : Path to the saved .h5 model file.

    Returns
    -------
    tf.keras.Model (compiled=False).
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"No trained model found at: {model_path}\n"
            "Please run `python src/models/train.py` first."
        )
    log.info("Loading model from: %s", model_path)
    model = tf.keras.models.load_model(model_path, compile=False)
    log.info("Model loaded.")
    return model


def preprocess_uploaded_image(pil_image: Image.Image) -> np.ndarray:
    """
    Preprocess a PIL image (from Streamlit upload) for inference.

    Steps:
      1. Convert to RGB (handles grayscale DICOM exports or L-mode PNGs)
      2. Resize to IMAGE_SIZE (224×224)
      3. Normalise to [0, 1]
      4. Add batch dimension → (1, 224, 224, 3)

    Parameters
    ----------
    pil_image : PIL.Image.Image (any mode).

    Returns
    -------
    np.ndarray of shape (1, 224, 224, 3), dtype float32.
    """
    img = pil_image.convert("RGB")
    img = img.resize(IMAGE_SIZE, Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, 224, 224, 3)


# ── Grad-CAM (cached singleton) ───────────────────────────────────────────
_gradcam_cache: dict = {}

def get_gradcam(model: tf.keras.Model) -> GradCAM:
    """Get or create a cached GradCAM instance for the given model."""
    model_id = id(model)
    if model_id not in _gradcam_cache:
        from src.explainability.gradcam import GradCAM
        _gradcam_cache[model_id] = GradCAM(model)
    return _gradcam_cache[model_id]

def predict_single(
    pil_image: Image.Image,
    model: tf.keras.Model = None,
    run_gradcam: bool = True,
) -> Tuple[str, float, np.ndarray, np.ndarray]:
    """
    Run inference on a single uploaded CT slice image.

    Parameters
    ----------
    pil_image   : PIL image uploaded by the user.
    model       : Pre-loaded Keras model.
    run_gradcam : If False, skips Grad-CAM (used for debugging recursion).

    Returns
    -------
    label, confidence, gradcam_overlay, original_rgb
    """
    if model is None:
        model = load_model()

    # 1. Preprocess
    img_tensor   = preprocess_uploaded_image(pil_image)
    original_rgb = np.uint8(img_tensor[0] * 255)

    # 2. Inference
    log.info("Running model.predict...")
    preds = model.predict(img_tensor, verbose=0)
    raw_prob = float(preds[0][0])

    if raw_prob >= 0.5:
        label, confidence = "MALIGNANT", raw_prob
    else:
        label, confidence = "BENIGN", 1.0 - raw_prob

    log.info("Prediction: %s (%.2f%%)", label, confidence * 100)

    # 3. Grad-CAM (Isolatable)
    gradcam_overlay = original_rgb
    if run_gradcam:
        log.info("Generating Grad-CAM heatmap...")
        try:
            cam = get_gradcam(model)
            gradcam_overlay, _ = cam.explain(
                image_array    = img_tensor,
                original_image = img_tensor[0],
            )
        except Exception as e:
            log.warning("Grad-CAM skipped due to error: %s", e)

    return label, confidence, gradcam_overlay, original_rgb


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point (stand-alone inference from command line)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run inference on a CT slice")
    parser.add_argument("image", type=str, help="Path to the CT slice PNG/JPG")
    args = parser.parse_args()

    img = Image.open(args.image)
    label, conf, _, _ = predict_single(img)
    print(f"\nPrediction : {label}")
    print(f"Confidence : {conf*100:.1f}%")

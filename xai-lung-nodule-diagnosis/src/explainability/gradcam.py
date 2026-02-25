"""
gradcam.py
==========
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation.

Grad-CAM produces a visual explanation of which regions of a CT slice
the neural network is focusing on during its prediction.

Algorithm:
  1. Forward pass → get feature maps from last conv layer (conv5_block3_out)
  2. Compute gradient of the predicted class score w.r.t. those feature maps
  3. Global-average-pool the gradients → importance weights per feature map
  4. Weighted sum of feature maps → raw heatmap
  5. Apply ReLU, resize to input image size, normalise to [0; 1]
  6. Overlay heatmap (jet colormap) on the original CT slice

Reference:
  Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
  via Gradient-based Localization", ICCV 2017.

Author : Final Year B.E. Computer Science Project
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image

from src.utils.config import IMAGE_SIZE, GRADCAM_LAYER, OUTPUTS_DIR
from src.utils.logger import get_logger

log = get_logger(__name__)


class GradCAM:
    """
    Grad-CAM explainer for a binary classification CNN.

    Parameters
    ----------
    model      : Trained tf.keras.Model (ResNet50-based classifier).
    layer_name : Name of the convolutional layer to visualise.
                 Default: 'conv5_block3_out' (last conv block of ResNet50).
    """

    def __init__(self, model: tf.keras.Model, layer_name: str = GRADCAM_LAYER):
        self.model      = model
        self.layer_name = layer_name

        # Build a sub-model that outputs both:
        #   • the target convolutional feature maps
        #   • the final sigmoid prediction
        grad_model_outputs = [
            model.get_layer(layer_name).output,
            model.output,
        ]
        self.grad_model = tf.keras.Model(
            inputs  = model.input,
            outputs = grad_model_outputs,
        )
        log.info("GradCAM initialised on layer: '%s'", layer_name)

    def compute_heatmap(
        self,
        image_array: np.ndarray,
        class_idx: int = 0,
        eps: float = 1e-8,
    ) -> np.ndarray:
        """
        Compute the Grad-CAM heatmap for a single image.

        Parameters
        ----------
        image_array : np.ndarray of shape (1, 224, 224, 3), dtype float32.
                      Pixel values normalised to [0, 1].
        class_idx   : Output class index (0 for binary sigmoid = malignancy prob).
        eps         : Small value to avoid division by zero.

        Returns
        -------
        heatmap : np.ndarray of shape (224, 224), values in [0, 1].
        """
        # ── Forward pass with gradient tape ───────────────────────────────
        with tf.GradientTape() as tape:
            # Cast to ensure float32
            img_tensor = tf.cast(image_array, tf.float32)
            tape.watch(img_tensor)

            # Get conv-layer activations and model predictions
            conv_outputs, predictions = self.grad_model(img_tensor)

            # For binary sigmoid: use the raw output score (not class index)
            loss = predictions[:, 0]

        # ── Compute gradients of score w.r.t. feature maps ───────────────
        grads = tape.gradient(loss, conv_outputs)  # (1, h, w, num_filters)

        # ── Pool gradients across spatial dimensions (global avg pool) ────
        # Result shape: (1, 1, 1, num_filters)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # ── Weight feature maps by their importance ───────────────────────
        conv_outputs = conv_outputs[0]       # (h, w, num_filters)
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)        # (h, w)

        # ── Apply ReLU (keep only positive activations) ───────────────────
        heatmap = tf.nn.relu(heatmap).numpy()

        # ── Normalise to [0, 1] ───────────────────────────────────────────
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + eps)

        return heatmap  # shape (h, w), values in [0, 1]

    def overlay_heatmap(
        self,
        heatmap: np.ndarray,
        original_image: np.ndarray,
        alpha: float = 0.45,
    ) -> np.ndarray:
        """
        Resize heatmap to match original image, apply jet colormap overlay.

        Parameters
        ----------
        heatmap        : np.ndarray (h, w) in [0, 1].
        original_image : np.ndarray (H, W, 3) in [0, 1] — the normalised CT slice.
        alpha          : Blending weight for the heatmap overlay.

        Returns
        -------
        overlay : np.ndarray (H, W, 3), uint8, values in [0, 255].
        """
        H, W = original_image.shape[:2]

        # Rescale heatmap to 0–255 and apply jet colormap
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_resized = cv2.resize(heatmap_uint8, (W, H))
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Convert original image to uint8
        original_uint8 = np.uint8(255 * original_image)

        # Blend original CT slice with heatmap
        overlay = cv2.addWeighted(original_uint8, 1 - alpha, heatmap_colored, alpha, 0)

        return overlay  # (H, W, 3) uint8

    def explain(
        self,
        image_array: np.ndarray,
        original_image: np.ndarray,
        save_path: str = None,
    ) -> np.ndarray:
        """
        End-to-end Grad-CAM: compute heatmap + overlay + optionally save.

        Parameters
        ----------
        image_array    : (1, 224, 224, 3) normalised tensor for model input.
        original_image : (224, 224, 3) float32 in [0, 1] — the CT slice.
        save_path      : If provided, save the overlay PNG to this path.

        Returns
        -------
        overlay : np.ndarray (224, 224, 3), uint8.
        """
        heatmap = self.compute_heatmap(image_array)
        overlay = self.overlay_heatmap(heatmap, original_image)

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            Image.fromarray(overlay).save(save_path)
            log.info("Grad-CAM overlay saved to: %s", save_path)

        return overlay, heatmap


def generate_gradcam_for_sample(
    model: tf.keras.Model,
    image_path: str,
    label: int = None,
    save_dir: str = OUTPUTS_DIR,
) -> str:
    """
    Convenience function: generate Grad-CAM overlay for a single image file.

    Parameters
    ----------
    model      : Trained Keras model.
    image_path : Absolute path to the CT slice image.
    label      : Ground-truth label (optional, used in filename).
    save_dir   : Directory to save the output PNG.

    Returns
    -------
    save_path : Absolute path to the saved overlay image.
    """
    from src.preprocessing.data_loader import load_image

    # Load and preprocess the image
    img_array    = load_image(image_path)               # (224, 224, 3) float32
    img_expanded = np.expand_dims(img_array, axis=0)   # (1, 224, 224, 3)

    # Run Grad-CAM
    cam = GradCAM(model)
    overlay, _ = cam.explain(img_expanded, img_array)

    # Compose filename
    base_name   = os.path.splitext(os.path.basename(image_path))[0]
    label_str   = {0: "benign", 1: "malignant"}.get(label, "unknown")
    save_path   = os.path.join(save_dir, f"gradcam_{base_name}_{label_str}.png")

    os.makedirs(save_dir, exist_ok=True)
    Image.fromarray(overlay).save(save_path)

    log.info("Saved Grad-CAM: %s", save_path)
    return save_path

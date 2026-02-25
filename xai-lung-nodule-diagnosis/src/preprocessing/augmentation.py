"""
augmentation.py
===============
Keras ImageDataGenerator pipelines for train, validation, and test sets.

Train set  : Augmentation (rotation, flip, zoom) + normalisation
Val & Test : Normalisation only (no augmentation to preserve integrity)

The generators work with in-memory path lists via a custom
LIDCSequence (tf.keras.utils.Sequence) for memory-efficient batching.

Author : Final Year B.E. Computer Science Project
"""

import os
import math
import numpy as np
from PIL import Image
import tensorflow as tf

from src.utils.config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    AUGMENTATION_CONFIG,
    EVAL_AUGMENTATION_CONFIG,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Custom Keras Sequence  (memory-efficient — loads images on the fly)
# ─────────────────────────────────────────────────────────────────────────────

class LIDCSequence(tf.keras.utils.Sequence):
    """
    A memory-efficient Keras Sequence that loads CT slices on demand.

    Parameters
    ----------
    image_paths : list of str  — absolute paths to middle CT slice PNGs
    labels      : list of int  — binary labels (0=Benign, 1=Malignant)
    batch_size  : int
    augment     : bool — if True, applies random augmentation per image
    shuffle     : bool — shuffle indices after each epoch
    """

    def __init__(
        self,
        image_paths: list,
        labels: list,
        batch_size: int  = BATCH_SIZE,
        augment: bool    = False,
        shuffle: bool    = True,
    ):
        self.image_paths = np.array(image_paths)
        self.labels      = np.array(labels, dtype=np.float32)
        self.batch_size  = batch_size
        self.augment     = augment
        self.shuffle     = shuffle
        self.indices     = np.arange(len(self.image_paths))

        if self.shuffle:
            np.random.shuffle(self.indices)

        log.info(
            "LIDCSequence created: %d samples | batch=%d | augment=%s",
            len(self.image_paths), batch_size, augment,
        )

    # ── Keras interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        """Number of batches per epoch."""
        return math.ceil(len(self.image_paths) / self.batch_size)

    def __getitem__(self, batch_idx: int):
        """Load and return one batch of (images, labels)."""
        start = batch_idx * self.batch_size
        end   = min(start + self.batch_size, len(self.image_paths))
        batch_indices = self.indices[start:end]

        batch_images = []
        batch_labels = []

        for idx in batch_indices:
            img = self._load_and_preprocess(self.image_paths[idx])
            batch_images.append(img)
            batch_labels.append(self.labels[idx])

        return np.array(batch_images, dtype=np.float32), np.array(batch_labels, dtype=np.float32)

    def on_epoch_end(self):
        """Shuffle indices at end of each epoch (train only)."""
        if self.shuffle:
            np.random.shuffle(self.indices)

    # ── Image loading + augmentation ───────────────────────────────────────

    def _load_and_preprocess(self, path: str) -> np.ndarray:
        """
        Load PNG → RGB → resize → normalise.
        Optionally apply random augmentation for training.
        """
        img = Image.open(path).convert("RGB")
        img = img.resize(IMAGE_SIZE, Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0   # normalise to [0,1]

        if self.augment:
            arr = self._apply_augmentation(arr)

        return arr

    @staticmethod
    def _apply_augmentation(image: np.ndarray) -> np.ndarray:
        """
        Apply random on-the-fly augmentations:
          • Random rotation  (±15°)
          • Random horizontal flip
          • Random zoom      (0–15%)
          • Small width/height shifts

        Uses TensorFlow ops on a single image (no generator state overhead).
        """
        # Convert to tensor for TF ops
        img_tensor = tf.convert_to_tensor(image)
        img_tensor = tf.expand_dims(img_tensor, axis=0)  # (1, H, W, C)

        cfg = AUGMENTATION_CONFIG

        # ── Rotation ──────────────────────────────────────────────────────
        angle_range = cfg.get("rotation_range", 15)
        angle = tf.random.uniform([], -angle_range, angle_range) * (math.pi / 180.0)
        img_tensor = _rotate_tensor(img_tensor, angle)

        # ── Horizontal flip ───────────────────────────────────────────────
        if cfg.get("horizontal_flip", True) and tf.random.uniform([]) > 0.5:
            img_tensor = tf.image.flip_left_right(img_tensor)

        # ── Zoom (crop + resize back) ─────────────────────────────────────
        zoom = cfg.get("zoom_range", 0.15)
        zoom_factor = tf.random.uniform([], 1.0 - zoom, 1.0 + zoom)
        img_tensor = _zoom_tensor(img_tensor, zoom_factor)

        result = tf.squeeze(img_tensor, axis=0).numpy()
        return np.clip(result, 0.0, 1.0)


def _rotate_tensor(img_tensor, angle):
    """Rotate a 4-D image tensor (1, H, W, C) by angle radians."""
    try:
        import tensorflow_addons as tfa
        return tfa.image.rotate(img_tensor, angle)
    except ImportError:
        # Scipy fallback — no extra dependency required
        from scipy.ndimage import rotate as scipy_rotate
        arr = img_tensor.numpy()[0]
        degrees = float(angle) * (180.0 / math.pi)
        rotated = scipy_rotate(arr, degrees, reshape=False, mode="nearest")
        return tf.expand_dims(tf.constant(rotated, dtype=tf.float32), axis=0)


def _zoom_tensor(img_tensor, zoom_factor):
    """Zoom (crop-and-resize) a 4-D image tensor."""
    shape   = tf.shape(img_tensor)
    h, w    = shape[1], shape[2]
    factor  = tf.cast(zoom_factor, tf.float32)

    new_h = tf.cast(tf.cast(h, tf.float32) / factor, tf.int32)
    new_w = tf.cast(tf.cast(w, tf.float32) / factor, tf.int32)

    # Clamp to valid range
    new_h = tf.maximum(1, tf.minimum(new_h, h))
    new_w = tf.maximum(1, tf.minimum(new_w, w))

    offset_h = (h - new_h) // 2
    offset_w = (w - new_w) // 2

    cropped = tf.image.crop_to_bounding_box(img_tensor, offset_h, offset_w, new_h, new_w)
    resized  = tf.image.resize(cropped, [h, w])
    return resized


# ─────────────────────────────────────────────────────────────────────────────
# Factory functions
# ─────────────────────────────────────────────────────────────────────────────

def get_train_generator(image_paths: list, labels: list) -> LIDCSequence:
    """Return an augmented, shuffled generator for training."""
    return LIDCSequence(image_paths, labels, augment=True, shuffle=True)


def get_val_generator(image_paths: list, labels: list) -> LIDCSequence:
    """Return a non-augmented, non-shuffled generator for validation."""
    return LIDCSequence(image_paths, labels, augment=False, shuffle=False)


def get_test_generator(image_paths: list, labels: list) -> LIDCSequence:
    """Return a non-augmented, non-shuffled generator for test evaluation."""
    return LIDCSequence(image_paths, labels, augment=False, shuffle=False)

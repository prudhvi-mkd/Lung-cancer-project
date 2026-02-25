"""
resnet_model.py
===============
Builds the ResNet50-based transfer-learning model for lung nodule classification.

Architecture:
    ResNet50 (ImageNet weights, frozen) →
    GlobalAveragePooling2D             →
    Dense(256, relu)                   →
    Dropout(0.5)                       →
    Dense(1, sigmoid)   ← binary classification output

Compiled with:
    - Loss     : Binary Cross-Entropy
    - Optimizer: Adam (lr=1e-4)
    - Metrics  : Accuracy, Precision, Recall, AUC

Author : Final Year B.E. Computer Science Project
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, metrics
from tensorflow.keras.applications import ResNet50

from src.utils.config import (
    IMAGE_SHAPE,
    DENSE_UNITS,
    DROPOUT_RATE,
    LEARNING_RATE,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


def build_model(
    input_shape: tuple  = IMAGE_SHAPE,
    dense_units: int    = DENSE_UNITS,
    dropout_rate: float = DROPOUT_RATE,
    learning_rate: float = LEARNING_RATE,
    freeze_base: bool   = True,
) -> tf.keras.Model:
    """
    Construct and compile the ResNet50 transfer-learning classifier.

    Parameters
    ----------
    input_shape   : (H, W, C) — must be (224, 224, 3) for ResNet50.
    dense_units   : Number of neurons in the fully-connected head.
    dropout_rate  : Fraction of neurons dropped during training.
    learning_rate : Initial Adam learning rate.
    freeze_base   : If True, the ResNet50 conv weights are frozen.

    Returns
    -------
    Compiled tf.keras.Model
    """
    log.info("Building ResNet50 transfer-learning model …")

    # ── Base model (pretrained on ImageNet) ───────────────────────────────
    base_model = ResNet50(
        weights     = "imagenet",
        include_top = False,          # drop original 1000-class head
        input_shape = input_shape,
    )

    if freeze_base:
        base_model.trainable = False
        log.info("Base ResNet50 layers FROZEN (%d layers)", len(base_model.layers))
    else:
        base_model.trainable = True
        log.info("Base ResNet50 layers TRAINABLE (%d layers)", len(base_model.layers))

    # ── Custom classification head ────────────────────────────────────────
    inputs = tf.keras.Input(shape=input_shape, name="ct_input")

    # Pass through frozen ResNet50 encoder
    x = base_model(inputs, training=False)   # training=False → BN stays in inference mode

    # Global Average Pooling (reduces spatial dims, keeps channels)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    # Fully-connected layer with ReLU
    x = layers.Dense(dense_units, activation="relu", name="fc_256")(x)

    # Regularisation via Dropout
    x = layers.Dropout(dropout_rate, name="dropout")(x)

    # Binary output (sigmoid → probability of being Malignant)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = models.Model(inputs, outputs, name="XAI_LungNodule_ResNet50")

    # ── Compile ───────────────────────────────────────────────────────────
    model.compile(
        optimizer = optimizers.Adam(learning_rate=learning_rate),
        loss      = "binary_crossentropy",
        metrics   = [
            "accuracy",
            metrics.Precision(name="precision"),
            metrics.Recall(name="recall"),
            metrics.AUC(name="auc"),
        ],
    )

    # Print parameter counts
    total_params    = model.count_params()
    trainable_params = sum(
        tf.size(w).numpy() for w in model.trainable_weights
    )
    log.info(
        "Model built: total params=%d  |  trainable params=%d",
        total_params, trainable_params,
    )

    return model


def unfreeze_top_layers(model: tf.keras.Model, num_layers: int = 30) -> tf.keras.Model:
    """
    Fine-tuning helper: unfreeze the last `num_layers` of the ResNet50 base.

    Call after initial training with frozen base to do fine-tuning at
    a lower learning rate.

    Parameters
    ----------
    model      : The compiled model returned by build_model().
    num_layers : Number of layers (from the top of ResNet50) to unfreeze.

    Returns
    -------
    Re-compiled model with partially unfrozen base.
    """
    base_model = model.get_layer("resnet50")
    base_model.trainable = True

    # Freeze all layers except the last num_layers
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    trainable_after = sum(1 for l in base_model.layers if l.trainable)
    log.info("Fine-tuning: %d ResNet50 layers now trainable.", trainable_after)

    # Recompile at a lower learning rate for fine-tuning
    model.compile(
        optimizer = optimizers.Adam(learning_rate=LEARNING_RATE / 10),
        loss      = "binary_crossentropy",
        metrics   = [
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model

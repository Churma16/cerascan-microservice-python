"""Shared Keras architecture used by the one-time ONNX conversion + parity check.

This module requires TensorFlow and is NOT imported by the serving runtime.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf  # noqa: E402
from tensorflow.keras.applications import VGG19  # noqa: E402
from tensorflow.keras.models import Sequential  # noqa: E402
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout  # noqa: E402

CLASS_LABELS = ["crack", "normal", "scratch", "stain"]
INPUT_SHAPE = (224, 224, 3)


def build_model() -> Sequential:
    """Rebuild the exact architecture the .h5 weights were trained for."""
    base_model = VGG19(input_shape=INPUT_SHAPE, include_top=False, weights=None)
    return Sequential(
        [
            base_model,
            GlobalAveragePooling2D(),
            Dropout(0.1),
            Dense(4, activation="softmax"),
        ]
    )


def load_keras_model(weights_path: str) -> Sequential:
    model = build_model()
    model.load_weights(weights_path)
    return model

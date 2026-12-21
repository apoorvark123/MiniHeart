"""Lightweight 2D CNN architecture for binary heart sound classification."""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn_model(
    input_shape: Tuple[int, int, int],
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.30,
    model_name: str = "heart_sound_cnn",
) -> tf.keras.Model:
    """Build and compile a lightweight 2D CNN with sigmoid output.

    Architecture summary:
      - 3 convolutional blocks (Conv2D -> BatchNorm -> ReLU -> MaxPool -> Dropout)
      - GlobalAveragePooling2D to keep parameter count small and reduce overfitting
      - Dense classification head (Dense -> BatchNorm -> ReLU -> Dropout -> Sigmoid)

    Args:
        input_shape: Shape of a single input sample, e.g. (64, 157, 1) for log-Mel
            or (40, 157, 1) for MFCC.
        learning_rate: Adam optimizer learning rate.
        dropout_rate: Base dropout rate applied in the deeper conv block.
        model_name: Keras model name.

    Returns:
        Compiled tf.keras.Model using only standard layers (no custom objects needed
        when reloading `models/heart_model.keras`).
    """
    block1_drop = max(0.10, dropout_rate - 0.10)
    block2_drop = max(0.15, dropout_rate - 0.05)
    block3_drop = min(0.50, dropout_rate)
    head_drop = min(0.50, dropout_rate + 0.10)

    inputs = layers.Input(shape=input_shape, name="spectrogram_input")

    # Block 1
    x = layers.Conv2D(16, (3, 3), padding="same", use_bias=False, name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)
    x = layers.Dropout(block1_drop, name="drop1")(x)

    # Block 2
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)
    x = layers.Dropout(block2_drop, name="drop2")(x)

    # Block 3
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("relu", name="relu3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)
    x = layers.Dropout(block3_drop, name="drop3")(x)

    # Classifier head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(64, use_bias=False, name="dense1")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Activation("relu", name="relu_dense")(x)
    x = layers.Dropout(head_drop, name="drop_dense")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="abnormal_probability")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model

"""Aumento de datos fuera del grafo del modelo (corrige bug RandomContrast value_range=(0,1) en Keras 3)."""

from __future__ import annotations

import numpy as np


def build_keras_dataloader_augmentations():
    """Construye capa de aumento de datos para aplicar en tf.data (nunca embebida dentro del grafo exportado)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.10),
            # Corrección explícita del bug Keras 3: imágenes normalizadas en [0, 1] requieren value_range=(0, 1)
            layers.RandomContrast(0.10, value_range=(0.0, 1.0)),
            layers.RandomBrightness(0.10, value_range=(0.0, 1.0)),
        ],
        name="dataloader_augmentation",
    )


def apply_field_lighting_jitter_np(rgb_float01: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simula variaciones de iluminación, sombras suaves y ruido propios de obra sobre imágenes [0, 1]."""
    img = rgb_float01.astype(np.float32).copy()
    h, w = img.shape[:2]

    # Gradiente suave de sombra
    if rng.random() < 0.5:
        angle = rng.uniform(0.0, 2.0 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (xx / max(w, 1)) * np.cos(angle) + (yy / max(h, 1)) * np.sin(angle)
        grad = (grad - grad.min()) / max(float(grad.max() - grad.min()), 1e-6)
        strength = float(rng.uniform(0.75, 1.0))
        shadow = strength + (1.0 - strength) * grad
        img *= shadow[..., None]

    # Ruido gaussiano de sensor
    if rng.random() < 0.5:
        sigma = float(rng.uniform(0.005, 0.025))
        img += rng.normal(0.0, sigma, size=img.shape).astype(np.float32)

    return np.clip(img, 0.0, 1.0)

"""Conversión de imágenes a escala de grises."""

from __future__ import annotations

import numpy as np


def a_gris(imagen: np.ndarray) -> np.ndarray:
    """Imagen en escala de grises a partir de gris, gris con un canal, BGR o BGRA."""
    import cv2

    imagen = np.asarray(imagen)
    if imagen.ndim == 2:
        return imagen
    if imagen.ndim == 3 and imagen.shape[2] == 1:
        return imagen[:, :, 0]
    if imagen.ndim == 3 and imagen.shape[2] == 4:
        return cv2.cvtColor(imagen, cv2.COLOR_BGRA2GRAY)
    if imagen.ndim == 3 and imagen.shape[2] == 3:
        return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"forma de imagen no admitida: {imagen.shape}")

"""Decodificación de mapas continuos de probabilidad de segmentación semántica nativa (V2 ONNX)."""

from __future__ import annotations

import numpy as np
from skimage.measure import label, regionprops

from tesa_inspect.metrology.skeleton_graph import fill_small_internal_holes


def decode_probability_mask(
    prob_map: np.ndarray,
    *,
    threshold: float = 0.50,
    min_area_px: int = 15,
    max_hole_area_px: int = 128,
) -> np.ndarray:
    """Convierte un mapa continuo [0, 1] en máscara binaria limpia con rellenado acotado de huecos internos."""
    raw = (prob_map >= threshold)
    filled = fill_small_internal_holes(raw, max_hole_area_px=max_hole_area_px)
    if min_area_px <= 1 or not np.any(filled):
        return filled

    labeled = label(filled, connectivity=2)
    cleaned = np.zeros_like(filled, dtype=bool)
    for prop in regionprops(labeled):
        if prop.area >= min_area_px:
            cleaned[labeled == prop.label] = True
    return cleaned

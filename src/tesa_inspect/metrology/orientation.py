"""Tensor de estructura adaptativo ponderado por coherencia (elimina sesgo hacia 'Vertical')."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi


def estimate_crack_orientation(
    filled_mask: np.ndarray,
    pruned_skeleton: np.ndarray,
    *,
    width_mean_px: float = 4.0,
    coherence_threshold: float = 0.30,
) -> tuple[float | None, str, float]:
    """Calcula orientación dominante [0, 180)° ponderada por coherencia, filtrando zonas isotrópicas."""
    ys, xs = np.nonzero(pruned_skeleton)
    if ys.size == 0:
        return None, "Indeterminada", 0.0

    # Escala adaptativa al ancho de la fisura (nunca 0.03 * max(h, w) que emborrona grietas curvas)
    sigma_grad = max(1.0, min(3.0, 0.35 * max(width_mean_px, 2.0)))
    sigma_tensor = max(1.5, min(6.0, 0.70 * max(width_mean_px, 2.0)))

    img = filled_mask.astype(np.float32)
    gy = ndi.gaussian_filter(img, sigma=sigma_grad, order=(1, 0))
    gx = ndi.gaussian_filter(img, sigma=sigma_grad, order=(0, 1))

    jxx = ndi.gaussian_filter(gx * gx, sigma=sigma_tensor)
    jyy = ndi.gaussian_filter(gy * gy, sigma=sigma_tensor)
    jxy = ndi.gaussian_filter(gx * gy, sigma=sigma_tensor)

    jxx_s = jxx[ys, xs]
    jyy_s = jyy[ys, xs]
    jxy_s = jxy[ys, xs]

    trace = jxx_s + jyy_s
    diff = jxx_s - jyy_s
    coherence = np.hypot(diff, 2.0 * jxy_s) / (trace + 1e-12)
    coherence_mean = float(np.clip(np.mean(coherence), 0.0, 1.0))

    # Filtrar estrictamente puntos isotrópicos (sin dirección clara) -> evita sesgo arctan2(0,0)->90°
    valid = (coherence >= coherence_threshold) & (trace > 1e-7)
    if not np.any(valid):
        return None, "Indeterminada", coherence_mean

    # Orientación del gradiente principal: phi = 0.5 * atan2(2*Jxy, Jxx - Jyy)
    # Orientación tangente de la fisura (perpendicular al gradiente): theta = (phi + pi/2) mod pi
    phi = 0.5 * np.arctan2(2.0 * jxy_s[valid], diff[valid])
    theta = np.mod(phi + 0.5 * math.pi, math.pi)
    weights = coherence[valid]

    sin_sum = float(np.sum(weights * np.sin(2.0 * theta)))
    cos_sum = float(np.sum(weights * np.cos(2.0 * theta)))
    if math.hypot(sin_sum, cos_sum) < 1e-9:
        return None, "Indeterminada", coherence_mean

    mean_angle_rad = 0.5 * math.atan2(sin_sum, cos_sum)
    angle_deg = float(math.degrees(mean_angle_rad) % 180.0)

    if angle_deg <= 22.5 or angle_deg >= 157.5:
        label = "Horizontal"
    elif 67.5 <= angle_deg <= 112.5:
        label = "Vertical"
    else:
        label = "Diagonal"

    return round(angle_deg, 2), label, round(coherence_mean, 4)


def classify_crack_pattern(
    n_junctions: int,
    n_branches: int,
    sinuosity: float,
    orientation_label: str,
) -> str:
    """Clasifica el patrón geométrico de la fisura de forma invariante a la escala en píxeles."""
    if n_junctions >= 3 or n_branches >= 5:
        return "Reticular / Mapeo"
    if n_junctions >= 1 or n_branches >= 3:
        return "Ramificada"
    if sinuosity >= 1.25:
        return f"Sinuosa ({orientation_label})"
    return f"Lineal ({orientation_label})"

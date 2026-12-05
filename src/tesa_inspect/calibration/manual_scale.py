"""Calibración manual de escala mediante regla interactiva de 2 puntos y propagación explícita."""

from __future__ import annotations

import math

from tesa_inspect.schemas import CalibrationMode, CalibrationResult


def calibrate_two_points(
    p1: tuple[float, float],
    p2: tuple[float, float],
    known_length_mm: float,
    *,
    tilt_deg: float | None = None,
) -> CalibrationResult:
    """Calcula px_per_mm efectivo a partir de dos puntos sobre una regla o fisurómetro en el plano de la fisura."""
    if known_length_mm <= 0.0:
        raise ValueError("La longitud de referencia known_length_mm debe ser mayor que 0.")

    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    dist_px = math.hypot(dx, dy)
    if dist_px <= 1e-6:
        raise ValueError("Los dos puntos de calibración deben estar separados (distancia > 0 px).")

    px_per_mm = dist_px / float(known_length_mm)
    warnings: list[str] = [
        "Calibración manual de 2 puntos sin rectificación proyectiva: se incorpora incertidumbre angular en el presupuesto GUM."
    ]
    if dist_px < 40.0:
        warnings.append(
            f"Segmento de referencia corto ({dist_px:.1f} px); utilizar una referencia más larga reduce el error de escala."
        )
    if tilt_deg is not None and tilt_deg > 15.0:
        warnings.append(
            f"Inclinación declarada elevada ({tilt_deg:.1f}° > 15°); se recomienda repetir la toma perpendicular o usar bastidor ArUco."
        )

    return CalibrationResult(
        mode=CalibrationMode.MANUAL_TWO_POINT,
        px_per_mm_effective=round(px_per_mm, 6),
        rectified_perspective=False,
        tilt_deg=tilt_deg,
        reprojection_error_px=None,
        reference_points_px=[(float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))],
        reference_length_mm=float(known_length_mm),
        warnings=warnings,
    )


def rescale_px_per_mm(
    px_per_mm_original: float,
    original_width_px: int,
    working_width_px: int,
) -> float:
    """Reescala explícitamente px_per_mm si una imagen fue redimensionada, evitando errores metrológicos silenciosos."""
    if px_per_mm_original <= 0.0:
        raise ValueError("px_per_mm_original debe ser positivo.")
    if original_width_px <= 0 or working_width_px <= 0:
        raise ValueError("Las dimensiones en píxeles deben ser positivas.")
    factor = float(working_width_px) / float(original_width_px)
    return float(px_per_mm_original * factor)

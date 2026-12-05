"""Presupuesto de incertidumbre metrológica GUM (JCGM 100:2008) y validación física de resolución."""

from __future__ import annotations

import math

from tesa_inspect.schemas import (
    CalibrationMode,
    CalibrationResult,
    ResolutionValidity,
    UncertaintyBudget,
)

# Incertidumbre estándar de cuantización de dos bordes independientes: sqrt(2 * (1/sqrt(12))^2)
U_QUANT_PX: float = math.sqrt(2.0 / 12.0)


def evaluate_resolution_validity(
    px_per_mm_eff: float | None,
    limit_mm: float | None,
    *,
    min_px_hard: float = 3.0,
    min_px_recommended: float = 5.0,
) -> tuple[float | None, ResolutionValidity, list[str]]:
    """Evalúa si la escala efectiva cumple los umbrales mínimos de resolución respecto al límite normativo."""
    warnings: list[str] = []
    if limit_mm is None:
        return None, ResolutionValidity.NO_APLICA, warnings

    if px_per_mm_eff is None or px_per_mm_eff <= 0.0:
        warnings.append("Sin calibración espacial: se bloquea la evaluación numérica normativa.")
        return None, ResolutionValidity.SIN_ESCALA, warnings

    px_per_limit = float(px_per_mm_eff * limit_mm)
    if px_per_limit < min_px_hard:
        warnings.append(
            f"Sub-resolución crítica ({px_per_limit:.2f} px sobre el límite {limit_mm:.2f} mm; "
            f"mínimo exigible {min_px_hard:.1f} px). Bloqueo normativo activado: tomar foto macro o usar fisurómetro óptico."
        )
        return px_per_limit, ResolutionValidity.SUB_RESOLUCION_BLOQUEADA, warnings

    if px_per_limit < min_px_recommended:
        warnings.append(
            f"Baja relación resolución/límite ({px_per_limit:.2f} px sobre {limit_mm:.2f} mm; "
            f"recomendado >= {min_px_recommended:.1f} px). Incertidumbre metrológica elevada."
        )
        return px_per_limit, ResolutionValidity.BAJA_RESOLUCION_ADVERTENCIA, warnings

    return px_per_limit, ResolutionValidity.VALIDA, warnings


def compute_uncertainty_budget(
    width_px: float,
    px_per_mm_eff: float,
    calibration: CalibrationResult,
    *,
    u_seg_px: float = 0.50,
    u_opt_rel: float = 0.010,
) -> UncertaintyBudget:
    """Calcula el presupuesto de incertidumbre combinada u_c y expandida U (k=2, ~95 %) según GUM."""
    if width_px <= 0.0:
        raise ValueError("width_px debe ser estrictamente positivo.")
    if px_per_mm_eff <= 0.0:
        raise ValueError("px_per_mm_eff debe ser estrictamente positivo.")

    u_edge_px = U_QUANT_PX

    if calibration.mode == CalibrationMode.ARUCO_MULTIMARKER:
        u_scale_rel = 0.015 if len(calibration.detected_marker_ids) >= 3 else 0.045
        if calibration.rectified_perspective:
            u_persp_rel = 0.005
            if calibration.tilt_deg is not None and calibration.tilt_deg > 15.0:
                u_persp_rel += min(0.03, (calibration.tilt_deg - 15.0) * 0.0015)
        else:
            u_persp_rel = 0.035
    elif calibration.mode == CalibrationMode.MANUAL_TWO_POINT:
        u_scale_rel = 0.025
        # Sin rectificación proyectiva: incorporar incertidumbre angular
        if calibration.tilt_deg is not None and calibration.tilt_deg > 0.0:
            cos_err = max(0.01, abs(1.0 - math.cos(math.radians(calibration.tilt_deg))))
            u_persp_rel = max(0.030, cos_err)
        else:
            u_persp_rel = 0.035
    else:
        u_scale_rel = 0.050
        u_persp_rel = 0.050

    rel_combined = math.sqrt(
        (u_edge_px / width_px) ** 2
        + (u_seg_px / width_px) ** 2
        + u_scale_rel**2
        + u_persp_rel**2
        + u_opt_rel**2
    )
    width_mm = width_px / px_per_mm_eff
    u_combined_mm = width_mm * rel_combined
    u_expanded_mm = 2.0 * u_combined_mm

    return UncertaintyBudget(
        u_edge_px=round(u_edge_px, 4),
        u_seg_px=round(u_seg_px, 4),
        u_scale_rel=round(u_scale_rel, 4),
        u_persp_rel=round(u_persp_rel, 4),
        u_opt_rel=round(u_opt_rel, 4),
        u_combined_mm=round(u_combined_mm, 5),
        U_k2_mm=round(u_expanded_mm, 5),
        rel_U_pct=round(2.0 * rel_combined * 100.0, 2),
    )


def optical_feasibility_advice(limit_mm: float | None, px_per_mm_eff: float | None) -> str:
    """Genera orientación óptica concreta sobre el equipo de captura necesario para el límite objetivo."""
    if limit_mm is None:
        return "Límite normativo no numérico (criterio cualitativo o de descompresión)."

    req_hard = 3.0 / limit_mm
    req_rec = 5.0 / limit_mm

    if limit_mm <= 0.06:
        equip = "Inviable con smartphone estándar; requiere microscopio óptico o lente macro calibrada."
    elif limit_mm <= 0.12:
        equip = "En el límite de enfoque de smartphone; requiere lente macro/tele-macro o microscopio fisurómetro."
    elif limit_mm <= 0.20:
        equip = "Viable con toma cercana y bastidor ArUco macro (100×100 mm)."
    else:
        equip = "Viable con smartphone estándar y bastidor ArUco de 250×250 mm."

    if px_per_mm_eff is None:
        return f"Escala requerida: >= {req_hard:.1f} px/mm (mín. duro) / >= {req_rec:.1f} px/mm (recomendada). {equip}"

    return (
        f"Escala actual: {px_per_mm_eff:.2f} px/mm | Requerida: >= {req_hard:.1f} px/mm (mín.) / "
        f">= {req_rec:.1f} px/mm (rec.). {equip}"
    )

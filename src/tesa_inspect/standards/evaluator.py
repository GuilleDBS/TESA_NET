"""Evaluador normativo con regla de decisión ISO 14253-1, bloqueo por sub-resolución y modo Dual."""

from __future__ import annotations

from tesa_inspect.calibration.uncertainty import (
    evaluate_resolution_validity,
    optical_feasibility_advice,
)
from tesa_inspect.schemas import (
    CalibrationResult,
    CrackMetricsMm,
    NormativeAssessment,
    NormativeContext,
    NormativeVerdict,
    ResolutionValidity,
    StandardId,
    UncertaintyBudget,
)
from tesa_inspect.standards.registry import ResolvedLimit, StandardRegistry


def _evaluate_single_limit(
    resolved: ResolvedLimit,
    *,
    calibration: CalibrationResult,
    metrics_mm: CrackMetricsMm | None,
    uncertainty: UncertaintyBudget | None,
    min_px_hard: float = 3.0,
    min_px_recommended: float = 5.0,
) -> NormativeAssessment:
    notes = list(resolved.notes)

    # 1. Caso clase no definida en Tabla 7.1N (XF1..XF4, XA1..XA3)
    if resolved.is_undefined_in_table:
        return NormativeAssessment(
            standard_id=resolved.standard_id,
            standard_name=resolved.standard_name,
            clause=resolved.clause,
            exposure_or_class=resolved.exposure_or_class,
            concrete_type=resolved.concrete_type,
            limit_mm=None,
            px_per_limit=None,
            resolution_validity=ResolutionValidity.NO_APLICA,
            verdict=NormativeVerdict.NO_DEFINIDO_EN_NORMA,
            decompression_alert=False,
            ratio_to_limit=None,
            notes=notes,
        )

    # 2. Caso criterio no numérico de Descompresión (EC2 HP adherente XD/XS) o sin fisuras pasantes (EN 1992-3 Cl. 2/3)
    if resolved.decompression_required:
        notes.append(
            "Alerta prioritaria: presencia de fisura confirmada en elemento regido por criterio de descompresión "
            "o prohibición de fisuras pasantes."
        )
        return NormativeAssessment(
            standard_id=resolved.standard_id,
            standard_name=resolved.standard_name,
            clause=resolved.clause,
            exposure_or_class=resolved.exposure_or_class,
            concrete_type=resolved.concrete_type,
            limit_mm=None,
            px_per_limit=None,
            resolution_validity=ResolutionValidity.NO_APLICA,
            verdict=NormativeVerdict.ALERTA_DESCOMPRESION,
            decompression_alert=True,
            ratio_to_limit=None,
            notes=notes,
        )

    assert resolved.limit_mm is not None
    limit_mm = float(resolved.limit_mm)

    # 3. Verificar escala y resolución física respecto al límite
    px_per_limit, res_validity, res_warnings = evaluate_resolution_validity(
        calibration.px_per_mm_effective,
        limit_mm,
        min_px_hard=min_px_hard,
        min_px_recommended=min_px_recommended,
    )
    notes.extend(res_warnings)

    if res_validity == ResolutionValidity.SIN_ESCALA or metrics_mm is None or uncertainty is None:
        notes.append(optical_feasibility_advice(limit_mm, calibration.px_per_mm_effective))
        return NormativeAssessment(
            standard_id=resolved.standard_id,
            standard_name=resolved.standard_name,
            clause=resolved.clause,
            exposure_or_class=resolved.exposure_or_class,
            concrete_type=resolved.concrete_type,
            limit_mm=limit_mm,
            px_per_limit=None,
            resolution_validity=ResolutionValidity.SIN_ESCALA,
            verdict=NormativeVerdict.NO_EVALUABLE_SIN_ESCALA,
            decompression_alert=resolved.decompression_quasi_permanent_check,
            ratio_to_limit=None,
            notes=notes,
        )

    if res_validity == ResolutionValidity.SUB_RESOLUCION_BLOQUEADA:
        notes.append(optical_feasibility_advice(limit_mm, calibration.px_per_mm_effective))
        return NormativeAssessment(
            standard_id=resolved.standard_id,
            standard_name=resolved.standard_name,
            clause=resolved.clause,
            exposure_or_class=resolved.exposure_or_class,
            concrete_type=resolved.concrete_type,
            limit_mm=limit_mm,
            px_per_limit=round(px_per_limit, 3) if px_per_limit is not None else None,
            resolution_validity=res_validity,
            verdict=NormativeVerdict.NO_EVALUABLE_SUBRESOLUCION,
            decompression_alert=resolved.decompression_quasi_permanent_check,
            ratio_to_limit=round(metrics_mm.governing_width_mm / limit_mm, 3),
            notes=notes,
        )

    # 4. Regla de decisión metrológica ISO 14253-1:
    #    Dentro del límite: w + U <= w_lim
    #    Supera el límite:  w - U >  w_lim
    #    Zona incertidumbre: |w - w_lim| <= U (cuando no cae en los dos casos estrictos anteriores)
    w = float(metrics_mm.governing_width_mm)
    U = float(uncertainty.U_k2_mm)
    ratio = w / limit_mm

    if (w + U) <= limit_mm:
        verdict = NormativeVerdict.DENTRO_LIMITE
    elif (w - U) > limit_mm:
        verdict = NormativeVerdict.SUPERA_LIMITE
    else:
        verdict = NormativeVerdict.ZONA_INCERTIDUMBRE
        notes.append(
            f"Zona de incertidumbre ISO 14253-1: w = {w:.3f} ± {U:.3f} mm solapa el límite guía "
            f"({limit_mm:.2f} mm). Validar in situ con fisurómetro óptico calibrado."
        )

    if limit_mm <= 0.12 or res_validity == ResolutionValidity.BAJA_RESOLUCION_ADVERTENCIA:
        notes.append(optical_feasibility_advice(limit_mm, calibration.px_per_mm_effective))

    return NormativeAssessment(
        standard_id=resolved.standard_id,
        standard_name=resolved.standard_name,
        clause=resolved.clause,
        exposure_or_class=resolved.exposure_or_class,
        concrete_type=resolved.concrete_type,
        limit_mm=limit_mm,
        px_per_limit=round(px_per_limit, 3) if px_per_limit is not None else None,
        resolution_validity=res_validity,
        verdict=verdict,
        decompression_alert=resolved.decompression_quasi_permanent_check,
        ratio_to_limit=round(ratio, 3),
        notes=notes,
    )


def evaluate_crack_against_standards(
    registry: StandardRegistry,
    context: NormativeContext,
    *,
    calibration: CalibrationResult,
    metrics_mm: CrackMetricsMm | None,
    uncertainty: UncertaintyBudget | None,
    aci_exposure_override: str | None = None,
    ec2_exposure_override: str | None = None,
    min_px_hard: float = 3.0,
    min_px_recommended: float = 5.0,
) -> list[NormativeAssessment]:
    """Evalúa una fisura frente al perfil normativo primario y, si existe, al secundario (modo Dual)."""
    targets: list[StandardId] = [context.primary_standard]
    if context.secondary_standard is not None and context.secondary_standard != context.primary_standard:
        targets.append(context.secondary_standard)

    assessments: list[NormativeAssessment] = []
    for sid in targets:
        resolved = registry.resolve_limit(
            sid,
            context,
            aci_exposure_override=aci_exposure_override,
            ec2_exposure_override=ec2_exposure_override,
        )
        assessments.append(
            _evaluate_single_limit(
                resolved,
                calibration=calibration,
                metrics_mm=metrics_mm,
                uncertainty=uncertainty,
                min_px_hard=min_px_hard,
                min_px_recommended=min_px_recommended,
            )
        )
    return assessments

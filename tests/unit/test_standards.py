"""Pruebas unitarias del motor normativo YAML, ISO 14253-1, prioridad unificada, guías y utilidades de entrenamiento."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from tesa_inspect.calibration.uncertainty import compute_uncertainty_budget
from tesa_inspect.schemas import (
    CalibrationMode,
    CalibrationResult,
    ConcreteType,
    CrackActivity,
    CrackMetricsMm,
    MLPrediction,
    NormativeContext,
    NormativeVerdict,
    PriorityLevel,
    ResolutionValidity,
    StandardId,
    StructuralElementType,
    TightnessClass,
)
from tesa_inspect.standards.evaluator import evaluate_crack_against_standards
from tesa_inspect.standards.guidance import (
    compute_crack_priority,
    compute_image_governing_priority,
    generate_repair_recommendations,
    generate_structural_hypotheses,
)
from tesa_inspect.standards.registry import StandardRegistry
from training.datasets import grouped_train_val_test_split, require_kaggle_credentials_from_env
from training.export_onnx import fit_temperature_scaling


@pytest.fixture(scope="module")
def registry() -> StandardRegistry:
    return StandardRegistry()


@pytest.mark.parametrize(
    ("exposure", "expected_mm"),
    [
        ("aire_seco_membrana", 0.41),
        ("humedad_suelo", 0.30),
        ("quimicos_descongelantes", 0.18),
        ("agua_mar_ciclos", 0.15),
        ("retencion_agua", 0.10),
    ],
)
def test_aci_224r_all_five_exposures(registry: StandardRegistry, exposure: str, expected_mm: float) -> None:
    ctx = NormativeContext(primary_standard=StandardId.ACI_224R_01, aci_exposure=exposure)
    resolved = registry.resolve_limit(StandardId.ACI_224R_01, ctx)
    assert resolved.limit_mm == pytest.approx(expected_mm, abs=1e-6)


def test_aci_invalid_exposure_raises_even_without_scale(registry: StandardRegistry) -> None:
    """Corrige bug 2.6 de Tesa_V0: string inválido debe fallar aunque px_per_mm sea None."""
    ctx = NormativeContext(primary_standard=StandardId.ACI_224R_01, aci_exposure="exposicion_inventada")
    cal = CalibrationResult(mode=CalibrationMode.UNSCALED, px_per_mm_effective=None)
    with pytest.raises(ValueError, match="Exposición ACI 224R-01 inválida"):
        evaluate_crack_against_standards(registry, ctx, calibration=cal, metrics_mm=None, uncertainty=None)


def test_ec2_2004_table_7_1n_ha_and_hp(registry: StandardRegistry) -> None:
    # X0 / XC1 en HA -> 0.40 mm (Nota 1 aspecto)
    ctx_xc1_ha = NormativeContext(
        primary_standard=StandardId.EC2_2004,
        ec2_exposure="XC1",
        concrete_type=ConcreteType.ARMADO,
    )
    r1 = registry.resolve_limit(StandardId.EC2_2004, ctx_xc1_ha)
    assert r1.limit_mm == pytest.approx(0.40)
    assert any("Nota 1" in n for n in r1.notes)

    # XC3 en HP adherente -> 0.20 mm + comprobar descompresión cuasipermanente (Nota 2)
    ctx_xc3_hp = NormativeContext(
        primary_standard=StandardId.EC2_2004,
        ec2_exposure="XC3",
        concrete_type=ConcreteType.PRETENSADO_ADHERENTE,
    )
    r2 = registry.resolve_limit(StandardId.EC2_2004, ctx_xc3_hp)
    assert r2.limit_mm == pytest.approx(0.20)
    assert r2.decompression_quasi_permanent_check is True

    # XS2 en HP adherente -> Descompresión (sin límite numérico -> alerta crítica)
    ctx_xs2_hp = NormativeContext(
        primary_standard=StandardId.EC2_2004,
        ec2_exposure="XS2",
        concrete_type=ConcreteType.PRETENSADO_ADHERENTE,
    )
    r3 = registry.resolve_limit(StandardId.EC2_2004, ctx_xs2_hp)
    assert r3.limit_mm is None
    assert r3.decompression_required is True


@pytest.mark.parametrize("exposure", ["XF1", "XF2", "XF3", "XF4", "XA1", "XA2", "XA3"])
def test_ec2_2004_xf_xa_explicitly_undefined(registry: StandardRegistry, exposure: str) -> None:
    ctx = NormativeContext(primary_standard=StandardId.EC2_2004, ec2_exposure=exposure)
    cal = CalibrationResult(mode=CalibrationMode.MANUAL_TWO_POINT, px_per_mm_effective=25.0)
    metrics_mm = CrackMetricsMm(
        length_mm=50.0,
        width_mean_mm=0.20,
        width_p95_mm=0.24,
        width_p98_mm=0.25,
        width_max_no_junctions_mm=0.26,
        governing_width_mm=0.25,
    )
    unc = compute_uncertainty_budget(6.25, 25.0, cal)
    assessments = evaluate_crack_against_standards(
        registry, ctx, calibration=cal, metrics_mm=metrics_mm, uncertainty=unc
    )
    assert len(assessments) == 1
    assert assessments[0].verdict == NormativeVerdict.NO_DEFINIDO_EN_NORMA
    assert assessments[0].limit_mm is None


@pytest.mark.parametrize(
    ("ratio_hd_h", "expected_mm"),
    [
        (3.0, 0.20),
        (5.0, 0.20),
        (20.0, 0.125),
        (35.0, 0.05),
        (50.0, 0.05),
    ],
)
def test_ec2_part3_clase_1_linear_interpolation(
    registry: StandardRegistry, ratio_hd_h: float, expected_mm: float
) -> None:
    ctx = NormativeContext(
        primary_standard=StandardId.EC2_PART3,
        tightness_class=TightnessClass.CLASE_1,
        ratio_hD_h=ratio_hd_h,
    )
    resolved = registry.resolve_limit(StandardId.EC2_PART3, ctx)
    assert resolved.limit_mm == pytest.approx(expected_mm, abs=1e-4)


def test_ec2_part3_clase_2_and_3_trigger_decompression_alert(registry: StandardRegistry) -> None:
    cal = CalibrationResult(mode=CalibrationMode.UNSCALED)
    ml_ok = MLPrediction(probability_crack=0.95, certainty=0.95, is_uncertain=False, predicted_positive=True)
    for cls in (TightnessClass.CLASE_2, TightnessClass.CLASE_3):
        ctx = NormativeContext(primary_standard=StandardId.EC2_PART3, tightness_class=cls)
        assessments = evaluate_crack_against_standards(registry, ctx, calibration=cal, metrics_mm=None, uncertainty=None)
        assert assessments[0].verdict == NormativeVerdict.ALERTA_DESCOMPRESION
        assert assessments[0].decompression_alert is True
        prio = compute_crack_priority(assessments, metrics_mm=None, ml_prediction=ml_ok)
        assert prio == PriorityLevel.ALTA


def test_iso_14253_1_all_decision_states_and_hard_subresolution_block(registry: StandardRegistry) -> None:
    ctx = NormativeContext(primary_standard=StandardId.ACI_224R_01, aci_exposure="humedad_suelo")  # 0.30 mm

    # 1. Sub-resolución dura: 5.0 px/mm * 0.30 mm = 1.5 px < 3.0 px -> BLOQUEO DURO
    cal_low = CalibrationResult(mode=CalibrationMode.MANUAL_TWO_POINT, px_per_mm_effective=5.0)
    m_low = CrackMetricsMm(
        length_mm=30.0,
        width_mean_mm=0.10,
        width_p95_mm=0.10,
        width_p98_mm=0.10,
        width_max_no_junctions_mm=0.10,
        governing_width_mm=0.10,
    )
    u_low = compute_uncertainty_budget(0.5, 5.0, cal_low)
    a_low = evaluate_crack_against_standards(registry, ctx, calibration=cal_low, metrics_mm=m_low, uncertainty=u_low)[0]
    assert a_low.resolution_validity == ResolutionValidity.SUB_RESOLUCION_BLOQUEADA
    assert a_low.verdict == NormativeVerdict.NO_EVALUABLE_SUBRESOLUCION

    # Escala alta ArUco rectificada: 40 px/mm -> 12 px sobre 0.30 mm (VALIDA)
    cal_hi = CalibrationResult(
        mode=CalibrationMode.ARUCO_MULTIMARKER,
        px_per_mm_effective=40.0,
        rectified_perspective=True,
        detected_marker_ids=[0, 1, 2, 3],
    )

    # 2. Dentro del límite: w = 0.18 mm, U ~ 0.034 mm -> 0.214 <= 0.30
    m_in = CrackMetricsMm(
        length_mm=40.0, width_mean_mm=0.16, width_p95_mm=0.17, width_p98_mm=0.18,
        width_max_no_junctions_mm=0.18, governing_width_mm=0.18,
    )
    u_in = compute_uncertainty_budget(0.18 * 40.0, 40.0, cal_hi)
    a_in = evaluate_crack_against_standards(registry, ctx, calibration=cal_hi, metrics_mm=m_in, uncertainty=u_in)[0]
    assert a_in.resolution_validity == ResolutionValidity.VALIDA
    assert a_in.verdict == NormativeVerdict.DENTRO_LIMITE

    # 3. Zona de incertidumbre: w = 0.29 mm, U ~ 0.036 mm -> [0.254, 0.326] solapa 0.30
    m_unc = CrackMetricsMm(
        length_mm=40.0, width_mean_mm=0.28, width_p95_mm=0.29, width_p98_mm=0.29,
        width_max_no_junctions_mm=0.29, governing_width_mm=0.29,
    )
    u_unc = compute_uncertainty_budget(0.29 * 40.0, 40.0, cal_hi)
    a_unc = evaluate_crack_against_standards(registry, ctx, calibration=cal_hi, metrics_mm=m_unc, uncertainty=u_unc)[0]
    assert a_unc.verdict == NormativeVerdict.ZONA_INCERTIDUMBRE

    # 4. Supera el límite: w = 0.50 mm, U ~ 0.04 mm -> 0.46 > 0.30
    m_out = CrackMetricsMm(
        length_mm=40.0, width_mean_mm=0.45, width_p95_mm=0.49, width_p98_mm=0.50,
        width_max_no_junctions_mm=0.50, governing_width_mm=0.50,
    )
    u_out = compute_uncertainty_budget(0.50 * 40.0, 40.0, cal_hi)
    a_out = evaluate_crack_against_standards(registry, ctx, calibration=cal_hi, metrics_mm=m_out, uncertainty=u_out)[0]
    assert a_out.verdict == NormativeVerdict.SUPERA_LIMITE


def test_priority_fixes_uncertain_ml_and_aci_retencion_agua(registry: StandardRegistry) -> None:
    """Corrige bug 2.5 de Tesa_V0: P=49.5% nunca es SIN HALLAZGOS, y 0.25 mm en 0.10 mm nunca es BAJA."""
    ml_uncertain = MLPrediction(probability_crack=0.4949, certainty=0.5051, is_uncertain=True, predicted_positive=False)
    img_prio = compute_image_governing_priority([], ml_uncertain)
    assert img_prio == PriorityLevel.MEDIA

    # 0.25 mm en ACI retencion_agua (0.10 mm -> 2.5x límite) debe ser ALTA
    ctx = NormativeContext(primary_standard=StandardId.ACI_224R_01, aci_exposure="retencion_agua")
    cal = CalibrationResult(
        mode=CalibrationMode.ARUCO_MULTIMARKER,
        px_per_mm_effective=60.0,
        rectified_perspective=True,
        detected_marker_ids=[0, 1, 2, 3],
    )
    m = CrackMetricsMm(
        length_mm=20.0, width_mean_mm=0.22, width_p95_mm=0.24, width_p98_mm=0.25,
        width_max_no_junctions_mm=0.25, governing_width_mm=0.25,
    )
    unc = compute_uncertainty_budget(0.25 * 60.0, 60.0, cal)
    assessments = evaluate_crack_against_standards(registry, ctx, calibration=cal, metrics_mm=m, uncertainty=unc)
    ml_conf = MLPrediction(probability_crack=0.98, certainty=0.98, is_uncertain=False, predicted_positive=True)
    prio = compute_crack_priority(assessments, metrics_mm=m, ml_prediction=ml_conf)
    assert assessments[0].verdict == NormativeVerdict.SUPERA_LIMITE
    assert prio == PriorityLevel.ALTA


def test_dual_mode_evaluates_aci_and_ec2_simultaneously(registry: StandardRegistry) -> None:
    ctx = NormativeContext(
        primary_standard=StandardId.ACI_224R_01,
        secondary_standard=StandardId.EC2_2004,
        aci_exposure="aire_seco_membrana",  # 0.41 mm
        ec2_exposure="XC3",
        concrete_type=ConcreteType.PRETENSADO_ADHERENTE,  # 0.20 mm + Nota 2
    )
    cal = CalibrationResult(
        mode=CalibrationMode.ARUCO_MULTIMARKER,
        px_per_mm_effective=40.0,
        rectified_perspective=True,
        detected_marker_ids=[0, 1, 2, 3],
    )
    # w = 0.30 mm -> dentro de ACI 0.41 mm, pero SUPERA EC2 HP 0.20 mm!
    m = CrackMetricsMm(
        length_mm=30.0, width_mean_mm=0.28, width_p95_mm=0.29, width_p98_mm=0.30,
        width_max_no_junctions_mm=0.30, governing_width_mm=0.30,
    )
    unc = compute_uncertainty_budget(0.30 * 40.0, 40.0, cal)
    assessments = evaluate_crack_against_standards(registry, ctx, calibration=cal, metrics_mm=m, uncertainty=unc)
    assert len(assessments) == 2
    assert assessments[0].verdict == NormativeVerdict.DENTRO_LIMITE
    assert assessments[1].verdict == NormativeVerdict.SUPERA_LIMITE
    ml_ok = MLPrediction(probability_crack=0.96, certainty=0.96, is_uncertain=False, predicted_positive=True)
    assert compute_crack_priority(assessments, metrics_mm=m, ml_prediction=ml_ok) == PriorityLevel.ALTA


def test_guidance_hypotheses_and_en1504_active_vs_passive() -> None:
    hyp_none = generate_structural_hypotheses(StructuralElementType.NO_ESPECIFICADO, "Diagonal", "Lineal (Diagonal)")
    assert "no fue declarado" in hyp_none[0].lower()

    hyp_beam = generate_structural_hypotheses(StructuralElementType.VIGA, "Diagonal", "Lineal (Diagonal)")
    assert "cortant" in hyp_beam[0].lower()

    rec_active = generate_repair_recommendations(CrackActivity.ACTIVA, [], PriorityLevel.MEDIA)
    assert any("no aplicar inyección rígida" in r.lower() and "tipo d" in r.lower() for r in rec_active)

    rec_passive = generate_repair_recommendations(CrackActivity.PASIVA, [], PriorityLevel.BAJA)
    assert any("tipo f" in r.lower() for r in rec_passive)


def test_training_grouped_split_and_no_hardcoded_kaggle_and_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    with pytest.raises(EnvironmentError):
        require_kaggle_credentials_from_env()

    paths = [Path(f"IMG{g:03d}_{p}.jpg") for g in range(20) for p in range(4)]
    labels = [g % 2 for g in range(20) for _ in range(4)]
    tr, va, te = grouped_train_val_test_split(paths, labels, seed=7)
    tr_g = {paths[i].stem.split("_")[0] for i in tr}
    va_g = {paths[i].stem.split("_")[0] for i in va}
    te_g = {paths[i].stem.split("_")[0] for i in te}
    assert tr_g.isdisjoint(va_g)
    assert tr_g.isdisjoint(te_g)
    assert va_g.isdisjoint(te_g)

    # Temperature scaling sobre logits sobreconfiados debe elevar T > 1.0
    logits = np.array([12.0, -12.0, 10.0, -10.0, 8.0, -8.0, 6.0, -6.0])
    y = np.array([1, 0, 1, 0, 0, 1, 1, 0])  # dos errores con logits extremos -> sobreconfianza
    temp = fit_temperature_scaling(logits, y)
    assert temp > 1.5

"""Prioridad unificada (0..3), hipótesis condicionales al elemento estructural y puente ACI 224.1R / EN 1504."""

from __future__ import annotations

from tesa_inspect.schemas import (
    CrackActivity,
    CrackInstance,
    CrackMetricsMm,
    MLPrediction,
    NormativeAssessment,
    NormativeVerdict,
    PriorityLevel,
    ReviewStatus,
    StructuralElementType,
)


def compute_crack_priority(
    assessments: list[NormativeAssessment],
    *,
    metrics_mm: CrackMetricsMm | None,
    ml_prediction: MLPrediction,
    crack_activity: CrackActivity = CrackActivity.DESCONOCIDA,
) -> PriorityLevel:
    """Asigna prioridad unificada (1..3) integrando norma, incertidumbre GUM, descompresión e incertidumbre ML."""
    if not assessments:
        return PriorityLevel.MEDIA

    verdicts = {a.verdict for a in assessments}

    # 1. Criterio crítico de descompresión o prohibición de fisuras pasantes (EN 1992-1-1 / EN 1992-3)
    if NormativeVerdict.ALERTA_DESCOMPRESION in verdicts:
        return PriorityLevel.ALTA

    # 2. Superación estadísticamente confirmada del límite guía (w - U > w_lim)
    if NormativeVerdict.SUPERA_LIMITE in verdicts:
        max_ratio = max((a.ratio_to_limit or 1.0) for a in assessments if a.verdict == NormativeVerdict.SUPERA_LIMITE)
        w_gov = metrics_mm.governing_width_mm if metrics_mm is not None else 0.0
        if max_ratio >= 1.5 or crack_activity == CrackActivity.ACTIVA or w_gov >= 1.0:
            return PriorityLevel.ALTA
        return PriorityLevel.MEDIA

    # 3. Cualquier caso no evaluable, en zona de incertidumbre ISO, XF/XA sin límite, o ML incierto -> MEDIA
    needs_field_review = {
        NormativeVerdict.ZONA_INCERTIDUMBRE,
        NormativeVerdict.NO_EVALUABLE_SIN_ESCALA,
        NormativeVerdict.NO_EVALUABLE_SUBRESOLUCION,
        NormativeVerdict.NO_DEFINIDO_EN_NORMA,
    }
    if verdicts & needs_field_review or ml_prediction.is_uncertain:
        return PriorityLevel.MEDIA

    # 4. Todos dentro del límite guía (w + U <= w_lim):
    #    Elevar a MEDIA si la fisura es declarada activa o exige comprobar descompresión cuasipermanente (Nota 2 EC2)
    if crack_activity == CrackActivity.ACTIVA or any(a.decompression_alert for a in assessments):
        return PriorityLevel.MEDIA

    return PriorityLevel.BAJA


def compute_image_governing_priority(
    cracks: list[CrackInstance],
    ml_prediction: MLPrediction,
    *,
    review_status: ReviewStatus = ReviewStatus.PENDIENTE,
) -> PriorityLevel:
    """Calcula la prioridad global de la fotografía (respeta descarte humano y nunca omite incertidumbre ML)."""
    if review_status == ReviewStatus.DESCARTADA:
        return PriorityLevel.SIN_HALLAZGOS

    active_cracks = [c for c in cracks if c.review_status != ReviewStatus.DESCARTADA]
    if active_cracks:
        highest = max(c.priority for c in active_cracks)
        if ml_prediction.is_uncertain and highest < PriorityLevel.MEDIA:
            return PriorityLevel.MEDIA
        return highest

    # Si había fisuras pero todas fueron descartadas manualmente -> SIN_HALLAZGOS
    if cracks and not active_cracks:
        return PriorityLevel.SIN_HALLAZGOS

    # Sin fisuras segmentadas: si el modelo está incierto (ej. P=49.5%) o predijo positivo sin segmentar -> MEDIA
    if ml_prediction.is_uncertain or ml_prediction.predicted_positive:
        return PriorityLevel.MEDIA

    return PriorityLevel.SIN_HALLAZGOS


def generate_structural_hypotheses(
    element_type: StructuralElementType,
    orientation_label: str,
    pattern_type: str,
) -> list[str]:
    """Genera hipótesis preliminares estrictamente condicionadas al elemento estructural declarado."""
    if element_type == StructuralElementType.NO_ESPECIFICADO:
        return [
            "No se emiten hipótesis mecánicas automáticas porque el tipo de elemento estructural no fue declarado "
            "(declarar viga, pilar, losa, muro, cimentación o depósito para contextualizar la orientación)."
        ]

    if "Reticular" in pattern_type:
        return [
            f"Patrón reticular / en mapa en {element_type.value}: compatible con retracción plástica o por secado, "
            "reacción álcali-sílice (RAS) o ciclos hielo-deshielo; verificar eflorescencias y profundidad."
        ]

    orient = orientation_label.lower()
    if element_type == StructuralElementType.VIGA:
        if orient == "vertical":
            return [
                "Viga con fisura vertical: compatible con tracción por flexión (zona central inferior o apoyos continuos "
                "superiores) o retracción restringida; comprobar ubicación respecto al diagrama de momentos."
            ]
        if orient == "diagonal":
            return [
                "Viga con fisura diagonal: compatible con esfuerzos cortantes o torsión cerca de apoyos; "
                "requiere verificación estructural prioritaria de armadura transversal."
            ]
        if orient == "horizontal":
            return [
                "Viga con fisura horizontal: posible corrosión de armadura longitudinal, fisuración por adherencia "
                "o junta de hormigonado; inspeccionar manchas de óxido y recubrimiento."
            ]

    elif element_type == StructuralElementType.PILAR:
        if orient == "vertical":
            return [
                "Pilar con fisura vertical: posible corrosión de barras longitudinales o compresión excesiva / pandeo local; "
                "inspeccionar estribos y descartar fisuración por aplastamiento."
            ]
        if orient == "horizontal":
            return [
                "Pilar con fisura horizontal: compatible con flexocompresión con excentricidad elevada o junta fría "
                "de hormigonado."
            ]
        if orient == "diagonal":
            return [
                "Pilar con fisura diagonal: compatible con cortante elevado o efecto de pilar corto; "
                "evaluar rigidez de cerramientos adyacentes y acciones horizontales."
            ]

    elif element_type == StructuralElementType.MURO:
        if orient == "vertical":
            return [
                "Muro con fisura vertical: frecuentemente asociada a retracción térmica o por secado restringida "
                "por la cimentación; comprobar si es pasante."
            ]
        if orient == "diagonal":
            return [
                "Muro con fisura diagonal: compatible con asentamiento diferencial de cimentación o cortante en el plano; "
                "revisar trazado hacia esquinas de huecos y nivelación."
            ]
        if orient == "horizontal":
            return [
                "Muro con fisura horizontal: compatible con empuje lateral de tierras/agua (flexión fuera del plano) "
                "o junta de hormigonado."
            ]

    elif element_type == StructuralElementType.LOSA:
        return [
            f"Losa con fisura {orient}: evaluar relación con nervios/armaduras, momentos negativos sobre apoyos, "
            "retracción o punzonamiento alrededor de pilares."
        ]

    elif element_type == StructuralElementType.DEPOSITO_RETENCION:
        return [
            f"Elemento de contención/retención con fisura {orient}: evaluar si atraviesa todo el espesor (fisura pasante), "
            "gradiente hidráulico h_D/h y evidencia de humedad o lixiviación de cal."
        ]

    elif element_type == StructuralElementType.CIMENTACION:
        return [
            f"Cimentación con fisura {orient}: verificar asientos diferenciales, agresividad del terreno (sulfatos/cloruros) "
            "y fisuración térmica en elementos masivos."
        ]

    return [
        f"Orientación '{orientation_label}' en {element_type.value}: correlacionar in situ con ejes estructurales, "
        "condiciones de apoyo y solicitaciones reales."
    ]


def generate_repair_recommendations(
    crack_activity: CrackActivity,
    assessments: list[NormativeAssessment],
    priority: PriorityLevel,
) -> list[str]:
    """Genera recomendaciones operativas alineadas con ACI 224.1R-07 y EN 1504-5 / EN 1504-9 / EN 1062-7."""
    recs: list[str] = []
    verdicts = {a.verdict for a in assessments}

    if NormativeVerdict.NO_EVALUABLE_SIN_ESCALA in verdicts:
        recs.append("Calibrar escala con bastidor ArUco o regla en plano y repetir la evaluación normativa.")
    if NormativeVerdict.NO_EVALUABLE_SUBRESOLUCION in verdicts:
        recs.append("Resolución insuficiente para el límite objetivo: medir directamente con fisurómetro óptico o toma macro.")
    if NormativeVerdict.ZONA_INCERTIDUMBRE in verdicts:
        recs.append("Ancho dentro de banda de incertidumbre ISO 14253-1: confirmar abertura exacta con fisurómetro óptico.")
    if NormativeVerdict.ALERTA_DESCOMPRESION in verdicts:
        recs.append(
            "Alerta de descompresión / estanqueidad estricta: inspección especializada inmediata del profesional estructural "
            "(comprobar estado del pretensado o impermeabilización)."
        )

    if crack_activity == CrackActivity.ACTIVA:
        recs.append(
            "Fisura ACTIVA (ACI 224.1R / EN 1504-5): NO aplicar inyección rígida epoxídica. Diagnosticar y corregir la "
            "causa del movimiento; para protección frente a humedad/durabilidad considerar inyección dúctil tipo D "
            "(EN 1504-5) o recubrimiento con puenteo de fisuras (EN 1062-7 clases A1–A5)."
        )
    elif crack_activity == CrackActivity.PASIVA:
        recs.append(
            "Fisura PASIVA (ACI 224.1R / EN 1504-5): tras confirmar causa raíz e inactividad, admite reparación mediante "
            "inyección transmisora de esfuerzos tipo F (EN 1504-5) o sellado protector según clase de exposición."
        )
    else:
        recs.append(
            "Actividad desconocida (ACI 224.1R-07): instrumentar con testigo o fisurómetro de seguimiento periódico "
            "antes de prescribir inyección rígida (F) o dúctil (D)."
        )

    if priority == PriorityLevel.ALTA:
        recs.append("Prioridad ALTA: elevar a evaluación estructural detallada por ingeniero estructural competente.")

    return recs

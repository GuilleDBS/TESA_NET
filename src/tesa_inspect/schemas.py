"""Contratos de datos tipados (Pydantic v2) para el flujo de inspección TESA_NET."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum, IntEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class StandardId(str, Enum):
    ACI_224R_01 = "aci_224r_01"
    EC2_2004 = "ec2_en1992_1_1_2004"
    EC2_PART3 = "ec2_en1992_3"


class ConcreteType(str, Enum):
    ARMADO = "armado"
    PRETENSADO_NO_ADHERENTE = "pretensado_no_adherente"
    PRETENSADO_ADHERENTE = "pretensado_adherente"


class TightnessClass(str, Enum):
    CLASE_0 = "clase_0"
    CLASE_1 = "clase_1"
    CLASE_2 = "clase_2"
    CLASE_3 = "clase_3"


class StructuralElementType(str, Enum):
    VIGA = "viga"
    PILAR = "pilar"
    LOSA = "losa"
    MURO = "muro"
    CIMENTACION = "cimentacion"
    DEPOSITO_RETENCION = "deposito_retencion"
    NO_ESPECIFICADO = "no_especificado"


class LoadState(str, Enum):
    CARGA_MUERTA = "carga_muerta"
    SERVICIO_CUASIPERMANENTE = "servicio_cuasipermanente"
    SERVICIO_FRECUENTE = "servicio_frecuente"
    DESCONOCIDO = "desconocido"


class CrackActivity(str, Enum):
    ACTIVA = "activa"
    PASIVA = "pasiva"
    DESCONOCIDA = "desconocida"


class CalibrationMode(str, Enum):
    ARUCO_MULTIMARKER = "aruco_multimarker"
    MANUAL_TWO_POINT = "manual_two_point"
    UNSCALED = "unscaled"


class ResolutionValidity(str, Enum):
    SIN_ESCALA = "sin_escala"
    SUB_RESOLUCION_BLOQUEADA = "sub_resolucion_bloqueada"
    BAJA_RESOLUCION_ADVERTENCIA = "baja_resolucion_advertencia"
    VALIDA = "valida"
    NO_APLICA = "no_aplica"


class NormativeVerdict(str, Enum):
    NO_EVALUABLE_SIN_ESCALA = "no_evaluable_sin_escala"
    NO_EVALUABLE_SUBRESOLUCION = "no_evaluable_subresolucion"
    NO_DEFINIDO_EN_NORMA = "no_definido_en_norma"
    ALERTA_DESCOMPRESION = "alerta_descompresion"
    DENTRO_LIMITE = "dentro_limite"
    ZONA_INCERTIDUMBRE = "zona_incertidumbre"
    SUPERA_LIMITE = "supera_limite"


class PriorityLevel(IntEnum):
    SIN_HALLAZGOS = 0
    BAJA = 1
    MEDIA = 2
    ALTA = 3

    @property
    def label(self) -> str:
        return {
            0: "SIN HALLAZGOS",
            1: "BAJA (Seguimiento)",
            2: "MEDIA (Revisión en campo)",
            3: "ALTA (Prioritaria)",
        }[int(self)]


class ReviewStatus(str, Enum):
    PENDIENTE = "pendiente"
    CONFIRMADA = "confirmada"
    CORREGIDA = "corregida"
    DESCARTADA = "descartada"


class NormativeContext(BaseModel):
    """Contexto normativo estructurado para evaluación individual o Dual (ACI + Europa)."""

    primary_standard: StandardId = StandardId.ACI_224R_01
    secondary_standard: StandardId | None = None
    # Exposición para ACI 224R-01 (ej. humedad_suelo, retencion_agua, etc.)
    aci_exposure: str = "humedad_suelo"
    # Clase de exposición EN 206 para EC2:2004 (X0, XC1..XC4, XD1..XD3, XS1..XS3, XF1..XF4, XA1..XA3)
    ec2_exposure: str = "XC3"
    concrete_type: ConcreteType = ConcreteType.ARMADO
    # Parámetros EN 1992-3 (Estanqueidad)
    tightness_class: TightnessClass = TightnessClass.CLASE_1
    ratio_hD_h: float | None = Field(default=10.0, gt=0.0)
    ec2_part3_ratio_max: float = Field(default=35.0, gt=5.0)
    # Metadatos normativos de inspección de estructuras existentes (ACI 224.1R / EN 1504)
    load_state: LoadState = LoadState.DESCONOCIDO
    crack_activity: CrackActivity = CrackActivity.DESCONOCIDA
    national_annex_note: str | None = None
    governing_width_metric: Literal["p95", "p98", "max_no_junctions"] = "p98"

    @model_validator(mode="after")
    def _validate_distinct_dual(self) -> "NormativeContext":
        if self.secondary_standard is not None and self.secondary_standard == self.primary_standard:
            self.secondary_standard = None
        return self


class ModelCard(BaseModel):
    """Metadatos inmutables de un Model Bundle ONNX."""

    model_name: str = "classic_multiscale_offline"
    version: str = "1.0.0"
    model_type: Literal["classic_offline", "classifier_tiling", "segmentation"] = "classic_offline"
    input_size: tuple[int, int] = (224, 224)
    temperature: float = Field(default=1.0, gt=0.0)
    threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    sha256: str | None = None
    onnx_filename: str | None = None
    trained_datasets: list[str] = Field(default_factory=list)
    test_metrics: dict[str, float] = Field(default_factory=dict)
    created_at_utc: str | None = None


class ImageQAMetrics(BaseModel):
    """Control de calidad automático de la fotografía antes de la medición."""

    width_orig: int = Field(gt=0)
    height_orig: int = Field(gt=0)
    width_analyzed: int = Field(gt=0)
    height_analyzed: int = Field(gt=0)
    brightness_mean: float
    contrast_std: float
    sharpness_laplacian: float
    flags: list[str] = Field(default_factory=list)


class CalibrationResult(BaseModel):
    """Resultado de calibración espacial individual por fotografía."""

    mode: CalibrationMode = CalibrationMode.UNSCALED
    px_per_mm_effective: float | None = Field(default=None, gt=0.0)
    rectified_perspective: bool = False
    tilt_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    reprojection_error_px: float | None = Field(default=None, ge=0.0)
    reference_points_px: list[tuple[float, float]] = Field(default_factory=list)
    reference_length_mm: float | None = Field(default=None, gt=0.0)
    detected_marker_ids: list[int] = Field(default_factory=list)
    frame_size_mm: float | None = Field(default=None, gt=0.0)
    inspection_window_px: tuple[int, int, int, int] | None = None  # (x0, y0, x1, y1) ventana abierta sin marcadores
    warnings: list[str] = Field(default_factory=list)


class UncertaintyBudget(BaseModel):
    """Presupuesto de incertidumbre metrológica según GUM (JCGM 100:2008) con k=2 (~95 %)."""

    u_edge_px: float = Field(ge=0.0)
    u_seg_px: float = Field(ge=0.0)
    u_scale_rel: float = Field(ge=0.0)
    u_persp_rel: float = Field(ge=0.0)
    u_opt_rel: float = Field(ge=0.0)
    u_combined_mm: float = Field(ge=0.0)
    U_k2_mm: float = Field(ge=0.0)
    rel_U_pct: float = Field(ge=0.0)


class CrackMetricsPx(BaseModel):
    """Métricas geométricas en píxeles de una instancia individual de fisura."""

    length_px: float = Field(ge=0.0)
    main_path_length_px: float = Field(ge=0.0)
    width_mean_px: float = Field(ge=0.0)
    width_p95_px: float = Field(ge=0.0)
    width_p98_px: float = Field(ge=0.0)
    width_max_no_junctions_px: float = Field(ge=0.0)
    width_max_raw_px: float = Field(ge=0.0)
    area_px: int = Field(ge=0)
    sinuosity: float = Field(ge=1.0)
    n_branches: int = Field(ge=0)
    n_junctions: int = Field(ge=0)
    orientation_deg: float | None = None
    orientation_label: str = "Indeterminada"
    coherence_mean: float = Field(ge=0.0, le=1.0)
    critical_point_xy: tuple[float, float] = (0.0, 0.0)
    pattern_type: str = "Lineal"
    sampled_profiles_count: int = Field(default=0, ge=0)


class CrackMetricsMm(BaseModel):
    """Métricas físicas en milímetros (solo presentes si existe calibración válida)."""

    length_mm: float = Field(ge=0.0)
    width_mean_mm: float = Field(ge=0.0)
    width_p95_mm: float = Field(ge=0.0)
    width_p98_mm: float = Field(ge=0.0)
    width_max_no_junctions_mm: float = Field(ge=0.0)
    governing_width_mm: float = Field(ge=0.0)
    governing_metric_name: str = "p98"


class NormativeAssessment(BaseModel):
    """Dictamen normativo auditable según regla de decisión ISO 14253-1."""

    standard_id: StandardId
    standard_name: str
    clause: str
    exposure_or_class: str
    concrete_type: ConcreteType | None = None
    limit_mm: float | None = None
    px_per_limit: float | None = None
    resolution_validity: ResolutionValidity
    verdict: NormativeVerdict
    decompression_alert: bool = False
    ratio_to_limit: float | None = None
    notes: list[str] = Field(default_factory=list)


class CrackInstance(BaseModel):
    """Instancia individual de fisura detectada y evaluada dentro de una fotografía."""

    crack_id: str
    bbox_px: tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    metrics_px: CrackMetricsPx
    metrics_mm: CrackMetricsMm | None = None
    uncertainty_budget: UncertaintyBudget | None = None
    assessments: list[NormativeAssessment] = Field(default_factory=list)
    priority: PriorityLevel = PriorityLevel.MEDIA
    hypotheses: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.PENDIENTE


class MLPrediction(BaseModel):
    """Salida de inferencia del motor de visión (ONNX o clásico offline)."""

    backend: Literal["onnx_classifier_tiling", "onnx_segmentation", "classic_offline"] = "classic_offline"
    model_name: str = "classic_multiscale_offline"
    model_sha256: str | None = None
    probability_crack: float = Field(ge=0.0, le=1.0)
    certainty: float = Field(ge=0.0, le=1.0)
    is_uncertain: bool = False
    predicted_positive: bool = False
    tile_grid: tuple[int, int] | None = None
    threshold_used: float = 0.50
    temperature_used: float = 1.0


class ImageMetadata(BaseModel):
    """Metadatos aportados por el inspector para una fotografía concreta."""

    element_type: StructuralElementType = StructuralElementType.NO_ESPECIFICADO
    location: str = ""
    exposure_override_aci: str | None = None
    exposure_override_ec2: str | None = None
    crack_activity: CrackActivity | None = None
    load_state: LoadState | None = None
    associated_pathologies: list[str] = Field(default_factory=list)
    inspector_notes: str = ""


class ImageInspectionResult(BaseModel):
    """Resultado completo, tipado y auditable de inspección de una fotografía."""

    image_id: str
    filename: str
    relative_path: str
    sha256: str
    source_path: str | None = None
    metadata: ImageMetadata = Field(default_factory=ImageMetadata)
    qa: ImageQAMetrics
    calibration: CalibrationResult
    ml_prediction: MLPrediction
    cracks: list[CrackInstance] = Field(default_factory=list)
    governing_priority: PriorityLevel = PriorityLevel.SIN_HALLAZGOS
    review_status: ReviewStatus = ReviewStatus.PENDIENTE
    inspector_notes: str = ""
    overlay_filename: str | None = None
    mask_filename: str | None = None
    probmap_filename: str | None = None


class ProjectInfo(BaseModel):
    """Datos generales del proyecto de inspección."""

    project_name: str = "Inspección de Hormigón Estructural"
    structure_name: str = ""
    inspector_name: str = ""
    client_name: str = ""
    location: str = ""
    inspection_date: str = Field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    normative_context: NormativeContext = Field(default_factory=NormativeContext)

    @field_validator("project_name")
    @classmethod
    def _non_empty_project(cls, v: str) -> str:
        return v.strip() or "Inspección de Hormigón Estructural"


class InspectionRunManifest(BaseModel):
    """Manifiesto forense completo e inmutable de una corrida de inspección."""

    run_id: str
    software_version: str
    created_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    project: ProjectInfo
    model_card: ModelCard
    results: list[ImageInspectionResult] = Field(default_factory=list)
    summary_kpis: dict[str, object] = Field(default_factory=dict)

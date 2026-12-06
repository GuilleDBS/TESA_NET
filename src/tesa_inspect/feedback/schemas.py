"""Contratos tipados (Pydantic v2) para el módulo de retroalimentación y curado de dataset."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


FEEDBACK_SCHEMA_VERSION = "1.0.0"


class VerificationDecision(str, Enum):
    """Decisión humana por fotografía tras revisar el resultado de inspección."""

    SI = "SI"
    NO = "NO"
    OMITIR = "OMITIR"

    @classmethod
    def parse(cls, raw: str | "VerificationDecision") -> "VerificationDecision":
        if isinstance(raw, cls):
            return raw
        norm = str(raw).strip().upper()
        aliases = {
            "SI": cls.SI,
            "SÍ": cls.SI,
            "S": cls.SI,
            "YES": cls.SI,
            "Y": cls.SI,
            "TRUE": cls.SI,
            "1": cls.SI,
            "POSITIVE": cls.SI,
            "NO": cls.NO,
            "N": cls.NO,
            "FALSE": cls.NO,
            "0": cls.NO,
            "NEGATIVE": cls.NO,
            "OMITIR": cls.OMITIR,
            "OMITIDA": cls.OMITIR,
            "SKIP": cls.OMITIR,
            "DUDOSA": cls.OMITIR,
        }
        if norm in aliases:
            return aliases[norm]
        raise ValueError(
            f"Valor de Verifica inválido: '{raw}'. Valores válidos: SI, NO u OMITIR."
        )


class BinaryFeedbackLabel(str, Enum):
    """Etiqueta binaria derivada compatible con datasets Positive/Negative."""

    POSITIVE = "Positive"
    NEGATIVE = "Negative"


class PathologyCategory(str, Enum):
    """Grupos taxonómicos iniciales de patologías y falsos positivos en hormigón estructural."""

    FISURACION = "fisuracion"
    DETERIORO_SUPERFICIAL_ARMADURAS = "deterioro_superficial_armaduras"
    HUMEDAD_QUIMICO_BIOLOGICO = "humedad_quimico_biologico"
    FALSO_POSITIVO_SIN_PATOLOGIA = "falso_positivo_sin_patologia"


class PathologyDefinition(BaseModel):
    """Definición de una etiqueta individual dentro de la taxonomía."""

    code: str
    label: str
    category: PathologyCategory
    category_letter: str
    category_title: str
    applicable_when: Literal["SI", "NO"]
    description: str = ""


class FeedbackCandidate(BaseModel):
    """Imagen procedente de una corrida de inspección lista para verificación humana."""

    run_id: str
    image_id: str
    filename: str
    relative_path: str
    sha256: str
    source_image_path: Path | None = None
    overlay_path: Path | None = None
    predicted_positive: bool = False
    probability_crack: float | None = Field(default=None, ge=0.0, le=1.0)
    cracks_count: int = Field(default=0, ge=0)
    governing_priority: str = ""
    existing_review_status: str = ""
    existing_notes: str = ""
    run_dir: Path | None = None


class FeedbackDecisionInput(BaseModel):
    """Entrada de verificación humana para una fotografía."""

    verifica: VerificationDecision
    pathologies: list[str] = Field(default_factory=list)
    false_positive_tags: list[str] = Field(default_factory=list)
    inspector_name: str = ""
    notes: str = ""
    allow_custom_pathology: bool = False

    @field_validator("verifica", mode="before")
    @classmethod
    def _parse_verifica(cls, value: object) -> VerificationDecision:
        if isinstance(value, (str, VerificationDecision)):
            return VerificationDecision.parse(value)
        raise ValueError(f"Valor de Verifica inválido: {value!r}")


class FeedbackRecord(BaseModel):
    """Registro estructurado persistido en feedback_labels.csv y feedback_log.jsonl (indexado por sha256)."""

    sha256: str
    run_id: str
    image_id: str
    original_filename: str
    original_relative_path: str
    verifica: VerificationDecision
    binary_label: BinaryFeedbackLabel | None = None
    pathologies: list[str] = Field(default_factory=list)
    false_positive_tags: list[str] = Field(default_factory=list)
    exported_filename: str | None = None
    exported_relpath: str | None = None
    model_predicted_positive: bool | None = None
    model_probability_crack: float | None = None
    cracks_detected_count: int | None = None
    governing_priority: str = ""
    inspector_name: str = ""
    notes: str = ""
    verified_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    schema_version: str = FEEDBACK_SCHEMA_VERSION

    @property
    def pathologies_csv(self) -> str:
        """Lista exacta de patologías separada por ';'."""
        return ";".join(self.pathologies)

    @property
    def false_positive_tags_csv(self) -> str:
        """Lista de etiquetas de falso positivo / sin patología separada por ';'."""
        return ";".join(self.false_positive_tags)


class FeedbackWriteResult(BaseModel):
    """Resultado auditable al registrar una verificación en FeedbackDatasetStore."""

    action: Literal["created", "updated", "skipped_duplicate"]
    record: FeedbackRecord
    exported_image_path: Path | None = None
    previous_exported_image_path: Path | None = None


class FeedbackDatasetStats(BaseModel):
    """Estadísticas agregadas de feedback_dataset/ para control de balance y auditoría."""

    total_records: int = 0
    verified_si: int = 0
    verified_no: int = 0
    omitted: int = 0
    positive_images: int = 0
    negative_images: int = 0
    pathology_counts: dict[str, int] = Field(default_factory=dict)
    false_positive_tag_counts: dict[str, int] = Field(default_factory=dict)
    model_true_positives: int = 0
    model_false_positives: int = 0
    model_true_negatives: int = 0
    model_false_negatives: int = 0


class BatchApplySummary(BaseModel):
    """Resumen de la aplicación por lote de un archivo de respuestas (CSV o JSON)."""

    created: int = 0
    updated: int = 0
    skipped_duplicate: int = 0
    skipped_blank: int = 0
    errors: list[str] = Field(default_factory=list)

"""Almacén persistente feedback_dataset/ indexado por SHA-256 (imágenes limpias + CSV + JSONL)."""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from PIL import Image

from tesa_inspect.feedback.naming import build_feedback_filename
from tesa_inspect.feedback.schemas import (
    FEEDBACK_SCHEMA_VERSION,
    BinaryFeedbackLabel,
    FeedbackCandidate,
    FeedbackDatasetStats,
    FeedbackDecisionInput,
    FeedbackRecord,
    FeedbackWriteResult,
    VerificationDecision,
)
from tesa_inspect.feedback.taxonomy import PathologyTaxonomy, parse_pathology_input
from tesa_inspect.io.image_loader import compute_file_sha256

CSV_COLUMNS = [
    "sha256",
    "run_id",
    "image_id",
    "original_filename",
    "original_relative_path",
    "verifica",
    "binary_label",
    "pathologies",
    "false_positive_tags",
    "exported_filename",
    "exported_relpath",
    "model_predicted_positive",
    "model_probability_crack",
    "cracks_detected_count",
    "governing_priority",
    "inspector_name",
    "notes",
    "verified_at_utc",
    "schema_version",
]

_FORBIDDEN_DERIVED_STEM_SUFFIXES = ("_overlay", "_mask", "_probmap")
_FORBIDDEN_DERIVED_DIRS = {"overlays", "masks"}


def _detect_csv_delimiter_from_header(header_line: str, expected_keys: tuple[str, ...] = ("sha256", "verifica")) -> str:
    """Detecta el delimitador de un CSV (',', ';', o '\\t') para tolerar archivos guardados en Excel en español."""
    clean = header_line.lstrip("\ufeff").strip()
    if not clean:
        return ","
    best_delim = ","
    best_score = -1
    for delim in (",", ";", "\t"):
        parsed = next(csv.reader([clean], delimiter=delim), [])
        norm_cols = {c.strip().lower() for c in parsed if c.strip()}
        score = sum(1 for key in expected_keys if key in norm_cols)
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def _is_same_existing_file(a: Path, b: Path) -> bool:
    """Compara si dos rutas apuntan al mismo archivo físico (seguro ante mayúsculas/minúsculas en Windows)."""
    if not (a.exists() and b.exists()):
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a.resolve() == b.resolve()


class DuplicateFeedbackError(ValueError):
    """Se lanza cuando on_duplicate='error' y el SHA-256 ya existe en feedback_dataset/."""


def is_forbidden_derived_image_path(path: Path, *, overlay_path: Path | None = None) -> bool:
    """Detecta si una ruta corresponde a un overlay/máscara derivada en lugar de la imagen original limpia."""
    resolved = path.resolve()
    if overlay_path is not None and resolved == overlay_path.resolve():
        return True
    stem_lower = resolved.stem.lower()
    if any(stem_lower.endswith(suf) for suf in _FORBIDDEN_DERIVED_STEM_SUFFIXES):
        return True
    parent_lower = resolved.parent.name.lower()
    if parent_lower in _FORBIDDEN_DERIVED_DIRS:
        return True
    return False


def validate_clean_source_image(
    source_path: Path | None,
    *,
    expected_sha256: str | None = None,
    overlay_path: Path | None = None,
) -> tuple[Path, str]:
    """Verifica estrictamente que la imagen a exportar es el archivo original limpio y no un overlay."""
    if source_path is None:
        raise FileNotFoundError(
            "No se localizó la ruta de la imagen original limpia. "
            "Proporcione --source-dir apuntando a la carpeta con las fotografías originales (nunca overlays/)."
        )
    resolved = Path(source_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"La imagen original limpia no existe en disco: {resolved}")

    if is_forbidden_derived_image_path(resolved, overlay_path=overlay_path):
        raise ValueError(
            f"Exportación bloqueada: '{resolved}' parece ser un overlay o máscara derivada. "
            "El módulo de retroalimentación solo puede exportar la imagen original limpia."
        )

    actual_sha = compute_file_sha256(resolved)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"Integridad SHA-256 inválida para '{resolved.name}': "
            f"esperado {expected_sha256[:12]}..., obtenido {actual_sha[:12]}.... "
            "Verifique que apunta a la imagen original limpia de la corrida y no a un archivo modificado u overlay."
        )

    # Confirmar que el archivo es una imagen decodificable
    try:
        with Image.open(resolved) as im:
            im.verify()
    except Exception as exc:
        raise ValueError(f"El archivo '{resolved}' no es una imagen válida o está corrupto: {exc}") from exc

    return resolved, actual_sha


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None or str(raw).strip() == "":
        return None
    val = str(raw).strip().lower()
    if val in ("true", "1", "yes", "si", "sí"):
        return True
    if val in ("false", "0", "no"):
        return False
    return None


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    return float(raw)


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or str(raw).strip() == "":
        return None
    return int(raw)


class FeedbackDatasetStore:
    """Gestiona feedback_dataset/: imágenes limpias renombradas, feedback_labels.csv y feedback_log.jsonl."""

    def __init__(
        self,
        dataset_dir: str | Path = "feedback_dataset",
        *,
        taxonomy: PathologyTaxonomy | None = None,
        max_path_length: int = 240,
        max_filename_length: int = 140,
    ) -> None:
        self.dataset_dir = Path(dataset_dir).resolve()
        self.images_dir = self.dataset_dir / "images"
        self.positive_dir = self.images_dir / BinaryFeedbackLabel.POSITIVE.value
        self.negative_dir = self.images_dir / BinaryFeedbackLabel.NEGATIVE.value
        self.labels_csv_path = self.dataset_dir / "feedback_labels.csv"
        self.log_jsonl_path = self.dataset_dir / "feedback_log.jsonl"

        self.taxonomy = taxonomy or PathologyTaxonomy()
        self.max_path_length = max_path_length
        self.max_filename_length = max_filename_length

        self._records_by_sha256: dict[str, FeedbackRecord] = {}
        self._csv_signature: tuple[int, int] | None = None
        self._load_existing_csv()

    def _current_csv_signature(self) -> tuple[int, int] | None:
        if not self.labels_csv_path.is_file():
            return None
        try:
            st = self.labels_csv_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _reload_if_changed(self) -> None:
        sig = self._current_csv_signature()
        if sig != self._csv_signature:
            self._load_existing_csv()

    def _load_existing_csv(self) -> None:
        self._records_by_sha256.clear()
        if not self.labels_csv_path.is_file():
            self._csv_signature = None
            return
        with self.labels_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            first_line = fh.readline()
            delimiter = _detect_csv_delimiter_from_header(first_line)
            fh.seek(0)
            reader = csv.DictReader(fh, delimiter=delimiter)
            for row in reader:
                sha = (row.get("sha256") or "").strip().lower()
                if not sha:
                    continue
                verifica = VerificationDecision.parse(row.get("verifica") or "")
                raw_bin = (row.get("binary_label") or "").strip()
                binary_label = BinaryFeedbackLabel(raw_bin) if raw_bin else None
                rec = FeedbackRecord(
                    sha256=sha,
                    run_id=(row.get("run_id") or "").strip(),
                    image_id=(row.get("image_id") or "").strip(),
                    original_filename=(row.get("original_filename") or "").strip(),
                    original_relative_path=(row.get("original_relative_path") or "").strip(),
                    verifica=verifica,
                    binary_label=binary_label,
                    pathologies=parse_pathology_input(row.get("pathologies") or ""),
                    false_positive_tags=parse_pathology_input(row.get("false_positive_tags") or ""),
                    exported_filename=(row.get("exported_filename") or "").strip() or None,
                    exported_relpath=(row.get("exported_relpath") or "").strip() or None,
                    model_predicted_positive=_parse_optional_bool(row.get("model_predicted_positive")),
                    model_probability_crack=_parse_optional_float(row.get("model_probability_crack")),
                    cracks_detected_count=_parse_optional_int(row.get("cracks_detected_count")),
                    governing_priority=(row.get("governing_priority") or "").strip(),
                    inspector_name=(row.get("inspector_name") or "").strip(),
                    notes=(row.get("notes") or "").strip(),
                    verified_at_utc=(row.get("verified_at_utc") or "").strip()
                    or datetime.now(timezone.utc).isoformat(),
                    schema_version=(row.get("schema_version") or "").strip() or FEEDBACK_SCHEMA_VERSION,
                )
                self._records_by_sha256[sha] = rec
        self._csv_signature = self._current_csv_signature()

    def has_sha256(self, sha256: str) -> bool:
        self._reload_if_changed()
        return sha256.strip().lower() in self._records_by_sha256

    def get_record(self, sha256: str) -> FeedbackRecord | None:
        self._reload_if_changed()
        return self._records_by_sha256.get(sha256.strip().lower())

    def list_records(self) -> list[FeedbackRecord]:
        self._reload_if_changed()
        return sorted(
            self._records_by_sha256.values(),
            key=lambda r: (r.verified_at_utc, r.sha256),
        )

    def _find_owner_sha256(self, target_dir: Path, binary_label: BinaryFeedbackLabel, filename: str) -> str | None:
        rel_candidate = f"images/{binary_label.value}/{filename}".lower()
        for sha, rec in self._records_by_sha256.items():
            if rec.exported_relpath and rec.exported_relpath.replace("\\", "/").lower() == rel_candidate:
                return sha
        disk_path = target_dir / filename
        if disk_path.is_file():
            try:
                return compute_file_sha256(disk_path).lower()
            except OSError:
                return "__occupied_unknown__"
        return None

    def _write_csv_atomic(self, records: list[FeedbackRecord] | None = None) -> None:
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        if records is None:
            records = sorted(
                self._records_by_sha256.values(),
                key=lambda r: (r.verified_at_utc, r.sha256),
            )
        fd, tmp_name = tempfile.mkstemp(
            prefix=".feedback_labels_",
            suffix=".tmp",
            dir=str(self.dataset_dir),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for rec in records:
                    writer.writerow(
                        {
                            "sha256": rec.sha256,
                            "run_id": rec.run_id,
                            "image_id": rec.image_id,
                            "original_filename": rec.original_filename,
                            "original_relative_path": rec.original_relative_path,
                            "verifica": rec.verifica.value,
                            "binary_label": rec.binary_label.value if rec.binary_label else "",
                            "pathologies": rec.pathologies_csv,
                            "false_positive_tags": rec.false_positive_tags_csv,
                            "exported_filename": rec.exported_filename or "",
                            "exported_relpath": rec.exported_relpath or "",
                            "model_predicted_positive": (
                                ""
                                if rec.model_predicted_positive is None
                                else ("True" if rec.model_predicted_positive else "False")
                            ),
                            "model_probability_crack": (
                                ""
                                if rec.model_probability_crack is None
                                else f"{rec.model_probability_crack:.6f}"
                            ),
                            "cracks_detected_count": (
                                "" if rec.cracks_detected_count is None else str(rec.cracks_detected_count)
                            ),
                            "governing_priority": rec.governing_priority,
                            "inspector_name": rec.inspector_name,
                            "notes": rec.notes,
                            "verified_at_utc": rec.verified_at_utc,
                            "schema_version": rec.schema_version,
                        }
                    )
            os.replace(tmp_path, self.labels_csv_path)
            self._csv_signature = self._current_csv_signature()
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _append_log(
        self,
        action: str,
        record: FeedbackRecord,
        *,
        previous_record: FeedbackRecord | None = None,
    ) -> None:
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        entry: dict[str, object] = {
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "sha256": record.sha256,
            "record": record.model_dump(mode="json"),
        }
        if previous_record is not None:
            entry["previous_record"] = previous_record.model_dump(mode="json")
        with self.log_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def preview_export_filename(
        self,
        candidate: FeedbackCandidate,
        verifica: VerificationDecision,
        pathologies: list[str],
    ) -> str | None:
        """Calcula el nombre de archivo exportado sin modificar disco (útil para vista previa en UI/CLI)."""
        self._reload_if_changed()
        if verifica == VerificationDecision.OMITIR:
            return None
        binary_label = (
            BinaryFeedbackLabel.POSITIVE
            if verifica == VerificationDecision.SI
            else BinaryFeedbackLabel.NEGATIVE
        )
        target_dir = self.positive_dir if verifica == VerificationDecision.SI else self.negative_dir
        sha = candidate.sha256.strip().lower()
        return build_feedback_filename(
            candidate.filename,
            verifica,
            pathologies,
            sha256=sha or "00000000",
            target_dir=target_dir,
            owner_sha256_lookup=lambda fname: self._find_owner_sha256(target_dir, binary_label, fname),
            max_path_length=self.max_path_length,
            max_filename_length=self.max_filename_length,
        )

    def record_feedback(
        self,
        candidate: FeedbackCandidate,
        decision: FeedbackDecisionInput,
        *,
        on_duplicate: Literal["skip", "update", "error"] = "skip",
    ) -> FeedbackWriteResult:
        """Registra una verificación humana en feedback_dataset/, evitando duplicados por SHA-256."""
        self._reload_if_changed()
        norm_pathologies, norm_fp_tags = self.taxonomy.validate_decision_labels(
            decision.verifica,
            decision.pathologies,
            decision.false_positive_tags,
            allow_custom_pathology=decision.allow_custom_pathology,
        )

        # Validar imagen limpia original cuando se exporta (SI / NO)
        clean_source_path: Path | None = None
        if decision.verifica in (VerificationDecision.SI, VerificationDecision.NO):
            clean_source_path, sha = validate_clean_source_image(
                candidate.source_image_path,
                expected_sha256=candidate.sha256 or None,
                overlay_path=candidate.overlay_path,
            )
            sha = sha.lower()
        else:
            sha = candidate.sha256.strip().lower()
            if not sha and candidate.source_image_path is not None and candidate.source_image_path.is_file():
                sha = compute_file_sha256(candidate.source_image_path).lower()
            if not sha:
                raise ValueError(
                    f"No se pudo determinar el SHA-256 para omitir la imagen '{candidate.filename}'."
                )

        existing = self._records_by_sha256.get(sha)
        if existing is not None:
            if on_duplicate == "error":
                raise DuplicateFeedbackError(
                    f"La imagen '{candidate.filename}' (sha256={sha[:12]}...) ya fue registrada en feedback_dataset."
                )
            if on_duplicate == "skip":
                self._append_log("skipped_duplicate", existing)
                existing_path = (
                    (self.dataset_dir / existing.exported_relpath).resolve()
                    if existing.exported_relpath
                    else None
                )
                return FeedbackWriteResult(
                    action="skipped_duplicate",
                    record=existing,
                    exported_image_path=existing_path,
                )

        previous_path: Path | None = None
        if existing is not None and existing.exported_relpath:
            cand_prev = (self.dataset_dir / existing.exported_relpath).resolve()
            if cand_prev.is_file():
                previous_path = cand_prev

        exported_filename: str | None = None
        exported_relpath: str | None = None
        exported_abs_path: Path | None = None
        binary_label: BinaryFeedbackLabel | None = None
        created_new_image_file = False

        if decision.verifica in (VerificationDecision.SI, VerificationDecision.NO):
            assert clean_source_path is not None
            binary_label = (
                BinaryFeedbackLabel.POSITIVE
                if decision.verifica == VerificationDecision.SI
                else BinaryFeedbackLabel.NEGATIVE
            )
            target_dir = self.positive_dir if decision.verifica == VerificationDecision.SI else self.negative_dir

            # Calcular nombre antes de crear directorios para evitar carpetas vacías si falla la validación de ruta
            exported_filename = build_feedback_filename(
                candidate.filename,
                decision.verifica,
                norm_pathologies,
                sha256=sha,
                target_dir=target_dir,
                owner_sha256_lookup=lambda fname: self._find_owner_sha256(target_dir, binary_label, fname),
                max_path_length=self.max_path_length,
                max_filename_length=self.max_filename_length,
            )
            target_dir.mkdir(parents=True, exist_ok=True)
            exported_abs_path = (target_dir / exported_filename).resolve()
            exported_relpath = f"images/{binary_label.value}/{exported_filename}"

            existed_before = exported_abs_path.exists()
            # Copia binaria sin recompresión (preserva píxeles originales limpios y SHA-256 exacto)
            if not _is_same_existing_file(clean_source_path, exported_abs_path):
                shutil.copy2(clean_source_path, exported_abs_path)
                created_new_image_file = not existed_before

        record = FeedbackRecord(
            sha256=sha,
            run_id=candidate.run_id,
            image_id=candidate.image_id,
            original_filename=candidate.filename,
            original_relative_path=candidate.relative_path,
            verifica=decision.verifica,
            binary_label=binary_label,
            pathologies=norm_pathologies,
            false_positive_tags=norm_fp_tags,
            exported_filename=exported_filename,
            exported_relpath=exported_relpath,
            model_predicted_positive=candidate.predicted_positive,
            model_probability_crack=candidate.probability_crack,
            cracks_detected_count=candidate.cracks_count,
            governing_priority=candidate.governing_priority,
            inspector_name=decision.inspector_name.strip(),
            notes=decision.notes.strip(),
        )

        action: Literal["created", "updated"] = "updated" if existing is not None else "created"

        # Persistir CSV primero; si falla (p. ej. CSV abierto en Excel), revertir memoria y archivo nuevo sin borrar el anterior
        staged_records = dict(self._records_by_sha256)
        staged_records[sha] = record
        ordered_records = sorted(staged_records.values(), key=lambda r: (r.verified_at_utc, r.sha256))
        try:
            self._write_csv_atomic(ordered_records)
        except Exception:
            if (
                created_new_image_file
                and exported_abs_path is not None
                and (previous_path is None or not _is_same_existing_file(previous_path, exported_abs_path))
            ):
                exported_abs_path.unlink(missing_ok=True)
            raise

        self._records_by_sha256[sha] = record

        # Solo tras confirmar escritura atómica del CSV, limpiar la imagen exportada anterior si cambió o pasó a OMITIR
        if previous_path is not None and previous_path.is_file():
            if exported_abs_path is None or not _is_same_existing_file(previous_path, exported_abs_path):
                previous_path.unlink(missing_ok=True)

        self._append_log(action, record, previous_record=existing)

        return FeedbackWriteResult(
            action=action,
            record=record,
            exported_image_path=exported_abs_path,
            previous_exported_image_path=previous_path if previous_path != exported_abs_path else None,
        )

    def get_stats(self) -> FeedbackDatasetStats:
        """Calcula métricas de balance binario, distribución multi-patología y concordancia con el modelo."""
        records = self.list_records()
        pat_counts: dict[str, int] = {}
        fp_counts: dict[str, int] = {}
        verified_si = 0
        verified_no = 0
        omitted = 0
        pos_imgs = 0
        neg_imgs = 0
        tp = fp = tn = fn = 0

        for rec in records:
            if rec.verifica == VerificationDecision.SI:
                verified_si += 1
                if rec.exported_relpath and (self.dataset_dir / rec.exported_relpath).is_file():
                    pos_imgs += 1
                for pat in rec.pathologies:
                    pat_counts[pat] = pat_counts.get(pat, 0) + 1
                if rec.model_predicted_positive is True:
                    tp += 1
                elif rec.model_predicted_positive is False:
                    fn += 1
            elif rec.verifica == VerificationDecision.NO:
                verified_no += 1
                if rec.exported_relpath and (self.dataset_dir / rec.exported_relpath).is_file():
                    neg_imgs += 1
                for tag in rec.false_positive_tags:
                    fp_counts[tag] = fp_counts.get(tag, 0) + 1
                if rec.model_predicted_positive is True:
                    fp += 1
                elif rec.model_predicted_positive is False:
                    tn += 1
            else:
                omitted += 1

        return FeedbackDatasetStats(
            total_records=len(records),
            verified_si=verified_si,
            verified_no=verified_no,
            omitted=omitted,
            positive_images=pos_imgs,
            negative_images=neg_imgs,
            pathology_counts=dict(sorted(pat_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            false_positive_tag_counts=dict(sorted(fp_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            model_true_positives=tp,
            model_false_positives=fp,
            model_true_negatives=tn,
            model_false_negatives=fn,
        )

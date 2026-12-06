"""Sesión de verificación humana sobre corridas tesa_inspect (manifest.json, artefactos en memoria o carpetas)."""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Literal, Sequence

from tesa_inspect.feedback.schemas import (
    BatchApplySummary,
    FeedbackCandidate,
    FeedbackDecisionInput,
    FeedbackWriteResult,
    VerificationDecision,
)
from tesa_inspect.feedback.store import (
    FeedbackDatasetStore,
    is_forbidden_derived_image_path,
)
from tesa_inspect.feedback.taxonomy import PathologyTaxonomy, parse_pathology_input
from tesa_inspect.io.image_loader import compute_file_sha256, discover_images
from tesa_inspect.pipeline import SingleImageArtifacts
from tesa_inspect.schemas import InspectionRunManifest

TEMPLATE_CSV_COLUMNS = [
    "image_id",
    "filename",
    "relative_path",
    "sha256",
    "modelo_predijo_fisura",
    "probabilidad_modelo",
    "fisuras_detectadas",
    "prioridad_modelo",
    "verifica",
    "tipo_patologia",
    "etiqueta_falso_positivo",
    "notas",
]


_HEADER_KEY_RE = re.compile(r"[^A-Za-z0-9]+")


def _normalize_field_key(key: str) -> str:
    norm = unicodedata.normalize("NFKD", str(key).strip().lstrip("\ufeff"))
    ascii_only = norm.encode("ascii", "ignore").decode("ascii")
    return _HEADER_KEY_RE.sub("_", ascii_only).strip("_").lower()


def _detect_answers_csv_delimiter(header_line: str) -> str:
    """Detecta delimitador (',', ';', '\\t') tolerando CSVs exportados por Excel en español."""
    clean = header_line.lstrip("\ufeff").strip()
    if not clean:
        return ","
    known = {"verifica", "filename", "original_filename", "sha256", "image_id", "relative_path", "tipo_patologia"}
    best_delim = ","
    best_score = -1
    for delim in (",", ";", "\t"):
        parsed = next(csv.reader([clean], delimiter=delim), [])
        norm_cols = {_normalize_field_key(c) for c in parsed if c.strip()}
        score = sum(1 for k in known if k in norm_cols)
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def _as_optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolve_manifest_and_run_dir(run_or_manifest_path: str | Path) -> tuple[Path, Path]:
    p = Path(run_or_manifest_path).resolve()
    if p.is_dir():
        manifest_path = p / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No se encontró manifest.json dentro de la carpeta de corrida: {p}")
        return manifest_path, p
    if p.is_file():
        return p, p.parent
    raise FileNotFoundError(f"Ruta de corrida o manifest.json no encontrada: {p}")


def _build_sha256_index(source_dirs: Sequence[Path]) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for sdir in source_dirs:
        if not sdir.exists():
            continue
        for img_path in discover_images([sdir]):
            if is_forbidden_derived_image_path(img_path):
                continue
            try:
                sha = compute_file_sha256(img_path).lower()
            except OSError:
                continue
            index.setdefault(sha, img_path.resolve())
    return index


def _try_resolve_clean_source(
    *,
    recorded_source_path: str | None,
    relative_path: str,
    filename: str,
    expected_sha256: str,
    overlay_path: Path | None,
    source_dirs: Sequence[Path],
    lazy_sha_index_holder: dict[str, dict[str, Path] | None],
) -> Path | None:
    expected_lower = expected_sha256.strip().lower()

    def _matches(candidate_path: Path) -> bool:
        if not candidate_path.is_file():
            return False
        if is_forbidden_derived_image_path(candidate_path, overlay_path=overlay_path):
            return False
        if not expected_lower:
            return True
        try:
            return compute_file_sha256(candidate_path).lower() == expected_lower
        except OSError:
            return False

    # 1. Ruta original registrada en manifest.json
    if recorded_source_path:
        p_rec = Path(recorded_source_path)
        if _matches(p_rec):
            return p_rec.resolve()

    # 2. Búsqueda rápida por relative_path / filename dentro de source_dirs
    for sdir in source_dirs:
        for rel_candidate in (sdir / relative_path, sdir / filename):
            if _matches(rel_candidate):
                return rel_candidate.resolve()

    # 3. Búsqueda exhaustiva por SHA-256 en source_dirs (tolera renombrados o subcarpetas)
    if source_dirs and expected_lower:
        if lazy_sha_index_holder["index"] is None:
            lazy_sha_index_holder["index"] = _build_sha256_index(source_dirs)
        found = lazy_sha_index_holder["index"].get(expected_lower)
        if found is not None and not is_forbidden_derived_image_path(found, overlay_path=overlay_path):
            return found

    return None


def load_candidates_from_run(
    run_or_manifest_path: str | Path,
    *,
    source_dirs: Sequence[str | Path] | None = None,
) -> tuple[str, list[FeedbackCandidate]]:
    """Carga candidatos de verificación desde una corrida inmutable de tesa_inspect (manifest.json)."""
    manifest_path, run_dir = _resolve_manifest_and_run_dir(run_or_manifest_path)
    manifest = InspectionRunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    resolved_source_dirs = [Path(d).resolve() for d in (source_dirs or [])]
    lazy_index: dict[str, dict[str, Path] | None] = {"index": None}
    overlays_dir = run_dir / "overlays"

    candidates: list[FeedbackCandidate] = []
    for res in manifest.results:
        overlay_path: Path | None = None
        if res.overlay_filename:
            ov_cand = overlays_dir / res.overlay_filename
            if ov_cand.is_file():
                overlay_path = ov_cand.resolve()

        clean_source = _try_resolve_clean_source(
            recorded_source_path=res.source_path,
            relative_path=res.relative_path,
            filename=res.filename,
            expected_sha256=res.sha256,
            overlay_path=overlay_path,
            source_dirs=resolved_source_dirs,
            lazy_sha_index_holder=lazy_index,
        )

        candidates.append(
            FeedbackCandidate(
                run_id=manifest.run_id,
                image_id=res.image_id,
                filename=res.filename,
                relative_path=res.relative_path,
                sha256=res.sha256.lower(),
                source_image_path=clean_source,
                overlay_path=overlay_path,
                predicted_positive=bool(res.ml_prediction.predicted_positive),
                probability_crack=float(res.ml_prediction.probability_crack),
                cracks_count=len(res.cracks),
                governing_priority=res.governing_priority.label,
                existing_review_status=res.review_status.value,
                existing_notes=res.inspector_notes or res.metadata.inspector_notes,
                run_dir=run_dir,
            )
        )
    return manifest.run_id, candidates


def load_candidates_from_artifacts(
    artifacts: Sequence[SingleImageArtifacts],
    *,
    run_id: str = "sesion_activa",
    run_dir: str | Path | None = None,
) -> list[FeedbackCandidate]:
    """Construye candidatos directamente desde artefactos en memoria (p. ej. tras Paso 4 o Paso 5 en GUI)."""
    overlays_dir = (Path(run_dir).resolve() / "overlays") if run_dir is not None else None
    candidates: list[FeedbackCandidate] = []
    for art in artifacts:
        res = art.result
        overlay_path: Path | None = None
        if overlays_dir is not None and res.overlay_filename:
            ov_cand = overlays_dir / res.overlay_filename
            if ov_cand.is_file():
                overlay_path = ov_cand.resolve()

        candidates.append(
            FeedbackCandidate(
                run_id=run_id,
                image_id=res.image_id,
                filename=res.filename,
                relative_path=res.relative_path,
                sha256=res.sha256.lower(),
                source_image_path=art.source_path.resolve(),
                overlay_path=overlay_path,
                predicted_positive=bool(res.ml_prediction.predicted_positive),
                probability_crack=float(res.ml_prediction.probability_crack),
                cracks_count=len(res.cracks),
                governing_priority=res.governing_priority.label,
                existing_review_status=res.review_status.value,
                existing_notes=res.inspector_notes or res.metadata.inspector_notes,
                run_dir=Path(run_dir).resolve() if run_dir is not None else None,
            )
        )
    return candidates


def load_candidates_from_directory(
    input_dir: str | Path,
    *,
    run_id: str = "lote_directo",
) -> list[FeedbackCandidate]:
    """Carga imágenes limpias desde una carpeta (excluyendo overlays/masks) cuando no existe manifest.json."""
    root = Path(input_dir).resolve()
    paths = [p for p in discover_images([root]) if not is_forbidden_derived_image_path(p)]
    candidates: list[FeedbackCandidate] = []
    for idx, img_path in enumerate(paths, start=1):
        sha = compute_file_sha256(img_path).lower()
        try:
            rel = str(img_path.relative_to(root)).replace("\\", "/")
        except ValueError:
            rel = img_path.name
        candidates.append(
            FeedbackCandidate(
                run_id=run_id,
                image_id=f"IMG-{idx:03d}_{sha[:8]}",
                filename=img_path.name,
                relative_path=rel,
                sha256=sha,
                source_image_path=img_path,
                overlay_path=None,
                predicted_positive=False,
                probability_crack=None,
                cracks_count=0,
                governing_priority="",
            )
        )
    return candidates


class FeedbackSession:
    """Orquesta la verificación humana por lote y la retroalimentación hacia feedback_dataset/."""

    def __init__(
        self,
        candidates: Sequence[FeedbackCandidate],
        store: FeedbackDatasetStore,
        *,
        run_id: str = "",
        taxonomy: PathologyTaxonomy | None = None,
    ) -> None:
        self.candidates: list[FeedbackCandidate] = list(candidates)
        self.store = store
        self.run_id = run_id or (self.candidates[0].run_id if self.candidates else "")
        self.taxonomy = taxonomy or store.taxonomy

    @classmethod
    def from_run(
        cls,
        run_or_manifest_path: str | Path,
        dataset_dir: str | Path = "feedback_dataset",
        *,
        source_dirs: Sequence[str | Path] | None = None,
        taxonomy: PathologyTaxonomy | None = None,
    ) -> "FeedbackSession":
        tax = taxonomy or PathologyTaxonomy()
        run_id, candidates = load_candidates_from_run(run_or_manifest_path, source_dirs=source_dirs)
        store = FeedbackDatasetStore(dataset_dir=dataset_dir, taxonomy=tax)
        return cls(candidates, store, run_id=run_id, taxonomy=tax)

    @classmethod
    def from_artifacts(
        cls,
        artifacts: Sequence[SingleImageArtifacts],
        dataset_dir: str | Path = "feedback_dataset",
        *,
        run_id: str = "sesion_activa",
        run_dir: str | Path | None = None,
        taxonomy: PathologyTaxonomy | None = None,
    ) -> "FeedbackSession":
        tax = taxonomy or PathologyTaxonomy()
        candidates = load_candidates_from_artifacts(artifacts, run_id=run_id, run_dir=run_dir)
        store = FeedbackDatasetStore(dataset_dir=dataset_dir, taxonomy=tax)
        return cls(candidates, store, run_id=run_id, taxonomy=tax)

    @classmethod
    def from_directory(
        cls,
        input_dir: str | Path,
        dataset_dir: str | Path = "feedback_dataset",
        *,
        run_id: str = "lote_directo",
        taxonomy: PathologyTaxonomy | None = None,
    ) -> "FeedbackSession":
        tax = taxonomy or PathologyTaxonomy()
        candidates = load_candidates_from_directory(input_dir, run_id=run_id)
        store = FeedbackDatasetStore(dataset_dir=dataset_dir, taxonomy=tax)
        return cls(candidates, store, run_id=run_id, taxonomy=tax)

    def pending_candidates(self) -> list[FeedbackCandidate]:
        return [c for c in self.candidates if not self.store.has_sha256(c.sha256)]

    def find_candidate(
        self,
        *,
        sha256: str | None = None,
        image_id: str | None = None,
        filename: str | None = None,
        relative_path: str | None = None,
    ) -> FeedbackCandidate:
        if sha256:
            sha_l = sha256.strip().lower()
            matches = [c for c in self.candidates if c.sha256.lower() == sha_l]
            if not matches:
                raise KeyError(
                    f"El SHA-256 '{sha_l}' no corresponde a ninguna fotografía de esta corrida "
                    "(se bloquea el fallback por nombre para evitar etiquetar una imagen distinta)."
                )
            if len(matches) == 1:
                return matches[0]
            if image_id:
                iid = image_id.strip()
                sub = [c for c in matches if c.image_id == iid]
                if sub:
                    return sub[0]
            if relative_path:
                rel_n = relative_path.strip().replace("\\", "/")
                sub = [c for c in matches if c.relative_path.replace("\\", "/") == rel_n]
                if sub:
                    return sub[0]
            if filename:
                fn_n = filename.strip()
                sub = [c for c in matches if c.filename == fn_n]
                if sub:
                    return sub[0]
            return matches[0]

        if image_id:
            iid = image_id.strip()
            matches = [c for c in self.candidates if c.image_id == iid]
            if len(matches) == 1:
                return matches[0]
            if not matches:
                raise KeyError(
                    f"No se encontró image_id='{iid}' en esta corrida."
                )
        if relative_path:
            rel = relative_path.strip().replace("\\", "/")
            matches = [c for c in self.candidates if c.relative_path.replace("\\", "/") == rel]
            if len(matches) == 1:
                return matches[0]
        if filename:
            fn = filename.strip()
            matches = [c for c in self.candidates if c.filename == fn]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(
                    f"Nombre de archivo ambiguo '{fn}' ({len(matches)} coincidencias en la corrida). "
                    "Especifique 'sha256' o 'image_id'."
                )
        raise KeyError(
            f"No se encontró candidato en la sesión (sha256={sha256!r}, image_id={image_id!r}, filename={filename!r})."
        )

    def verify_candidate(
        self,
        candidate: FeedbackCandidate | str,
        decision: FeedbackDecisionInput,
        *,
        on_duplicate: Literal["skip", "update", "error"] = "skip",
    ) -> FeedbackWriteResult:
        if isinstance(candidate, str):
            cand = self.find_candidate(sha256=candidate) if len(candidate) == 64 else self._find_by_any_key(candidate)
        else:
            cand = candidate
        return self.store.record_feedback(cand, decision, on_duplicate=on_duplicate)

    def _find_by_any_key(self, key: str) -> FeedbackCandidate:
        for kw in ({"image_id": key}, {"sha256": key}, {"relative_path": key}, {"filename": key}):
            try:
                return self.find_candidate(**kw)
            except KeyError:
                continue
        raise KeyError(f"Candidato no encontrado para la clave: '{key}'.")

    def export_verification_template_csv(self, output_csv: str | Path) -> Path:
        """Exporta una plantilla CSV con todas las imágenes de la corrida para verificación offline."""
        out_path = Path(output_csv).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=TEMPLATE_CSV_COLUMNS)
            writer.writeheader()
            for cand in self.candidates:
                existing = self.store.get_record(cand.sha256)
                writer.writerow(
                    {
                        "image_id": cand.image_id,
                        "filename": cand.filename,
                        "relative_path": cand.relative_path,
                        "sha256": cand.sha256,
                        "modelo_predijo_fisura": "SI" if cand.predicted_positive else "NO",
                        "probabilidad_modelo": (
                            f"{cand.probability_crack:.4f}" if cand.probability_crack is not None else ""
                        ),
                        "fisuras_detectadas": str(cand.cracks_count),
                        "prioridad_modelo": cand.governing_priority,
                        "verifica": existing.verifica.value if existing else "",
                        "tipo_patologia": existing.pathologies_csv if existing else "",
                        "etiqueta_falso_positivo": existing.false_positive_tags_csv if existing else "",
                        "notas": existing.notes if existing else cand.existing_notes,
                    }
                )
        return out_path

    def apply_answers_from_csv(
        self,
        answers_csv: str | Path,
        *,
        inspector_name: str = "",
        on_duplicate: Literal["skip", "update", "error"] = "skip",
        allow_custom_pathology: bool = False,
    ) -> BatchApplySummary:
        """Aplica en lote las respuestas humanas de un CSV (plantilla completada)."""
        csv_path = Path(answers_csv).resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"Archivo de respuestas CSV no encontrado: {csv_path}")

        summary = BatchApplySummary()
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            first_line = fh.readline()
            if not first_line.strip():
                raise ValueError(f"El archivo CSV está vacío: {csv_path}")
            delimiter = _detect_answers_csv_delimiter(first_line)
            fh.seek(0)
            reader = csv.DictReader(fh, delimiter=delimiter)
            norm_headers = {_normalize_field_key(h) for h in (reader.fieldnames or []) if h}
            if "verifica" not in norm_headers:
                raise ValueError(
                    "El archivo CSV no contiene la columna requerida 'verifica' "
                    "(verifique el delimitador y los encabezados del archivo)."
                )

            for row_num, raw_row in enumerate(reader, start=2):
                extra_cols = raw_row.get(None)
                if extra_cols:
                    summary.errors.append(
                        f"Fila {row_num}: columnas extra inesperadas ({extra_cols!r}). "
                        "Si incluyó comas o delimitadores en notas/patologías, encierre el campo entre comillas."
                    )
                    continue

                row: dict[str, str] = {}
                for k, v in raw_row.items():
                    if k is None:
                        continue
                    norm_k = _normalize_field_key(k)
                    if not norm_k:
                        continue
                    row[norm_k] = ("" if v is None else str(v)).strip()

                raw_verifica = row.get("verifica", "")
                if not raw_verifica:
                    summary.skipped_blank += 1
                    continue
                try:
                    cand = self.find_candidate(
                        sha256=row.get("sha256") or None,
                        image_id=row.get("image_id") or None,
                        relative_path=row.get("relative_path") or None,
                        filename=(
                            row.get("filename")
                            or row.get("original_filename")
                            or row.get("archivo")
                            or row.get("nombre_archivo")
                            or None
                        ),
                    )
                    verifica = VerificationDecision.parse(raw_verifica)
                    pat_str = (
                        row.get("tipo_patologia")
                        or row.get("tipo_de_patologia")
                        or row.get("pathologies")
                        or row.get("patologias")
                        or row.get("patologia")
                        or ""
                    )
                    fp_str = (
                        row.get("etiqueta_falso_positivo")
                        or row.get("etiquetas_falso_positivo")
                        or row.get("falso_positivo")
                        or row.get("false_positive_tags")
                        or ""
                    )
                    notes = row.get("notas") or row.get("notes") or row.get("observaciones") or ""
                    row_inspector = (
                        row.get("inspector_name")
                        or row.get("inspector")
                        or row.get("verificador")
                        or inspector_name
                    )

                    decision = FeedbackDecisionInput(
                        verifica=verifica,
                        pathologies=parse_pathology_input(pat_str),
                        false_positive_tags=parse_pathology_input(fp_str),
                        inspector_name=row_inspector,
                        notes=notes,
                        allow_custom_pathology=allow_custom_pathology,
                    )
                    res = self.verify_candidate(cand, decision, on_duplicate=on_duplicate)
                    if res.action == "created":
                        summary.created += 1
                    elif res.action == "updated":
                        summary.updated += 1
                    else:
                        summary.skipped_duplicate += 1
                except Exception as exc:
                    summary.errors.append(f"Fila {row_num}: {exc}")
        return summary

    def apply_answers_from_json(
        self,
        answers_json: str | Path,
        *,
        inspector_name: str = "",
        on_duplicate: Literal["skip", "update", "error"] = "skip",
        allow_custom_pathology: bool = False,
    ) -> BatchApplySummary:
        """Aplica en lote respuestas humanas desde un archivo JSON (lista de objetos o {'answers': [...]})."""
        json_path = Path(answers_json).resolve()
        if not json_path.is_file():
            raise FileNotFoundError(f"Archivo de respuestas JSON no encontrado: {json_path}")

        raw_payload = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(raw_payload, dict) and isinstance(raw_payload.get("answers"), list):
            items = raw_payload["answers"]
        elif isinstance(raw_payload, list):
            items = raw_payload
        else:
            raise ValueError("Formato JSON inválido: se esperaba una lista de respuestas o {'answers': [...]}.")

        summary = BatchApplySummary()
        for idx, entry in enumerate(items, start=1):
            if not isinstance(entry, dict):
                summary.errors.append(f"Elemento {idx}: se esperaba un objeto JSON.")
                continue
            norm_entry = {_normalize_field_key(str(k)): v for k, v in entry.items()}
            raw_v_val = norm_entry.get("verifica")
            raw_verifica = "" if raw_v_val is None else str(raw_v_val).strip()
            if not raw_verifica:
                summary.skipped_blank += 1
                continue
            try:
                cand = self.find_candidate(
                    sha256=_as_optional_str(norm_entry.get("sha256")),
                    image_id=_as_optional_str(norm_entry.get("image_id")),
                    relative_path=_as_optional_str(norm_entry.get("relative_path")),
                    filename=(
                        _as_optional_str(norm_entry.get("filename"))
                        or _as_optional_str(norm_entry.get("original_filename"))
                        or _as_optional_str(norm_entry.get("archivo"))
                        or _as_optional_str(norm_entry.get("nombre_archivo"))
                    ),
                )
                verifica = VerificationDecision.parse(raw_verifica)
                raw_pats = (
                    norm_entry.get("tipo_patologia")
                    or norm_entry.get("tipo_de_patologia")
                    or norm_entry.get("pathologies")
                    or norm_entry.get("patologias")
                    or norm_entry.get("patologia")
                )
                raw_fp = (
                    norm_entry.get("etiqueta_falso_positivo")
                    or norm_entry.get("etiquetas_falso_positivo")
                    or norm_entry.get("falso_positivo")
                    or norm_entry.get("false_positive_tags")
                )
                row_inspector = (
                    _as_optional_str(norm_entry.get("inspector_name"))
                    or _as_optional_str(norm_entry.get("inspector"))
                    or _as_optional_str(norm_entry.get("verificador"))
                    or inspector_name
                )
                notes_val = (
                    norm_entry.get("notas")
                    or norm_entry.get("notes")
                    or norm_entry.get("observaciones")
                    or ""
                )
                decision = FeedbackDecisionInput(
                    verifica=verifica,
                    pathologies=parse_pathology_input(raw_pats),
                    false_positive_tags=parse_pathology_input(raw_fp),
                    inspector_name=row_inspector,
                    notes="" if notes_val is None else str(notes_val),
                    allow_custom_pathology=allow_custom_pathology,
                )
                res = self.verify_candidate(cand, decision, on_duplicate=on_duplicate)
                if res.action == "created":
                    summary.created += 1
                elif res.action == "updated":
                    summary.updated += 1
                else:
                    summary.skipped_duplicate += 1
            except Exception as exc:
                summary.errors.append(f"Elemento {idx}: {exc}")
        return summary

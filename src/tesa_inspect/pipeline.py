"""Orquestador determinista de 7 etapas (cero globals) para inspección, metrología y reporte."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from tesa_inspect import __version__
from tesa_inspect.calibration.aruco_board import (
    build_aruco_inspection_roi_mask,
    detect_and_rectify_aruco_frame,
)
from tesa_inspect.calibration.uncertainty import compute_uncertainty_budget
from tesa_inspect.io.image_loader import LoadedImage, compute_image_qa, load_image
from tesa_inspect.io.run_store import RunStore
from tesa_inspect.metrology.instances import RawCrackInstance, extract_crack_instances
from tesa_inspect.reporting.overlays import render_inspection_overlay
from tesa_inspect.reporting.pdf_reportlab import generate_pdf_report
from tesa_inspect.reporting.tabular import export_tabular_reports
from tesa_inspect.resources import load_default_config
from tesa_inspect.schemas import (
    CalibrationMode,
    CalibrationResult,
    CrackInstance,
    CrackMetricsMm,
    ImageInspectionResult,
    ImageMetadata,
    InspectionRunManifest,
    ModelCard,
    NormativeContext,
    PriorityLevel,
    ProjectInfo,
    ReviewStatus,
)
from tesa_inspect.standards.evaluator import evaluate_crack_against_standards
from tesa_inspect.standards.guidance import (
    compute_crack_priority,
    compute_image_governing_priority,
    generate_repair_recommendations,
    generate_structural_hypotheses,
)
from tesa_inspect.standards.registry import StandardRegistry
from tesa_inspect.vision.inference_onnx import (
    OnnxInspectionEngine,
    VisionOutput,
    run_classic_vision_fallback,
)


@dataclass
class SingleImageArtifacts:
    """Resultado completo y artefactos en memoria para una fotografía individual."""

    result: ImageInspectionResult
    source_path: Path
    analyzed_rgb: np.ndarray
    overlay_rgb: np.ndarray
    binary_mask: np.ndarray
    prob_map: np.ndarray
    raw_instances: list[RawCrackInstance]


@dataclass
class BatchRunOutput:
    """Entregables completos de una corrida inmutable."""

    manifest: InspectionRunManifest
    run_store: RunStore
    pdf_path: Path
    xlsx_path: Path
    csv_path: Path
    manifest_path: Path
    zip_path: Path


def _pick_governing_width_px(metrics_px, metric_name: str) -> float:
    if metric_name == "p95":
        return float(metrics_px.width_p95_px)
    if metric_name == "max_no_junctions":
        return float(metrics_px.width_max_no_junctions_px)
    return float(metrics_px.width_p98_px)


def compute_summary_kpis(results: list[ImageInspectionResult]) -> dict[str, object]:
    """Calcula KPIs agregados estrictamente consistentes entre sí (excluyendo hallazgos descartados)."""
    active_cracks_per_img = [
        []
        if r.review_status == ReviewStatus.DESCARTADA
        else [c for c in r.cracks if c.review_status != ReviewStatus.DESCARTADA]
        for r in results
    ]
    images_with_cracks = sum(1 for crks in active_cracks_per_img if len(crks) > 0)
    total_cracks = sum(len(crks) for crks in active_cracks_per_img)
    discarded_images = sum(1 for r in results if r.review_status == ReviewStatus.DESCARTADA)
    discarded_cracks = sum(
        len(r.cracks) if r.review_status == ReviewStatus.DESCARTADA else sum(1 for c in r.cracks if c.review_status == ReviewStatus.DESCARTADA)
        for r in results
    )
    widths_mm = [
        c.metrics_mm.governing_width_mm
        for crks in active_cracks_per_img
        for c in crks
        if c.metrics_mm is not None
    ]
    return {
        "total_images": len(results),
        "images_with_cracks": images_with_cracks,
        "total_crack_instances": total_cracks,
        "discarded_images": discarded_images,
        "discarded_cracks": discarded_cracks,
        "max_governing_width_mm": round(max(widths_mm), 4) if widths_mm else None,
        "priority_sin_hallazgos": sum(1 for r in results if r.governing_priority == PriorityLevel.SIN_HALLAZGOS),
        "priority_baja": sum(1 for r in results if r.governing_priority == PriorityLevel.BAJA),
        "priority_media": sum(1 for r in results if r.governing_priority == PriorityLevel.MEDIA),
        "priority_alta": sum(1 for r in results if r.governing_priority == PriorityLevel.ALTA),
        "unscaled_images": sum(1 for r in results if r.calibration.px_per_mm_effective is None),
    }


class InspectionPipeline:
    """Pipeline determinista de 7 etapas: Ingesta -> Calibración -> Visión -> Instancias -> Metrología -> Normas -> Reporte."""

    def __init__(
        self,
        *,
        registry: StandardRegistry | None = None,
        onnx_engine: OnnxInspectionEngine | None = None,
        config: dict[str, object] | None = None,
    ) -> None:
        self.registry = registry or StandardRegistry()
        self.onnx_engine = onnx_engine
        self.config = config if config is not None else load_default_config()

    @property
    def model_card(self) -> ModelCard:
        if self.onnx_engine is not None:
            return self.onnx_engine.model_card
        return ModelCard()

    def validate_normative_context(
        self,
        normative_context: NormativeContext,
        *,
        metadata: ImageMetadata | None = None,
    ) -> None:
        """Valida estrictamente el contexto normativo y overrides incluso cuando no hay fisuras ni escala."""
        targets = [normative_context.primary_standard]
        if (
            normative_context.secondary_standard is not None
            and normative_context.secondary_standard != normative_context.primary_standard
        ):
            targets.append(normative_context.secondary_standard)
        aci_ov = metadata.exposure_override_aci if metadata is not None else None
        ec2_ov = metadata.exposure_override_ec2 if metadata is not None else None
        for sid in targets:
            self.registry.resolve_limit(
                sid,
                normative_context,
                aci_exposure_override=aci_ov,
                ec2_exposure_override=ec2_ov,
            )

    def build_crack_instances(
        self,
        raw_instances: list[RawCrackInstance],
        *,
        calibration: CalibrationResult,
        normative_context: NormativeContext,
        metadata: ImageMetadata,
        vision_out: VisionOutput,
    ) -> list[CrackInstance]:
        """Convierte instancias geométricas en objetos CrackInstance con métricas mm, GUM, dictamen y prioridad."""
        met_cfg = self.config.get("metrology", {}) if isinstance(self.config.get("metrology"), dict) else {}
        min_px_hard = float(met_cfg.get("min_px_per_limit_hard", 3.0))
        min_px_rec = float(met_cfg.get("min_px_per_limit_recommended", 5.0))
        u_seg_px = float(met_cfg.get("default_u_seg_px", 0.50))
        u_opt_rel = float(met_cfg.get("default_u_opt_rel", 0.010))

        effective_activity = metadata.crack_activity or normative_context.crack_activity
        metric_name = normative_context.governing_width_metric

        cracks: list[CrackInstance] = []
        for raw in raw_instances:
            m_px = raw.metrics_px
            px_per_mm = calibration.px_per_mm_effective

            if px_per_mm is not None and px_per_mm > 0.0:
                gov_px = _pick_governing_width_px(m_px, metric_name)
                metrics_mm: CrackMetricsMm | None = CrackMetricsMm(
                    length_mm=round(m_px.length_px / px_per_mm, 3),
                    width_mean_mm=round(m_px.width_mean_px / px_per_mm, 4),
                    width_p95_mm=round(m_px.width_p95_px / px_per_mm, 4),
                    width_p98_mm=round(m_px.width_p98_px / px_per_mm, 4),
                    width_max_no_junctions_mm=round(m_px.width_max_no_junctions_px / px_per_mm, 4),
                    governing_width_mm=round(gov_px / px_per_mm, 4),
                    governing_metric_name=metric_name,
                )
                uncertainty = compute_uncertainty_budget(
                    max(gov_px, 0.5),
                    px_per_mm,
                    calibration,
                    u_seg_px=u_seg_px,
                    u_opt_rel=u_opt_rel,
                )
            else:
                metrics_mm = None
                uncertainty = None

            assessments = evaluate_crack_against_standards(
                self.registry,
                normative_context,
                calibration=calibration,
                metrics_mm=metrics_mm,
                uncertainty=uncertainty,
                aci_exposure_override=metadata.exposure_override_aci,
                ec2_exposure_override=metadata.exposure_override_ec2,
                min_px_hard=min_px_hard,
                min_px_recommended=min_px_rec,
            )

            priority = compute_crack_priority(
                assessments,
                metrics_mm=metrics_mm,
                ml_prediction=vision_out.ml_prediction,
                crack_activity=effective_activity,
            )
            hypotheses = generate_structural_hypotheses(
                metadata.element_type,
                m_px.orientation_label,
                m_px.pattern_type,
            )
            recommendations = generate_repair_recommendations(
                effective_activity,
                assessments,
                priority,
            )

            cracks.append(
                CrackInstance(
                    crack_id=raw.crack_id,
                    bbox_px=raw.bbox_px,
                    metrics_px=m_px,
                    metrics_mm=metrics_mm,
                    uncertainty_budget=uncertainty,
                    assessments=assessments,
                    priority=priority,
                    hypotheses=hypotheses,
                    recommendations=recommendations,
                )
            )
        return cracks

    def inspect_single_image(
        self,
        image_path: str | Path,
        normative_context: NormativeContext,
        *,
        metadata: ImageMetadata | None = None,
        calibration_override: CalibrationResult | None = None,
        try_aruco: bool = False,
        aruco_frame_mm: float = 250.0,
        aruco_marker_mm: float = 30.0,
        aruco_dict: str = "DICT_4X4_50",
        index: int = 1,
        base_dir: Path | None = None,
    ) -> SingleImageArtifacts:
        """Ejecuta las etapas 1 a 6 sobre una fotografía sin deformación previa."""
        meta = metadata or ImageMetadata()
        self.validate_normative_context(normative_context, metadata=meta)

        # Etapa 1: Ingesta en resolución nativa + EXIF + SHA-256 + QA
        loaded: LoadedImage = load_image(image_path, base_dir=base_dir, index=index)
        analyzed_rgb = loaded.rgb
        qa = loaded.qa

        # Etapa 2: Calibración espacial individual (manual, ArUco multi-marcador o sin escala)
        if calibration_override is not None:
            calibration = calibration_override
        elif try_aruco:
            analyzed_rgb, calibration = detect_and_rectify_aruco_frame(
                loaded.rgb,
                frame_size_mm=aruco_frame_mm,
                marker_size_mm=aruco_marker_mm,
                dict_name=aruco_dict,
            )
            if calibration.rectified_perspective:
                qa = compute_image_qa(analyzed_rgb, orig_size=(loaded.qa.width_orig, loaded.qa.height_orig))
        else:
            calibration = CalibrationResult(mode=CalibrationMode.UNSCALED, px_per_mm_effective=None)

        pipe_cfg = self.config.get("pipeline", {}) if isinstance(self.config.get("pipeline"), dict) else {}
        vis_cfg = self.config.get("vision", {}) if isinstance(self.config.get("vision"), dict) else {}
        min_area = int(pipe_cfg.get("min_crack_area_px", 15))
        min_len = float(pipe_cfg.get("min_crack_length_px", 10.0))
        min_branch = float(pipe_cfg.get("min_branch_length_px", 6.0))
        j_factor = float(pipe_cfg.get("junction_exclusion_factor", 1.5))
        coh_thr = float(pipe_cfg.get("coherence_threshold", 0.30))

        # Máscara de ventana abierta ArUco (excluye los 4 marcadores negros de las esquinas)
        aruco_roi_mask = build_aruco_inspection_roi_mask(analyzed_rgb.shape[:2], calibration)

        # Etapa 3: Inferencia ONNX (tiling/segmentación) o fallback clásico multiescala
        if self.onnx_engine is not None:
            vision_out = self.onnx_engine.predict(
                analyzed_rgb,
                roi_mask=aruco_roi_mask,
                tile_overlap=float(vis_cfg.get("tile_overlap", 0.50)),
                roi_prob_threshold=float(vis_cfg.get("roi_prob_threshold", 0.35)),
                min_area_px=min_area,
            )
        else:
            vision_out = run_classic_vision_fallback(
                analyzed_rgb,
                roi_mask=aruco_roi_mask,
                min_area_px=min_area,
                contrast_floor=float(vis_cfg.get("classic_contrast_floor", 14.0)),
            )

        # Etapa 4 y 5: Extracción multi-fisura y metrología geométrica sub-píxel
        raw_instances = extract_crack_instances(
            vision_out.binary_mask,
            prob_map=vision_out.prob_map if vision_out.use_prob_for_width else None,
            min_area_px=min_area,
            min_length_px=min_len,
            min_branch_length_px=min_branch,
            junction_exclusion_factor=j_factor,
            coherence_threshold=coh_thr,
        )

        # Etapa 6: Conversión métrica, GUM, Motor normativo ISO 14253-1 y prioridad unificada
        cracks = self.build_crack_instances(
            raw_instances,
            calibration=calibration,
            normative_context=normative_context,
            metadata=meta,
            vision_out=vision_out,
        )
        governing_priority = compute_image_governing_priority(cracks, vision_out.ml_prediction)

        # Renderizado de overlay anotado
        overlay_rgb = render_inspection_overlay(analyzed_rgb, raw_instances, cracks, calibration)

        result = ImageInspectionResult(
            image_id=loaded.image_id,
            filename=loaded.filename,
            relative_path=loaded.relative_path,
            sha256=loaded.sha256,
            source_path=str(loaded.source_path),
            metadata=meta,
            qa=qa,
            calibration=calibration,
            ml_prediction=vision_out.ml_prediction,
            cracks=cracks,
            governing_priority=governing_priority,
            inspector_notes=meta.inspector_notes,
        )
        return SingleImageArtifacts(
            result=result,
            source_path=loaded.source_path,
            analyzed_rgb=analyzed_rgb,
            overlay_rgb=overlay_rgb,
            binary_mask=vision_out.binary_mask,
            prob_map=vision_out.prob_map,
            raw_instances=raw_instances,
        )

    def export_run(
        self,
        artifacts_list: list[SingleImageArtifacts],
        project: ProjectInfo,
        output_root: str | Path = "runs",
    ) -> BatchRunOutput:
        """Etapa 7: Persiste carpeta inmutable, overlays, PDF ReportLab, XLSX/CSV, manifest.json y ZIP limpio."""
        store = RunStore(root_dir=output_root)
        results: list[ImageInspectionResult] = []
        src_paths: dict[str, Path] = {}

        for art in artifacts_list:
            ov_path = store.save_overlay(art.result.image_id, art.overlay_rgb)
            mk_path = store.save_mask(art.result.image_id, art.binary_mask)
            pm_path = store.save_probmap(art.result.image_id, art.prob_map)
            art.result.overlay_filename = ov_path.name
            art.result.mask_filename = mk_path.name
            art.result.probmap_filename = pm_path.name
            results.append(art.result)
            src_paths[art.result.image_id] = art.source_path

        manifest = InspectionRunManifest(
            run_id=store.run_id,
            software_version=__version__,
            project=project,
            model_card=self.model_card,
            results=results,
            summary_kpis=compute_summary_kpis(results),
        )

        xlsx_path, csv_path = export_tabular_reports(manifest, store.run_dir)
        store.register_artifact(xlsx_path)
        store.register_artifact(csv_path)

        pdf_path = generate_pdf_report(
            manifest,
            store.run_dir / f"informe_{store.run_id}.pdf",
            overlays_dir=store.overlays_dir,
            source_image_paths=src_paths,
        )
        store.register_artifact(pdf_path)

        manifest_path = store.save_manifest(manifest)
        zip_path = store.create_clean_zip()

        return BatchRunOutput(
            manifest=manifest,
            run_store=store,
            pdf_path=pdf_path,
            xlsx_path=xlsx_path,
            csv_path=csv_path,
            manifest_path=manifest_path,
            zip_path=zip_path,
        )

    def run_batch(
        self,
        image_paths: Sequence[str | Path],
        project: ProjectInfo,
        output_root: str | Path = "runs",
        *,
        metadata_by_path: dict[Path, ImageMetadata] | None = None,
        calibration_by_path: dict[Path, CalibrationResult] | None = None,
        try_aruco: bool = False,
        aruco_frame_mm: float = 250.0,
        aruco_marker_mm: float = 30.0,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> BatchRunOutput:
        """Ejecuta el flujo completo de 7 etapas sobre un lote (incluso vacío [])."""
        self.validate_normative_context(project.normative_context)
        meta_map = metadata_by_path or {}
        cal_map = calibration_by_path or {}
        artifacts: list[SingleImageArtifacts] = []
        total = len(image_paths)

        for idx, raw_p in enumerate(image_paths, start=1):
            p = Path(raw_p).resolve()
            if progress_cb is not None:
                progress_cb(idx, total, p.name)
            art = self.inspect_single_image(
                p,
                project.normative_context,
                metadata=meta_map.get(p),
                calibration_override=cal_map.get(p),
                try_aruco=try_aruco,
                aruco_frame_mm=aruco_frame_mm,
                aruco_marker_mm=aruco_marker_mm,
                index=idx,
            )
            artifacts.append(art)

        return self.export_run(artifacts, project, output_root=output_root)

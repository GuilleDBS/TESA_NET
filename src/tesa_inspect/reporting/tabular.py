"""Exportación tabular XLSX (múltiples hojas) y CSV UTF-8-SIG indexados por image_id + crack_id."""

from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from tesa_inspect.schemas import InspectionRunManifest

HEADER_FILL = PatternFill(start_color="4A1D34", end_color="4A1D34", fill_type="solid")
HEADER_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Arial", size=9, color="1F2937")


def _style_sheet(ws) -> None:
    ws.freeze_panes = "A2"
    for col_idx in range(1, ws.max_column + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        max_len = len(str(cell.value or ""))
        for row_idx in range(2, ws.max_row + 1):
            body_cell = ws.cell(row=row_idx, column=col_idx)
            body_cell.font = BODY_FONT
            body_cell.alignment = Alignment(vertical="top", wrap_text=True)
            val_len = len(str(body_cell.value or ""))
            if val_len > max_len:
                max_len = val_len
        ws.column_dimensions[get_column_letter(col_idx)].width = min(46, max(12, max_len + 3))


def export_tabular_reports(
    manifest: InspectionRunManifest,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Genera resumen_inspeccion.xlsx y detalle_fisuras.csv con trazabilidad completa."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = out_dir / "resumen_inspeccion.xlsx"
    csv_path = out_dir / "detalle_fisuras.csv"

    wb = Workbook()

    # Hoja 1: Resumen por fotografía
    ws_img = wb.active
    ws_img.title = "Resumen_Imagenes"
    img_headers = [
        "image_id",
        "filename",
        "relative_path",
        "sha256",
        "element_type",
        "location",
        "orig_resolution",
        "analyzed_resolution",
        "calibration_mode",
        "px_per_mm_effective",
        "rectified_perspective",
        "tilt_deg",
        "ml_backend",
        "probability_crack",
        "certainty",
        "is_uncertain",
        "n_cracks",
        "max_governing_width_mm",
        "governing_priority",
        "review_status",
        "qa_flags",
        "inspector_notes",
    ]
    ws_img.append(img_headers)

    for res in manifest.results:
        widths_mm = [c.metrics_mm.governing_width_mm for c in res.cracks if c.metrics_mm is not None]
        max_w_mm = round(max(widths_mm), 4) if widths_mm else None
        ws_img.append(
            [
                res.image_id,
                res.filename,
                res.relative_path,
                res.sha256,
                res.metadata.element_type.value,
                res.metadata.location,
                f"{res.qa.width_orig}x{res.qa.height_orig}",
                f"{res.qa.width_analyzed}x{res.qa.height_analyzed}",
                res.calibration.mode.value,
                res.calibration.px_per_mm_effective,
                res.calibration.rectified_perspective,
                res.calibration.tilt_deg,
                res.ml_prediction.backend,
                res.ml_prediction.probability_crack,
                res.ml_prediction.certainty,
                res.ml_prediction.is_uncertain,
                len(res.cracks),
                max_w_mm,
                res.governing_priority.label,
                res.review_status.value,
                " | ".join(res.qa.flags),
                res.inspector_notes or res.metadata.inspector_notes,
            ]
        )
    _style_sheet(ws_img)

    # Hoja 2: Detalle por instancia de fisura (también se exporta a CSV)
    ws_crk = wb.create_sheet(title="Detalle_Fisuras")
    crk_headers = [
        "image_id",
        "filename",
        "crack_id",
        "element_type",
        "length_px",
        "length_mm",
        "width_mean_px",
        "width_p95_px",
        "width_p98_px",
        "width_max_no_junctions_px",
        "governing_metric",
        "governing_width_mm",
        "U_k2_mm",
        "rel_U_pct",
        "sinuosity",
        "n_branches",
        "n_junctions",
        "orientation_deg",
        "orientation_label",
        "pattern_type",
        "standard_1",
        "exposure_1",
        "limit_1_mm",
        "px_per_limit_1",
        "resolution_validity_1",
        "verdict_1",
        "decompression_alert_1",
        "standard_2",
        "exposure_2",
        "limit_2_mm",
        "verdict_2",
        "priority",
        "review_status",
        "hypotheses",
        "recommendations",
    ]
    ws_crk.append(crk_headers)
    csv_rows: list[list[object]] = []

    for res in manifest.results:
        for c in res.cracks:
            a1 = c.assessments[0] if len(c.assessments) >= 1 else None
            a2 = c.assessments[1] if len(c.assessments) >= 2 else None
            row = [
                res.image_id,
                res.filename,
                c.crack_id,
                res.metadata.element_type.value,
                c.metrics_px.length_px,
                c.metrics_mm.length_mm if c.metrics_mm else None,
                c.metrics_px.width_mean_px,
                c.metrics_px.width_p95_px,
                c.metrics_px.width_p98_px,
                c.metrics_px.width_max_no_junctions_px,
                c.metrics_mm.governing_metric_name if c.metrics_mm else None,
                c.metrics_mm.governing_width_mm if c.metrics_mm else None,
                c.uncertainty_budget.U_k2_mm if c.uncertainty_budget else None,
                c.uncertainty_budget.rel_U_pct if c.uncertainty_budget else None,
                c.metrics_px.sinuosity,
                c.metrics_px.n_branches,
                c.metrics_px.n_junctions,
                c.metrics_px.orientation_deg,
                c.metrics_px.orientation_label,
                c.metrics_px.pattern_type,
                a1.standard_name if a1 else None,
                a1.exposure_or_class if a1 else None,
                a1.limit_mm if a1 else None,
                a1.px_per_limit if a1 else None,
                a1.resolution_validity.value if a1 else None,
                a1.verdict.value if a1 else None,
                a1.decompression_alert if a1 else None,
                a2.standard_name if a2 else None,
                a2.exposure_or_class if a2 else None,
                a2.limit_mm if a2 else None,
                a2.verdict.value if a2 else None,
                c.priority.label,
                c.review_status.value,
                " | ".join(c.hypotheses),
                " | ".join(c.recommendations),
            ]
            ws_crk.append(row)
            csv_rows.append(row)
    _style_sheet(ws_crk)

    # Hoja 3: Metadatos de corrida y trazabilidad normativa
    ws_meta = wb.create_sheet(title="Metadatos_Corrida")
    ws_meta.append(["Campo", "Valor"])
    nc = manifest.project.normative_context
    meta_rows = [
        ("run_id", manifest.run_id),
        ("software_version", manifest.software_version),
        ("created_at_utc", manifest.created_at_utc),
        ("project_name", manifest.project.project_name),
        ("structure_name", manifest.project.structure_name),
        ("inspector_name", manifest.project.inspector_name),
        ("client_name", manifest.project.client_name),
        ("inspection_date", manifest.project.inspection_date),
        ("primary_standard", nc.primary_standard.value),
        ("secondary_standard", nc.secondary_standard.value if nc.secondary_standard else "Ninguna"),
        ("aci_exposure", nc.aci_exposure),
        ("ec2_exposure", nc.ec2_exposure),
        ("concrete_type", nc.concrete_type.value),
        ("tightness_class", nc.tightness_class.value),
        ("ratio_hD_h", nc.ratio_hD_h),
        ("load_state", nc.load_state.value),
        ("crack_activity_default", nc.crack_activity.value),
        ("governing_width_metric", nc.governing_width_metric),
        ("model_name", manifest.model_card.model_name),
        ("model_type", manifest.model_card.model_type),
        ("model_sha256", manifest.model_card.sha256 or "N/A"),
    ]
    for k, v in meta_rows:
        ws_meta.append([k, v])
    _style_sheet(ws_meta)

    wb.save(xlsx_path)

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(crk_headers)
        writer.writerows(csv_rows)

    return xlsx_path, csv_path

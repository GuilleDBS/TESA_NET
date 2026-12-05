"""Generador de informe PDF técnico 100 % Python puro (ReportLab) sin GTK ni desbordamientos."""

from __future__ import annotations

import io
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage, ImageOps
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from tesa_inspect.resources import get_logo_path
from tesa_inspect.schemas import (
    InspectionRunManifest,
    NormativeVerdict,
    PriorityLevel,
    ReviewStatus,
)

# Paleta sobria unificada (gama morado/borgoña oscuro + carbón, sin azul ni naranja)
ACCENT_PRIMARY = colors.HexColor("#4A1D34")
ACCENT_SOFT = colors.HexColor("#F5EEF2")
TEXT_DARK = colors.HexColor("#1F2937")
TEXT_MUTED = colors.HexColor("#4B5563")
BORDER_GRAY = colors.HexColor("#D1D5DB")
CRIMSON = colors.HexColor("#991B1B")
FOREST = colors.HexColor("#166534")
PLUM = colors.HexColor("#6B21A8")

VERDICT_LABELS: dict[NormativeVerdict, str] = {
    NormativeVerdict.DENTRO_LIMITE: "Dentro del valor guía (w + U <= w_lim)",
    NormativeVerdict.ZONA_INCERTIDUMBRE: "Zona de incertidumbre ISO 14253-1 (validar con fisurómetro)",
    NormativeVerdict.SUPERA_LIMITE: "Supera el valor guía (w - U > w_lim)",
    NormativeVerdict.NO_EVALUABLE_SIN_ESCALA: "No evaluable (sin escala calibrada)",
    NormativeVerdict.NO_EVALUABLE_SUBRESOLUCION: "No evaluable (sub-resolución < 3 px/w_lim)",
    NormativeVerdict.NO_DEFINIDO_EN_NORMA: "No definido en Tabla 7.1N (consultar Anexo Nacional)",
    NormativeVerdict.ALERTA_DESCOMPRESION: "ALERTA DE DESCOMPRESIÓN / ESTANQUEIDAD ESTRICTA",
}


def _safe_image_flowable(path: Path, max_w: float, max_h: float, max_embed_side_px: int = 1600) -> RLImage | None:
    """Carga una imagen aplicando transposición EXIF real y acotando el peso incrustado en el PDF."""
    if not path.is_file():
        return None
    with PILImage.open(path) as im:
        im_t = ImageOps.exif_transpose(im).convert("RGB")
        iw, ih = im_t.size
        if iw <= 0 or ih <= 0:
            return None
        if max(iw, ih) > max_embed_side_px:
            im_t.thumbnail((max_embed_side_px, max_embed_side_px), PILImage.Resampling.LANCZOS)
        buf = io.BytesIO()
        im_t.save(buf, format="JPEG", quality=92, optimize=True)
        buf.seek(0)
    scale = min(max_w / float(iw), max_h / float(ih))
    return RLImage(buf, width=iw * scale, height=ih * scale)


def _apa_table_style(header_bg: colors.Color = ACCENT_SOFT) -> TableStyle:
    """Estilo de tabla académica/técnica limpia (solo líneas horizontales, sin bordes verticales)."""
    return TableStyle(
        [
            ("LINEABOVE", (0, 0), (-1, 0), 1.2, ACCENT_PRIMARY),
            ("LINEBELOW", (0, 0), (-1, 0), 0.9, ACCENT_PRIMARY),
            ("LINEBELOW", (0, -1), (-1, -1), 1.0, ACCENT_PRIMARY),
            ("LINEBELOW", (0, 1), (-1, -2), 0.35, BORDER_GRAY),
            ("BACKGROUND", (0, 0), (-1, 0), header_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), ACCENT_PRIMARY),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8.5),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 8.0),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
    )


def _draw_page_chrome(canvas, doc, run_id: str) -> None:
    canvas.saveState()
    page_w, page_h = A4
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawRightString(page_w - 2.2 * cm, page_h - 1.3 * cm, f"Página {doc.page}")
    canvas.drawString(2.2 * cm, 1.2 * cm, f"TESA_NET Inspection Report | Corrida: {run_id}")
    canvas.drawRightString(page_w - 2.2 * cm, 1.2 * cm, "Criterio orientativo ELS — Validar por profesional competente")
    canvas.restoreState()


def generate_pdf_report(
    manifest: InspectionRunManifest,
    output_pdf_path: str | Path,
    *,
    overlays_dir: str | Path | None = None,
    source_image_paths: dict[str, Path] | None = None,
) -> Path:
    """Genera un informe técnico PDF paginado automáticamente con ReportLab."""
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlays_base = Path(overlays_dir) if overlays_dir is not None else out_path.parent / "overlays"
    src_map = source_image_paths or {}

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.2 * cm,
        bottomMargin=2.0 * cm,
        title=f"Informe de Inspección TESA_NET — {manifest.project.project_name}",
        author=manifest.project.inspector_name or "TESA_NET",
    )

    base = getSampleStyleSheet()
    st_title = ParagraphStyle(
        "TesaTitle",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=ACCENT_PRIMARY,
        alignment=TA_LEFT,
        spaceAfter=6,
    )
    st_h2 = ParagraphStyle(
        "TesaH2",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=ACCENT_PRIMARY,
        spaceBefore=10,
        spaceAfter=5,
    )
    st_h3 = ParagraphStyle(
        "TesaH3",
        parent=base["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=TEXT_DARK,
        spaceBefore=8,
        spaceAfter=4,
    )
    st_body = ParagraphStyle(
        "TesaBody",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=9.5,
        leading=13,
        textColor=TEXT_DARK,
        spaceAfter=4,
    )
    st_small = ParagraphStyle(
        "TesaSmall",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.5,
        textColor=TEXT_DARK,
    )
    st_muted = ParagraphStyle(
        "TesaMuted",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.5,
        textColor=TEXT_MUTED,
        alignment=TA_RIGHT,
    )

    story: list[object] = []
    avail_w = A4[0] - 4.4 * cm

    # Encabezado con logotipo opcional
    logo_path = get_logo_path()
    logo_img = _safe_image_flowable(logo_path, max_w=3.2 * cm, max_h=2.4 * cm) if logo_path else None
    title_block = [
        Paragraph("INFORME TÉCNICO DE INSPECCIÓN DE FISURAS EN HORMIGÓN", st_title),
        Paragraph(
            f"<b>Proyecto:</b> {escape(manifest.project.project_name)} &nbsp;|&nbsp; "
            f"<b>Corrida:</b> {escape(manifest.run_id)} &nbsp;|&nbsp; "
            f"<b>Versión:</b> tesa_inspect {escape(manifest.software_version)}",
            st_small,
        ),
    ]
    if logo_img is not None:
        hdr_tbl = Table([[title_block, logo_img]], colWidths=[avail_w - 3.6 * cm, 3.6 * cm])
        hdr_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "RIGHT")]))
        story.append(hdr_tbl)
    else:
        story.extend(title_block)
    story.append(Spacer(1, 0.35 * cm))

    # Tabla de datos de proyecto y marco normativo
    nc = manifest.project.normative_context
    norm_str = nc.primary_standard.value
    if nc.secondary_standard is not None:
        norm_str += f" + {nc.secondary_standard.value} (Modo Dual)"

    proj_rows = [
        ["Parámetro", "Valor registrado"],
        ["Estructura / Obra", manifest.project.structure_name or "No especificada"],
        ["Ubicación", manifest.project.location or "No especificada"],
        ["Cliente / Propietario", manifest.project.client_name or "No especificado"],
        ["Inspector responsable", manifest.project.inspector_name or "No especificado"],
        ["Fecha de inspección", manifest.project.inspection_date],
        ["Marco normativo aplicado", norm_str],
        ["Exposición ACI / Clase EC2 / Hormigón", f"ACI: {nc.aci_exposure} | EC2: {nc.ec2_exposure} | {nc.concrete_type.value}"],
        ["EN 1992-3 (si aplica)", f"{nc.tightness_class.value} | h_D/h = {nc.ratio_hD_h}"],
        ["Estado de carga / Actividad por defecto", f"{nc.load_state.value} | {nc.crack_activity.value}"],
        ["Motor de visión / Modelo", f"{manifest.model_card.model_name} ({manifest.model_card.model_type})"],
    ]
    t_proj = Table(proj_rows, colWidths=[5.5 * cm, avail_w - 5.5 * cm])
    t_proj.setStyle(_apa_table_style())
    story.append(t_proj)
    story.append(Spacer(1, 0.4 * cm))

    # KPIs consistentes
    kpis = manifest.summary_kpis
    story.append(Paragraph("1. Resumen Ejecutivo del Lote", st_h2))
    kpi_rows = [
        ["Fotografías analizadas", "Con fisuras detectadas", "Total instancias", "Ancho máximo (mm)", "Prioridad ALTA", "Prioridad MEDIA"],
        [
            str(kpis.get("total_images", len(manifest.results))),
            str(kpis.get("images_with_cracks", 0)),
            str(kpis.get("total_crack_instances", 0)),
            f"{kpis['max_governing_width_mm']:.3f}" if kpis.get("max_governing_width_mm") is not None else "Sin escala",
            str(kpis.get("priority_alta", 0)),
            str(kpis.get("priority_media", 0)),
        ],
    ]
    t_kpi = Table(kpi_rows, colWidths=[avail_w / 6.0] * 6)
    t_kpi.setStyle(_apa_table_style())
    story.append(t_kpi)
    story.append(Spacer(1, 0.35 * cm))

    # Tabla resumen de fotografías
    if not manifest.results:
        story.append(Paragraph("El lote de inspección no contiene fotografías procesadas.", st_body))
    else:
        sum_rows = [["ID Imagen", "Archivo", "Elemento", "Escala (px/mm)", "Fisuras", "Ancho máx.", "Prioridad", "Revisión"]]
        for r in manifest.results:
            active_cracks = (
                []
                if r.review_status == ReviewStatus.DESCARTADA
                else [c for c in r.cracks if c.review_status != ReviewStatus.DESCARTADA]
            )
            w_vals = [c.metrics_mm.governing_width_mm for c in active_cracks if c.metrics_mm is not None]
            w_txt = f"{max(w_vals):.2f} mm" if w_vals else (
                f"{max(c.metrics_px.width_p98_px for c in active_cracks):.1f} px" if active_cracks else "—"
            )
            esc_txt = f"{r.calibration.px_per_mm_effective:.2f}" if r.calibration.px_per_mm_effective else "Sin escala"
            sum_rows.append(
                [
                    Paragraph(escape(r.image_id), st_small),
                    Paragraph(escape(r.filename), st_small),
                    Paragraph(escape(r.metadata.element_type.value), st_small),
                    esc_txt,
                    str(len(active_cracks)),
                    w_txt,
                    Paragraph(f"<b>{escape(r.governing_priority.label)}</b>", st_small),
                    r.review_status.value,
                ]
            )
        t_sum = Table(
            sum_rows,
            colWidths=[2.3 * cm, 3.0 * cm, 2.0 * cm, 1.9 * cm, 1.2 * cm, 1.8 * cm, 2.7 * cm, 1.7 * cm],
            repeatRows=1,
        )
        t_sum.setStyle(_apa_table_style())
        story.append(t_sum)

    # Fichas individuales por fotografía
    for idx, res in enumerate(manifest.results, start=1):
        story.append(PageBreak())
        story.append(
            Paragraph(
                f"2.{idx}. Ficha de Inspección — {escape(res.filename)} ({escape(res.image_id)})",
                st_h2,
            )
        )
        story.append(
            Paragraph(
                f"<b>SHA-256:</b> {escape(res.sha256[:16])}... &nbsp;|&nbsp; "
                f"<b>Resolución original / analizada:</b> {res.qa.width_orig}×{res.qa.height_orig} / "
                f"{res.qa.width_analyzed}×{res.qa.height_analyzed} px &nbsp;|&nbsp; "
                f"<b>Elemento:</b> {escape(res.metadata.element_type.value)} &nbsp;|&nbsp; "
                f"<b>Prioridad:</b> {escape(res.governing_priority.label)} &nbsp;|&nbsp; "
                f"<b>Estado revisión:</b> {escape(res.review_status.value)}",
                st_small,
            )
        )
        story.append(Spacer(1, 0.25 * cm))

        # Imágenes lado a lado: Original y Overlay anotado
        img_cells: list[object] = []
        orig_path = src_map.get(res.image_id)
        if orig_path is not None and orig_path.is_file():
            orig_flow = _safe_image_flowable(orig_path, max_w=(avail_w / 2.0) - 0.3 * cm, max_h=6.8 * cm)
            if orig_flow is not None:
                img_cells.append([Paragraph("<b>Fotografía original</b>", st_small), orig_flow])
        if res.overlay_filename:
            ov_path = overlays_base / res.overlay_filename
            ov_flow = _safe_image_flowable(ov_path, max_w=(avail_w / 2.0) - 0.3 * cm, max_h=6.8 * cm)
            if ov_flow is not None:
                img_cells.append([Paragraph("<b>Overlay anotado (instancias y punto crítico)</b>", st_small), ov_flow])

        if len(img_cells) == 2:
            t_imgs = Table([img_cells], colWidths=[avail_w / 2.0, avail_w / 2.0])
            t_imgs.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(t_imgs)
            story.append(Spacer(1, 0.25 * cm))
        elif len(img_cells) == 1:
            story.extend(img_cells[0])
            story.append(Spacer(1, 0.25 * cm))

        # Calibración, QA y Predicción ML
        cal = res.calibration
        cal_desc = (
            f"Modo: {cal.mode.value} | Escala efectiva: "
            + (f"{cal.px_per_mm_effective:.3f} px/mm" if cal.px_per_mm_effective else "Sin calibrar")
            + f" | Rectificada: {'Sí' if cal.rectified_perspective else 'No'}"
            + (f" | Inclinación est.: {cal.tilt_deg:.1f}°" if cal.tilt_deg is not None else "")
        )
        story.append(Paragraph(f"<b>Calibración espacial:</b> {escape(cal_desc)}", st_small))
        story.append(
            Paragraph(
                f"<b>Inferencia ({escape(res.ml_prediction.backend)}):</b> "
                f"P(fisura) = {res.ml_prediction.probability_crack * 100:.1f} % | "
                f"Certeza = {res.ml_prediction.certainty * 100:.1f} % "
                + ("<b>(INCIERTA — requiere revisión en campo)</b>" if res.ml_prediction.is_uncertain else ""),
                st_small,
            )
        )
        if res.qa.flags or cal.warnings:
            alerts_all = res.qa.flags + cal.warnings
            story.append(Paragraph("<b>Alertas de calidad y calibración:</b> " + escape(" ; ".join(alerts_all)), st_small))
        story.append(Spacer(1, 0.25 * cm))

        # Tabla multi-fisura
        if not res.cracks:
            story.append(
                Paragraph(
                    "No se extrajeron instancias de fisura segmentadas en esta fotografía. "
                    + (
                        "Sin embargo, debido a incertidumbre del modelo o predicción positiva sin máscara, "
                        "se asigna prioridad MEDIA para verificación visual en campo."
                        if res.governing_priority >= PriorityLevel.MEDIA
                        else "Sin hallazgos visibles bajo las condiciones de captura."
                    ),
                    st_body,
                )
            )
        else:
            crk_rows = [
                ["ID", "Longitud", "Ancho medio / p95 / p98", "U (k=2)", "Orientación / Patrón", "Dictamen normativo", "Prioridad"]
            ]
            for c in res.cracks:
                if c.metrics_mm is not None and c.uncertainty_budget is not None:
                    len_s = f"{c.metrics_mm.length_mm:.1f} mm\n({c.metrics_px.length_px:.0f} px)"
                    w_s = (
                        f"{c.metrics_mm.width_mean_mm:.2f} / {c.metrics_mm.width_p95_mm:.2f} / "
                        f"<b>{c.metrics_mm.width_p98_mm:.2f} mm</b>"
                    )
                    u_s = f"±{c.uncertainty_budget.U_k2_mm:.3f} mm\n({c.uncertainty_budget.rel_U_pct:.1f} %)"
                else:
                    len_s = f"{c.metrics_px.length_px:.1f} px"
                    w_s = (
                        f"{c.metrics_px.width_mean_px:.1f} / {c.metrics_px.width_p95_px:.1f} / "
                        f"<b>{c.metrics_px.width_p98_px:.1f} px</b>"
                    )
                    u_s = "—"

                verdict_lines: list[str] = []
                for a in c.assessments:
                    lim_txt = f"{a.limit_mm:.2f} mm" if a.limit_mm is not None else "N/A"
                    px_lim = f" ({a.px_per_limit:.1f} px/w_lim)" if a.px_per_limit is not None else ""
                    verdict_lines.append(
                        f"<b>{escape(a.standard_id.value)}:</b> lim={lim_txt}{px_lim} — "
                        f"{escape(VERDICT_LABELS[a.verdict])}"
                    )

                crk_rows.append(
                    [
                        c.crack_id,
                        Paragraph(len_s.replace("\n", "<br/>"), st_small),
                        Paragraph(w_s, st_small),
                        Paragraph(u_s.replace("\n", "<br/>"), st_small),
                        Paragraph(
                            f"{escape(c.metrics_px.orientation_label)}<br/>{escape(c.metrics_px.pattern_type)}<br/>"
                            f"Sinuos.: {c.metrics_px.sinuosity:.2f} | Ramas: {c.metrics_px.n_branches}",
                            st_small,
                        ),
                        Paragraph("<br/>".join(verdict_lines), st_small),
                        Paragraph(f"<b>{escape(c.priority.label)}</b>", st_small),
                    ]
                )

            t_crk = Table(
                crk_rows,
                colWidths=[1.1 * cm, 2.0 * cm, 2.7 * cm, 1.9 * cm, 2.5 * cm, 4.4 * cm, 2.0 * cm],
                repeatRows=1,
            )
            t_crk.setStyle(_apa_table_style())
            story.append(t_crk)
            story.append(Spacer(1, 0.2 * cm))

            # Hipótesis y recomendaciones por fisura
            for c in res.cracks:
                story.append(Paragraph(f"<b>Detalle técnico {escape(c.crack_id)}</b>", st_h3))
                for h_txt in c.hypotheses:
                    story.append(Paragraph(f"• <i>Hipótesis:</i> {escape(h_txt)}", st_body))
                for rec_txt in c.recommendations:
                    story.append(Paragraph(f"• <i>Acción recomendada:</i> {escape(rec_txt)}", st_body))
                for a in c.assessments:
                    for note in a.notes:
                        story.append(Paragraph(f"• <i>Nota normativa ({escape(a.standard_id.value)}):</i> {escape(note)}", st_small))

        if res.inspector_notes or res.metadata.inspector_notes:
            story.append(
                Paragraph(
                    f"<b>Notas del inspector:</b> {escape(res.inspector_notes or res.metadata.inspector_notes)}",
                    st_body,
                )
            )

    # Anexo técnico-legal obligatorio y bloque de firma
    story.append(PageBreak())
    story.append(Paragraph("3. Marco Metodológico, Validez Metrológica y Alcance Legal", st_h2))
    story.append(
        Paragraph(
            "<b>Criterios normativos de proyecto (ELS) frente a estructuras existentes:</b> "
            "Los valores guía de ACI 224R-01 Tabla 4.1, Eurocódigo 2 EN 1992-1-1:2004 Tabla 7.1N y EN 1992-3 "
            "constituyen criterios de proyecto en Estado Límite de Servicio (ELS) bajo combinaciones de carga definidas "
            "(cargas de servicio, combinación cuasipermanente o frecuente). No constituyen criterios automáticos de "
            "seguridad estructural ni de aceptación o rechazo de estructuras existentes sin evaluación de causa raíz, "
            "actividad de la fisura (ACI 224.1R-07), estado real de carga y durabilidad (EN 1504-9).",
            st_body,
        )
    )
    story.append(
        Paragraph(
            "<b>Regla de decisión metrológica (GUM + ISO 14253-1):</b> "
            "Cada medición física incorpora la incertidumbre expandida U (k = 2, ~95 %) combinando cuantización de bordes "
            "(u_quant = sqrt(2/12) px), segmentación, calibración de escala, perspectiva residual y óptica. "
            "Cuando la escala efectiva es inferior a 3,0 píxeles sobre el límite normativo objetivo, el sistema aplica un "
            "bloqueo metrológico duro y exige verificación directa con fisurómetro óptico calibrado o fotografía macro.",
            st_body,
        )
    )
    story.append(Spacer(1, 0.8 * cm))
    sign_rows = [
        ["Validación técnica y firma del profesional competente", "Fecha y sello"],
        ["Nombre y registro profesional:\n\n________________________________________", "Fecha: ____ / ____ / ________\n\nFirma: ________________________"],
    ]
    t_sign = Table(sign_rows, colWidths=[avail_w * 0.62, avail_w * 0.38])
    t_sign.setStyle(_apa_table_style())
    story.append(t_sign)

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_page_chrome(c, d, manifest.run_id),
        onLaterPages=lambda c, d: _draw_page_chrome(c, d, manifest.run_id),
    )
    return out_path

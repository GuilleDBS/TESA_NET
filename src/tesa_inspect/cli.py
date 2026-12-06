"""Interfaz de línea de comandos (CLI Typer) para automatización reproducible y lanzamiento desktop."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import typer
from PIL import Image

from tesa_inspect.calibration.aruco_board import generate_aruco_frame_board
from tesa_inspect.feedback import (
    FeedbackDatasetStore,
    FeedbackDecisionInput,
    FeedbackSession,
    PathologyTaxonomy,
    VerificationDecision,
)
from tesa_inspect.io.image_loader import discover_images
from tesa_inspect.pipeline import InspectionPipeline
from tesa_inspect.schemas import (
    CalibrationMode,
    CalibrationResult,
    ConcreteType,
    CrackActivity,
    ImageMetadata,
    LoadState,
    NormativeContext,
    ProjectInfo,
    StandardId,
    StructuralElementType,
    TightnessClass,
)
from tesa_inspect.standards.registry import StandardRegistry
from tesa_inspect.vision.inference_onnx import OnnxInspectionEngine

app = typer.Typer(
    name="tesa",
    help="TESA_NET — Inspección metrológica y evaluación normativa de fisuras en hormigón (ACI 224R / Eurocódigo 2).",
    no_args_is_help=True,
)


@app.command("standards")
def list_standards() -> None:
    """Muestra los perfiles normativos YAML instalados y sus clases disponibles."""
    reg = StandardRegistry()
    typer.echo("Perfiles normativos disponibles:")
    for item in reg.list_standards():
        typer.echo(f"  - {item['id']}: {item['name']} ({item['clause']}) [{item['region']}]")
    typer.echo("\nExposiciones ACI 224R-01:")
    for k, label, lim in reg.list_aci_exposures():
        typer.echo(f"  - {k}: {lim:.2f} mm — {label}")
    typer.echo("\nClases EN 1992-1-1:2004 (Tabla 7.1N):")
    for k, label in reg.list_ec2_exposures():
        typer.echo(f"  - {k}: {label}")
    typer.echo("\nClases EN 1992-3 (Estanqueidad):")
    for k, label in reg.list_ec2_part3_classes():
        typer.echo(f"  - {k}: {label}")


@app.command("generate-aruco")
def generate_aruco(
    output: Path = typer.Option(Path("bastidor_aruco_250mm.png"), "--output", "-o", help="Ruta del PNG de salida."),
    frame_mm: float = typer.Option(250.0, "--frame-mm", help="Tamaño exterior del bastidor en mm (100 o 250)."),
    marker_mm: float = typer.Option(30.0, "--marker-mm", help="Lado de cada marcador ArUco en mm."),
    px_per_mm: float = typer.Option(4.0, "--px-per-mm", help="Resolución de impresión en píxeles por mm."),
) -> None:
    """Genera una lámina imprimible del bastidor rígido de 4 marcadores ArUco con ventana abierta."""
    img, _ = generate_aruco_frame_board(
        frame_size_mm=frame_mm,
        marker_size_mm=marker_mm,
        px_per_mm=px_per_mm,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(output)
    typer.echo(f"Bastidor ArUco generado en: {output.resolve()} ({frame_mm:.0f}x{frame_mm:.0f} mm)")


@app.command("inspect")
def inspect_cmd(
    inputs: list[Path] = typer.Option(..., "--input", "-i", help="Archivo(s) o carpeta(s) de imágenes."),
    output: Path = typer.Option(Path("runs"), "--output", "-o", help="Carpeta raíz para las corridas inmutables."),
    standard: StandardId = typer.Option(StandardId.ACI_224R_01, "--standard", "-s", help="Norma principal."),
    secondary_standard: Optional[StandardId] = typer.Option(None, "--secondary-standard", help="Norma secundaria (modo Dual)."),
    aci_exposure: str = typer.Option("humedad_suelo", "--aci-exposure", help="Exposición ACI 224R-01."),
    ec2_exposure: str = typer.Option("XC3", "--ec2-exposure", help="Clase de exposición EN 206 (EC2:2004)."),
    concrete_type: ConcreteType = typer.Option(ConcreteType.ARMADO, "--concrete-type", help="Tipo de hormigón."),
    tightness_class: TightnessClass = typer.Option(TightnessClass.CLASE_1, "--tightness-class", help="Clase EN 1992-3."),
    ratio_hd_h: float = typer.Option(10.0, "--ratio-hd-h", help="Gradiente hidráulico h_D/h para EN 1992-3 Clase 1."),
    element_type: StructuralElementType = typer.Option(StructuralElementType.NO_ESPECIFICADO, "--element-type"),
    crack_activity: CrackActivity = typer.Option(CrackActivity.DESCONOCIDA, "--crack-activity"),
    load_state: LoadState = typer.Option(LoadState.DESCONOCIDO, "--load-state"),
    aruco: bool = typer.Option(False, "--aruco/--no-aruco", help="Intentar detección automática de bastidor ArUco."),
    aruco_frame_mm: float = typer.Option(250.0, "--aruco-frame-mm"),
    aruco_marker_mm: float = typer.Option(30.0, "--aruco-marker-mm"),
    px_per_mm: Optional[float] = typer.Option(None, "--px-per-mm", help="Escala conocida explícita para lote homogéneo (uso excepcional)."),
    model: Optional[Path] = typer.Option(None, "--model", "-m", help="Carpeta o archivo .onnx del Model Bundle."),
    project_name: str = typer.Option("Inspección de Hormigón Estructural", "--project"),
    inspector_name: str = typer.Option("", "--inspector"),
) -> None:
    """Ejecuta el pipeline completo de 7 etapas y genera PDF, XLSX, CSV, manifest.json y ZIP limpio."""
    if aruco and px_per_mm is not None:
        raise typer.BadParameter("No combine --aruco con --px-per-mm; elija calibración ArUco o escala manual fija.")
    if ratio_hd_h <= 0.0:
        raise typer.BadParameter("--ratio-hd-h debe ser estrictamente mayor que 0.")

    image_paths = discover_images(inputs)
    if not image_paths:
        typer.echo("Advertencia: no se encontraron imágenes válidas en las rutas indicadas.", err=True)

    ctx = NormativeContext(
        primary_standard=standard,
        secondary_standard=secondary_standard,
        aci_exposure=aci_exposure,
        ec2_exposure=ec2_exposure,
        concrete_type=concrete_type,
        tightness_class=tightness_class,
        ratio_hD_h=ratio_hd_h,
        load_state=load_state,
        crack_activity=crack_activity,
    )
    project = ProjectInfo(
        project_name=project_name,
        inspector_name=inspector_name,
        normative_context=ctx,
    )

    onnx_engine = OnnxInspectionEngine(model) if model is not None else None
    pipeline = InspectionPipeline(onnx_engine=onnx_engine)

    meta_map = {p: ImageMetadata(element_type=element_type, crack_activity=crack_activity, load_state=load_state) for p in image_paths}
    cal_map: dict[Path, CalibrationResult] = {}
    if px_per_mm is not None:
        if px_per_mm <= 0:
            raise typer.BadParameter("--px-per-mm debe ser mayor que 0.")
        for p in image_paths:
            cal_map[p] = CalibrationResult(
                mode=CalibrationMode.MANUAL_TWO_POINT,
                px_per_mm_effective=px_per_mm,
                rectified_perspective=False,
                warnings=[
                    "Escala manual proporcionada por CLI sin rectificación proyectiva (validar perpendicularidad por toma)."
                ],
            )

    out = pipeline.run_batch(
        image_paths,
        project,
        output_root=output,
        metadata_by_path=meta_map,
        calibration_by_path=cal_map,
        try_aruco=aruco,
        aruco_frame_mm=aruco_frame_mm,
        aruco_marker_mm=aruco_marker_mm,
    )
    typer.echo(f"Corrida completada: {out.run_store.run_dir.resolve()}")
    typer.echo(f"  PDF:      {out.pdf_path.name}")
    typer.echo(f"  Excel:    {out.xlsx_path.name}")
    typer.echo(f"  CSV:      {out.csv_path.name}")
    typer.echo(f"  Manifest: {out.manifest_path.name}")
    typer.echo(f"  ZIP:      {out.zip_path.name}")


@app.command("desktop")
def launch_desktop() -> None:
    """Inicia la interfaz gráfica de escritorio 100 % offline (PySide6)."""
    from tesa_inspect.ui.desktop_qt import main

    main()


feedback_app = typer.Typer(
    name="feedback",
    help="Módulo de retroalimentación humana y curado de dataset multi-patología (feedback_dataset/).",
    no_args_is_help=True,
)
app.add_typer(feedback_app, name="feedback")


def _open_feedback_session(
    *,
    run: Optional[Path],
    images_dir: Optional[Path],
    dataset: Path,
    source_dirs: Optional[list[Path]],
) -> FeedbackSession:
    if run is not None and images_dir is not None:
        raise typer.BadParameter("Indique --run o --images-dir, pero no ambos a la vez.")
    if run is None and images_dir is None:
        raise typer.BadParameter("Debe indicar --run (carpeta de corrida o manifest.json) o --images-dir.")
    if run is not None:
        return FeedbackSession.from_run(run, dataset_dir=dataset, source_dirs=source_dirs)
    assert images_dir is not None
    return FeedbackSession.from_directory(images_dir, dataset_dir=dataset)


@feedback_app.command("taxonomy")
def feedback_taxonomy() -> None:
    """Muestra la taxonomía de patologías y etiquetas de falsos positivos disponibles (A, B, C, D)."""
    tax = PathologyTaxonomy()
    typer.echo(tax.format_catalog_text())


@feedback_app.command("export-template")
def feedback_export_template(
    run: Optional[Path] = typer.Option(None, "--run", "-r", help="Carpeta de corrida o archivo manifest.json."),
    images_dir: Optional[Path] = typer.Option(None, "--images-dir", help="Carpeta directa de imágenes limpias (sin manifest)."),
    output: Path = typer.Option(Path("verificacion_lote.csv"), "--output", "-o", help="Ruta del CSV plantilla."),
    dataset: Path = typer.Option(Path("feedback_dataset"), "--dataset", "-d", help="Carpeta feedback_dataset existente."),
    source_dir: Optional[list[Path]] = typer.Option(None, "--source-dir", help="Carpeta(s) con las imágenes originales limpias."),
) -> None:
    """Genera una plantilla CSV con todas las imágenes de la corrida para completar Verifica y Tipo de patología."""
    session = _open_feedback_session(run=run, images_dir=images_dir, dataset=dataset, source_dirs=source_dir)
    out_path = session.export_verification_template_csv(output)
    typer.echo(f"Plantilla de verificación generada en: {out_path} ({len(session.candidates)} imágenes)")


@feedback_app.command("apply")
def feedback_apply(
    answers: Path = typer.Option(..., "--answers", "-a", help="Archivo CSV o JSON con respuestas humanas."),
    run: Optional[Path] = typer.Option(None, "--run", "-r", help="Carpeta de corrida o archivo manifest.json."),
    images_dir: Optional[Path] = typer.Option(None, "--images-dir", help="Carpeta directa de imágenes limpias (sin manifest)."),
    output: Path = typer.Option(Path("feedback_dataset"), "--output", "-o", help="Carpeta destino feedback_dataset/."),
    source_dir: Optional[list[Path]] = typer.Option(None, "--source-dir", help="Carpeta(s) con las imágenes originales limpias."),
    inspector: str = typer.Option("", "--inspector", help="Nombre del verificador."),
    on_duplicate: Literal["skip", "update", "error"] = typer.Option(
        "skip", "--on-duplicate", help="Política ante SHA-256 ya registrado: skip | update | error."
    ),
    allow_custom: bool = typer.Option(
        False, "--allow-custom/--strict-taxonomy", help="Permitir patologías fuera de la taxonomía inicial."
    ),
) -> None:
    """Aplica un lote de respuestas (CSV o JSON) y exporta imágenes limpias renombradas + CSV/JSONL."""
    session = _open_feedback_session(run=run, images_dir=images_dir, dataset=output, source_dirs=source_dir)
    if answers.suffix.lower() == ".json":
        summary = session.apply_answers_from_json(
            answers,
            inspector_name=inspector,
            on_duplicate=on_duplicate,
            allow_custom_pathology=allow_custom,
        )
    else:
        summary = session.apply_answers_from_csv(
            answers,
            inspector_name=inspector,
            on_duplicate=on_duplicate,
            allow_custom_pathology=allow_custom,
        )

    typer.echo(f"Retroalimentación aplicada en: {session.store.dataset_dir}")
    typer.echo(f"  Nuevos registros:    {summary.created}")
    typer.echo(f"  Actualizados:        {summary.updated}")
    typer.echo(f"  Duplicados omitidos: {summary.skipped_duplicate}")
    typer.echo(f"  Filas en blanco:     {summary.skipped_blank}")
    typer.echo(f"  CSV maestro:         {session.store.labels_csv_path}")
    typer.echo(f"  Log JSONL:           {session.store.log_jsonl_path}")
    if summary.errors:
        typer.echo(f"  Errores ({len(summary.errors)}):", err=True)
        for err in summary.errors:
            typer.echo(f"    - {err}", err=True)
        raise typer.Exit(code=1)


@feedback_app.command("verify")
def feedback_verify_interactive(
    run: Optional[Path] = typer.Option(None, "--run", "-r", help="Carpeta de corrida o archivo manifest.json."),
    images_dir: Optional[Path] = typer.Option(None, "--images-dir", help="Carpeta directa de imágenes limpias (sin manifest)."),
    output: Path = typer.Option(Path("feedback_dataset"), "--output", "-o", help="Carpeta destino feedback_dataset/."),
    source_dir: Optional[list[Path]] = typer.Option(None, "--source-dir", help="Carpeta(s) con las imágenes originales limpias."),
    inspector: str = typer.Option("", "--inspector", help="Nombre del verificador."),
    on_duplicate: Literal["skip", "update"] = typer.Option(
        "update", "--on-duplicate", help="Política si ya existía el SHA-256 (cuando --include-verified)."
    ),
    include_verified: bool = typer.Option(
        False, "--include-verified", help="Incluir también imágenes ya verificadas en feedback_dataset/."
    ),
    allow_custom: bool = typer.Option(
        False, "--allow-custom/--strict-taxonomy", help="Permitir patologías fuera de la taxonomía inicial."
    ),
) -> None:
    """Asistente interactivo en consola para verificar cada imagen (SI / NO / OMITIR) y sus patologías."""
    session = _open_feedback_session(run=run, images_dir=images_dir, dataset=output, source_dirs=source_dir)
    queue = session.candidates if include_verified else session.pending_candidates()

    if not queue:
        typer.echo("No hay imágenes pendientes por verificar en esta corrida.")
        return

    typer.echo(session.taxonomy.format_catalog_text())
    typer.echo("\nEscriba '?' en cualquier paso para volver a ver la taxonomía, o 'SALIR' para finalizar.\n")

    processed = 0
    total = len(queue)
    for idx, cand in enumerate(queue, start=1):
        if not include_verified and session.store.has_sha256(cand.sha256):
            typer.echo(
                f"[{idx}/{total}] {cand.filename} (sha256={cand.sha256[:12]}) — "
                "ya verificada en este lote (SHA-256 duplicado), omitida."
            )
            continue

        typer.echo("=" * 72)
        typer.echo(f"[{idx}/{total}] {cand.filename}  (id={cand.image_id}, sha256={cand.sha256[:12]})")
        prob_txt = f"{cand.probability_crack:.2%}" if cand.probability_crack is not None else "N/A"
        typer.echo(
            f"  Modelo: predijo={'SI' if cand.predicted_positive else 'NO'} | "
            f"prob={prob_txt} | fisuras={cand.cracks_count} | prioridad={cand.governing_priority or 'N/A'}"
        )
        typer.echo(f"  Original limpia: {cand.source_image_path or 'NO LOCALIZADA (indique --source-dir)'}")
        if cand.overlay_path:
            typer.echo(f"  Overlay ref.:    {cand.overlay_path}")

        while True:
            raw_v = typer.prompt("Verifica [SI / NO / OMITIR / SALIR]").strip()
            if raw_v == "?":
                typer.echo(session.taxonomy.format_catalog_text())
                continue
            if raw_v.upper() in ("SALIR", "QUIT", "EXIT", "Q"):
                typer.echo(f"Sesión finalizada ({processed} imágenes procesadas).")
                return
            try:
                verifica = VerificationDecision.parse(raw_v)
            except ValueError as exc:
                typer.echo(f"  Error: {exc}", err=True)
                continue

            pathologies: list[str] = []
            fp_tags: list[str] = []
            restart_image = False

            if verifica == VerificationDecision.SI:
                while True:
                    raw_p = typer.prompt(
                        "Tipo de patología [Nombre1;Nombre2 o índices 1;4, '?' lista, 'VOLVER' cambiar]"
                    ).strip()
                    if raw_p == "?":
                        typer.echo(session.taxonomy.format_catalog_text())
                        continue
                    if raw_p.upper() in ("VOLVER", "ATRAS", "ATRÁS", "BACK"):
                        restart_image = True
                        break
                    if raw_p.upper() in ("SALIR", "QUIT", "EXIT"):
                        typer.echo(f"Sesión finalizada ({processed} imágenes procesadas).")
                        return
                    try:
                        resolved_tokens = session.taxonomy.resolve_selection_tokens(raw_p, verifica=verifica)
                        pathologies, _ = session.taxonomy.validate_decision_labels(
                            verifica,
                            resolved_tokens,
                            allow_custom_pathology=allow_custom,
                        )
                        break
                    except ValueError as exc:
                        typer.echo(f"  Error: {exc}", err=True)
            elif verifica == VerificationDecision.NO:
                while True:
                    raw_fp = typer.prompt(
                        "Falso positivo opcional [Enter=Sin_Patologia | 1..4 o código | 'VOLVER']",
                        default="",
                        show_default=False,
                    ).strip()
                    if raw_fp == "?":
                        typer.echo(session.taxonomy.format_catalog_text())
                        continue
                    if raw_fp.upper() in ("VOLVER", "ATRAS", "ATRÁS", "BACK"):
                        restart_image = True
                        break
                    if raw_fp.upper() in ("SALIR", "QUIT", "EXIT"):
                        typer.echo(f"Sesión finalizada ({processed} imágenes procesadas).")
                        return
                    try:
                        resolved_fp = session.taxonomy.resolve_selection_tokens(raw_fp, verifica=verifica)
                        _, fp_tags = session.taxonomy.validate_decision_labels(
                            verifica,
                            false_positive_tags=resolved_fp,
                            allow_custom_pathology=allow_custom,
                        )
                        break
                    except ValueError as exc:
                        typer.echo(f"  Error: {exc}", err=True)

            if restart_image:
                continue

            notes = typer.prompt("Notas opcionales [Enter para omitir]", default="", show_default=False).strip()
            decision = FeedbackDecisionInput(
                verifica=verifica,
                pathologies=pathologies,
                false_positive_tags=fp_tags,
                inspector_name=inspector,
                notes=notes,
                allow_custom_pathology=allow_custom,
            )
            try:
                res = session.verify_candidate(cand, decision, on_duplicate=on_duplicate)
                processed += 1
                exp_info = res.record.exported_relpath or "(sin exportación de imagen)"
                typer.echo(f"  -> Guardado ({res.action}): {exp_info}")
                break
            except Exception as exc:
                typer.echo(f"  Error al guardar: {exc}", err=True)
                break

    typer.echo(f"\nVerificación finalizada: {processed} imagen(es) guardadas en {session.store.dataset_dir}")


@feedback_app.command("stats")
def feedback_stats(
    dataset: Path = typer.Option(Path("feedback_dataset"), "--dataset", "-d", help="Carpeta feedback_dataset/."),
) -> None:
    """Muestra estadísticas de balance binario, distribución por patología y concordancia del modelo."""
    store = FeedbackDatasetStore(dataset_dir=dataset)
    st = store.get_stats()
    typer.echo(f"Estadísticas de retroalimentación ({store.dataset_dir}):")
    typer.echo(f"  Registros totales (SHA-256 únicos): {st.total_records}")
    typer.echo(f"  Verifica = SI (Positive):           {st.verified_si} (imágenes en disco: {st.positive_images})")
    typer.echo(f"  Verifica = NO (Negative):           {st.verified_no} (imágenes en disco: {st.negative_images})")
    typer.echo(f"  Verifica = OMITIR:                  {st.omitted}")
    typer.echo(
        f"  Concordancia modelo:                TP={st.model_true_positives}, FP={st.model_false_positives}, "
        f"TN={st.model_true_negatives}, FN={st.model_false_negatives}"
    )
    if st.pathology_counts:
        typer.echo("\nPatologías confirmadas (SI):")
        for code, count in st.pathology_counts.items():
            typer.echo(f"  - {code}: {count}")
    if st.false_positive_tag_counts:
        typer.echo("\nEtiquetas de falsos positivos / sin patología (NO):")
        for code, count in st.false_positive_tag_counts.items():
            typer.echo(f"  - {code}: {count}")


if __name__ == "__main__":
    app()

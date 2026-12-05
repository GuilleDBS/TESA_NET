"""Interfaz de línea de comandos (CLI Typer) para automatización reproducible y lanzamiento desktop."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from PIL import Image

from tesa_inspect.calibration.aruco_board import generate_aruco_frame_board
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


if __name__ == "__main__":
    app()

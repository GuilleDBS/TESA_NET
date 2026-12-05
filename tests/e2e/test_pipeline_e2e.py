"""Pruebas E2E: ONNX Runtime (tiling + segmentación), lote heterogéneo, lote vacío, PDF/XLSX/ZIP y UI PySide6."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from openpyxl import load_workbook
from PIL import Image
import pytest

from tesa_inspect.calibration.manual_scale import calibrate_two_points
from tesa_inspect.pipeline import InspectionPipeline
from tesa_inspect.schemas import (
    CalibrationMode,
    CalibrationResult,
    ConcreteType,
    ImageMetadata,
    InspectionRunManifest,
    NormativeContext,
    NormativeVerdict,
    PriorityLevel,
    ProjectInfo,
    StandardId,
    StructuralElementType,
)
from tesa_inspect.vision.inference_onnx import OnnxInspectionEngine
from training.export_onnx import verify_onnx_parity, write_model_bundle_card


def _make_concrete_image(
    width: int = 320,
    height: int = 240,
    cracks: list[tuple[tuple[int, int], tuple[int, int], int]] | None = None,
    seed: int = 123,
) -> np.ndarray:
    """Genera una textura sintética de hormigón con 0, 1 o múltiples fisuras oscuras."""
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=195.0, scale=6.0, size=(height, width)).clip(140, 235).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    if cracks:
        import cv2

        for p1, p2, thickness in cracks:
            cv2.line(rgb, p1, p2, (28, 28, 28), thickness=thickness, lineType=cv2.LINE_8)
    return rgb


def _create_dummy_classifier_onnx(onnx_path: Path, tile_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Crea un modelo ONNX NHWC determinista: logit = 10 * (0.65 - mean(x)). Oscuro -> logit positivo."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, tile_size, tile_size, 3])
    Y = helper.make_tensor_value_info("logit", TensorProto.FLOAT, [None, 1])

    axes = helper.make_tensor("axes", TensorProto.INT64, [3], [1, 2, 3])
    c_bias = helper.make_tensor("c_bias", TensorProto.FLOAT, [1], [0.74])
    c_scale = helper.make_tensor("c_scale", TensorProto.FLOAT, [1], [25.0])

    n_mean = helper.make_node("ReduceMean", inputs=["input", "axes"], outputs=["mean_val"], keepdims=False)
    n_sub = helper.make_node("Sub", inputs=["c_bias", "mean_val"], outputs=["diff"])
    n_mul = helper.make_node("Mul", inputs=["diff", "c_scale"], outputs=["scaled"])
    shape_t = helper.make_tensor("out_shape", TensorProto.INT64, [2], [-1, 1])
    n_reshape = helper.make_node("Reshape", inputs=["scaled", "out_shape"], outputs=["logit"])

    graph = helper.make_graph(
        [n_mean, n_sub, n_mul, n_reshape],
        "dummy_crack_classifier",
        [X],
        [Y],
        initializer=[axes, c_bias, c_scale, shape_t],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.save(model, str(onnx_path))

    sample = np.full((2, tile_size, tile_size, 3), 0.5, dtype=np.float32)
    sample[1] = 0.75
    expected = ((0.74 - sample.astype(np.float64).mean(axis=(1, 2, 3))) * 25.0).reshape(-1, 1).astype(np.float32)
    return sample, expected


def _create_dummy_segmentation_onnx(onnx_path: Path, tile_size: int = 64) -> None:
    """Crea un modelo ONNX NCHW de segmentación: logit_px = 20 * (0.45 - mean_channel(x))."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, tile_size, tile_size])
    Y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 1, tile_size, tile_size])

    axes = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
    c_thr = helper.make_tensor("c_thr", TensorProto.FLOAT, [1], [0.45])
    c_gain = helper.make_tensor("c_gain", TensorProto.FLOAT, [1], [20.0])

    n_mean = helper.make_node("ReduceMean", inputs=["input", "axes"], outputs=["gray"], keepdims=True)
    n_sub = helper.make_node("Sub", inputs=["c_thr", "gray"], outputs=["diff"])
    n_mul = helper.make_node("Mul", inputs=["diff", "c_gain"], outputs=["logits"])

    graph = helper.make_graph(
        [n_mean, n_sub, n_mul],
        "dummy_crack_segmentation",
        [X],
        [Y],
        initializer=[axes, c_thr, c_gain],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.save(model, str(onnx_path))


def test_onnx_classifier_tiling_and_segmentation_and_sha256_integrity(tmp_path: Path) -> None:
    # 1. Classifier Tiling ONNX + paridad < 1e-5 + validación SHA-256
    cls_dir = tmp_path / "cls_bundle"
    cls_dir.mkdir()
    cls_onnx = cls_dir / "model.onnx"
    sample, expected = _create_dummy_classifier_onnx(cls_onnx, tile_size=64)
    max_diff = verify_onnx_parity(cls_onnx, sample, expected, atol=1e-5)
    assert max_diff < 1e-5

    card_path = write_model_bundle_card(
        cls_onnx,
        model_name="test_classifier_tiling",
        model_type="classifier_tiling",
        input_size=(64, 64),
        temperature=1.2,
        threshold=0.50,
        trained_datasets=["synthetic"],
        test_metrics={"recall": 0.99},
    )
    assert card_path.is_file()

    engine_cls = OnnxInspectionEngine(cls_dir)
    img_crack = _make_concrete_image(160, 128, cracks=[((20, 64), (140, 64), 6)])
    out_cls = engine_cls.predict(img_crack, tile_overlap=0.50)
    assert out_cls.ml_prediction.backend == "onnx_classifier_tiling"
    assert out_cls.ml_prediction.tile_grid is not None
    assert out_cls.prob_map.shape == (128, 160)

    # Verificar detección de alteración SHA-256
    card_data = json.loads(card_path.read_text(encoding="utf-8"))
    card_data["sha256"] = "0" * 64
    card_path.write_text(json.dumps(card_data), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        OnnxInspectionEngine(cls_dir, verify_sha256=True)

    # 2. Segmentation Native ONNX
    seg_dir = tmp_path / "seg_bundle"
    seg_dir.mkdir()
    seg_onnx = seg_dir / "model.onnx"
    _create_dummy_segmentation_onnx(seg_onnx, tile_size=64)
    write_model_bundle_card(
        seg_onnx,
        model_name="test_seg_native",
        model_type="segmentation",
        input_size=(64, 64),
        temperature=1.0,
        threshold=0.50,
        trained_datasets=["synthetic"],
        test_metrics={"dice": 0.95},
    )
    engine_seg = OnnxInspectionEngine(seg_dir)
    out_seg = engine_seg.predict(img_crack, tile_overlap=0.50)
    assert out_seg.ml_prediction.backend == "onnx_segmentation"
    assert out_seg.use_prob_for_width is True
    assert np.any(out_seg.binary_mask)


def test_full_e2e_heterogeneous_batch_stem_collision_multicrack_and_artifacts(tmp_path: Path) -> None:
    in_dir = tmp_path / "fotos"
    in_dir.mkdir()
    runs_dir = tmp_path / "runs"

    # 1. Foto limpia sin fisura
    p_clean = in_dir / "losa_limpia.png"
    Image.fromarray(_make_concrete_image(300, 220, cracks=None, seed=1)).save(p_clean)

    # 2. Foto con 2 fisuras separadas (multi-fisura) + colisión de stem (.jpg y .png)
    p_col1 = in_dir / "muro_sótano_ñ1.jpg"
    Image.fromarray(
        _make_concrete_image(
            360,
            260,
            cracks=[((30, 70), (320, 70), 8), ((30, 190), (320, 190), 4)],
            seed=2,
        )
    ).save(p_col1, quality=95)

    p_col2 = in_dir / "muro_sótano_ñ1.png"
    Image.fromarray(
        _make_concrete_image(320, 240, cracks=[((60, 40), (260, 200), 6)], seed=3)
    ).save(p_col2)

    # 3. Foto sub-resolución (calibrada a 3 px/mm frente a límite 0.30 mm -> 0.9 px/w_lim < 3.0)
    p_subres = in_dir / "subres.png"
    Image.fromarray(
        _make_concrete_image(320, 240, cracks=[((40, 120), (280, 120), 6)], seed=4)
    ).save(p_subres)

    ctx = NormativeContext(
        primary_standard=StandardId.ACI_224R_01,
        secondary_standard=StandardId.EC2_2004,
        aci_exposure="humedad_suelo",  # 0.30 mm
        ec2_exposure="XC3",            # 0.30 mm HA
        concrete_type=ConcreteType.ARMADO,
    )
    project = ProjectInfo(
        project_name="Puente Río Sur — Campaña Piloto",
        structure_name="Estribo Norte",
        inspector_name="Ing. Prueba",
        normative_context=ctx,
    )

    cal_map = {
        p_col1.resolve(): calibrate_two_points((0.0, 0.0), (250.0, 0.0), known_length_mm=10.0),  # 25 px/mm
        p_subres.resolve(): CalibrationResult(mode=CalibrationMode.MANUAL_TWO_POINT, px_per_mm_effective=3.0),
    }
    meta_map = {
        p_col1.resolve(): ImageMetadata(element_type=StructuralElementType.MURO, location="Eje A"),
        p_col2.resolve(): ImageMetadata(element_type=StructuralElementType.VIGA, location="Tramo 2"),
    }

    pipeline = InspectionPipeline()
    out = pipeline.run_batch(
        [p_clean, p_col1, p_col2, p_subres],
        project,
        output_root=runs_dir,
        metadata_by_path=meta_map,
        calibration_by_path=cal_map,
    )

    # Verificar carpeta inmutable y artefactos
    assert out.pdf_path.is_file()
    assert out.pdf_path.read_bytes().startswith(b"%PDF-")
    assert out.pdf_path.stat().st_size > 4000
    assert out.xlsx_path.is_file()
    assert out.csv_path.is_file()
    assert out.manifest_path.is_file()
    assert out.zip_path.is_file()

    # Verificar deserialización íntegra de manifest.json
    manifest_loaded = InspectionRunManifest.model_validate_json(out.manifest_path.read_text(encoding="utf-8"))
    assert len(manifest_loaded.results) == 4
    by_name = {r.filename: r for r in manifest_loaded.results}

    # 0 fisuras -> SIN HALLAZGOS
    assert by_name["losa_limpia.png"].cracks == []
    assert by_name["losa_limpia.png"].governing_priority == PriorityLevel.SIN_HALLAZGOS

    # Multi-fisura: exactamente 2 instancias independientes (F-01 y F-02)
    r_multi = by_name["muro_sótano_ñ1.jpg"]
    assert len(r_multi.cracks) == 2
    assert [c.crack_id for c in r_multi.cracks] == ["F-01", "F-02"]
    assert len(r_multi.cracks[0].assessments) == 2  # Dual ACI + EC2

    # Sin colisión de stem (.jpg vs .png tienen image_id y overlay_filename distintos)
    r_png = by_name["muro_sótano_ñ1.png"]
    assert r_multi.image_id != r_png.image_id
    assert r_multi.overlay_filename != r_png.overlay_filename
    assert (out.run_store.overlays_dir / r_multi.overlay_filename).is_file()
    assert (out.run_store.overlays_dir / r_png.overlay_filename).is_file()

    # Sub-resolución bloqueada duramente
    r_sub = by_name["subres.png"]
    assert len(r_sub.cracks) == 1
    assert r_sub.cracks[0].assessments[0].verdict == NormativeVerdict.NO_EVALUABLE_SUBRESOLUCION

    # Verificar hojas del Excel y ZIP limpio
    wb = load_workbook(out.xlsx_path)
    assert set(wb.sheetnames) == {"Resumen_Imagenes", "Detalle_Fisuras", "Metadatos_Corrida"}
    assert wb["Resumen_Imagenes"].max_row == 5  # 1 header + 4 imágenes
    assert wb["Detalle_Fisuras"].max_row >= 5   # 1 header + >=4 fisuras

    with zipfile.ZipFile(out.zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "resumen_inspeccion.xlsx" in names
        assert "detalle_fisuras.csv" in names
        assert out.pdf_path.name in names


def test_empty_batch_does_not_crash(tmp_path: Path) -> None:
    """Corrige IndexError en lote vacío []."""
    pipeline = InspectionPipeline()
    out = pipeline.run_batch([], ProjectInfo(project_name="Lote Vacío"), output_root=tmp_path / "runs")
    assert out.pdf_path.is_file()
    assert out.pdf_path.read_bytes().startswith(b"%PDF-")
    assert out.xlsx_path.is_file()
    assert out.manifest.summary_kpis["total_images"] == 0


def test_desktop_qt_headless_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifica arranque, cambio reactivo de normas, calibración 2-puntos y exportación en PySide6 headless."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from tesa_inspect.ui.desktop_qt import TesaDesktopWindow

    app = QApplication.instance() or QApplication([])
    win = TesaDesktopWindow()

    # Probar reactividad al cambiar normas (ACI -> EC2:2004 -> EN 1992-3 + Dual)
    win.cmb_primary_std.setCurrentIndex(1)
    assert "Eurocódigo 2" in win.txt_norm_preview.toPlainText()
    win.cmb_primary_std.setCurrentIndex(2)
    assert "EN 1992-3" in win.txt_norm_preview.toPlainText()
    win.chk_dual.setChecked(True)
    assert "ACI" in win.txt_norm_preview.toPlainText() or "Eurocódigo" in win.txt_norm_preview.toPlainText()

    # Cargar una imagen sintética, calibrar y ejecutar inspección síncrona del pipeline
    img_p = tmp_path / "qt_test.png"
    Image.fromarray(_make_concrete_image(260, 200, cracks=[((20, 100), (240, 100), 6)])).save(img_p)
    win._add_paths([img_p])
    assert len(win.batch_items) == 1
    win.batch_items[0].calibration = calibrate_two_points((0.0, 0.0), (250.0, 0.0), known_length_mm=10.0)

    win.pipeline = InspectionPipeline(registry=win.registry)
    art = win.pipeline.inspect_single_image(
        img_p,
        win._build_normative_context(),
        calibration_override=win.batch_items[0].calibration,
    )
    win._on_worker_finished([art])
    assert win.lst_results.count() == 1
    assert win.tbl_cracks.rowCount() >= 1

    win.close()
    app.processEvents()


def test_aruco_pipeline_excludes_corner_markers_and_detects_only_real_crack(tmp_path: Path) -> None:
    """Los 4 marcadores ArUco del bastidor no deben segmentarse como fisuras falsas."""
    import cv2
    from tesa_inspect.calibration.aruco_board import generate_aruco_frame_board

    board_clean, _ = generate_aruco_frame_board(frame_size_mm=250.0, marker_size_mm=30.0, px_per_mm=4.0, margin_mm=15.0)
    p_clean = tmp_path / "aruco_clean.png"
    Image.fromarray(board_clean).save(p_clean)

    pipe = InspectionPipeline()
    art_clean = pipe.inspect_single_image(p_clean, NormativeContext(), try_aruco=True, aruco_frame_mm=250.0, aruco_marker_mm=30.0)
    assert art_clean.result.calibration.rectified_perspective is True
    assert art_clean.result.calibration.inspection_window_px is not None
    assert art_clean.result.cracks == []
    assert art_clean.result.governing_priority == PriorityLevel.SIN_HALLAZGOS

    # Bastidor con 1 fisura real en el centro -> debe detectar exactamente 1 instancia (F-01)
    board_crack = board_clean.copy()
    h, w = board_crack.shape[:2]
    cv2.line(board_crack, (w // 2 - 140, h // 2), (w // 2 + 140, h // 2), (25, 25, 25), thickness=8)
    p_crack = tmp_path / "aruco_crack.png"
    Image.fromarray(board_crack).save(p_crack)

    art_crack = pipe.inspect_single_image(p_crack, NormativeContext(), try_aruco=True, aruco_frame_mm=250.0, aruco_marker_mm=30.0)
    assert len(art_crack.result.cracks) == 1
    assert art_crack.result.cracks[0].crack_id == "F-01"


def test_onnx_fixed_batch_size_and_two_channel_segmentation(tmp_path: Path) -> None:
    """Soporta batch estático (=1) sin crash y segmentación binaria de 2 canales (N, 2, H, W)."""
    # 1. Batch estático = 1 sobre imagen multi-tesela (160x160 con teselas 64x64)
    bs1_onnx = tmp_path / "fixed_bs1.onnx"
    X1 = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])
    Y1 = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 64, 64])
    axes1 = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
    n1 = helper.make_node("ReduceMean", ["input", "axes"], ["logits"], keepdims=True)
    g1 = helper.make_graph([n1], "bs1_seg", [X1], [Y1], initializer=[axes1])
    onnx.save(helper.make_model(g1, opset_imports=[helper.make_opsetid("", 18)], ir_version=9), str(bs1_onnx))

    eng1 = OnnxInspectionEngine(bs1_onnx)
    out1 = eng1.predict(np.full((160, 160, 3), 128, dtype=np.uint8), tile_overlap=0.5)
    assert out1.prob_map.shape == (160, 160)

    # 2. Segmentación 2 canales (N, 2, H, W): canal 0 = fondo, canal 1 = fisura
    seg2_onnx = tmp_path / "seg2ch.onnx"
    X2 = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, 64, 64])
    Y2 = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 2, 64, 64])
    axes2 = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
    c_half = helper.make_tensor("c_half", TensorProto.FLOAT, [1], [0.5])
    c_gain = helper.make_tensor("c_gain", TensorProto.FLOAT, [1], [10.0])
    n_mean = helper.make_node("ReduceMean", ["input", "axes"], ["gray"], keepdims=True)
    n_bg_raw = helper.make_node("Sub", ["gray", "c_half"], ["bg_raw"])
    n_fg_raw = helper.make_node("Sub", ["c_half", "gray"], ["fg_raw"])
    n_bg = helper.make_node("Mul", ["bg_raw", "c_gain"], ["bg"])
    n_fg = helper.make_node("Mul", ["fg_raw", "c_gain"], ["fg"])
    n_cat = helper.make_node("Concat", ["bg", "fg"], ["logits"], axis=1)
    g2 = helper.make_graph(
        [n_mean, n_bg_raw, n_fg_raw, n_bg, n_fg, n_cat],
        "seg2ch",
        [X2],
        [Y2],
        initializer=[axes2, c_half, c_gain],
    )
    onnx.save(helper.make_model(g2, opset_imports=[helper.make_opsetid("", 18)], ir_version=9), str(seg2_onnx))

    eng2 = OnnxInspectionEngine(seg2_onnx)
    img = np.full((64, 64, 3), 230, dtype=np.uint8)
    img[28:36, 10:54] = 20
    out2 = eng2.predict(img)
    assert float(out2.prob_map[32, 32]) > 0.95
    assert float(out2.prob_map[5, 32]) < 0.05


def test_exif_pdf_orientation_and_strict_exposure_validation_on_clean_images(tmp_path: Path) -> None:
    """EXIF Orientation=6 se respeta en PDF ReportLab y exposiciones inválidas fallan incluso con 0 fisuras."""
    from tesa_inspect.reporting.pdf_reportlab import _safe_image_flowable

    p_exif = tmp_path / "portrait_exif6.jpg"
    im = Image.fromarray(np.full((200, 400, 3), 185, dtype=np.uint8))
    exif = im.getexif()
    exif[274] = 6  # Rotate 90 CW -> 200x400 portrait
    im.save(p_exif, exif=exif)

    flow = _safe_image_flowable(p_exif, max_w=200.0, max_h=200.0)
    assert flow is not None
    assert flow.drawHeight > flow.drawWidth  # Portrait preservado (no 200x100 de costado)

    pipe = InspectionPipeline()
    bad_ctx = NormativeContext(primary_standard=StandardId.ACI_224R_01, aci_exposure="EXPOSICION_INVALIDA")
    with pytest.raises(ValueError, match="Exposición ACI 224R-01 inválida"):
        pipe.inspect_single_image(p_exif, bad_ctx)
    with pytest.raises(ValueError, match="Exposición ACI 224R-01 inválida"):
        pipe.run_batch([], ProjectInfo(normative_context=bad_ctx), output_root=tmp_path / "runs")


def test_desktop_qt_aruco_worker_rectification_and_hitl_discard_recomputes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifica en PySide6 que Step 3 ArUco sí rectifica en Step 4 y que DESCARTADA recalcula prioridad y KPIs."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox
    from tesa_inspect.calibration.aruco_board import generate_aruco_frame_board
    from tesa_inspect.schemas import ReviewStatus
    from tesa_inspect.ui.desktop_qt import InspectionWorker, TesaDesktopWindow

    # Evitar bloqueo de QMessageBox modal en headless
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: QMessageBox.StandardButton.Ok)

    app = QApplication.instance() or QApplication([])
    win = TesaDesktopWindow()

    # 1. ArUco Step 3 -> InspectionWorker.run() debe rectificar realmente la imagen (no devolver 1200x1200 sin rectificar)
    board, _ = generate_aruco_frame_board(frame_size_mm=250.0, marker_size_mm=30.0, px_per_mm=4.0, margin_mm=25.0)
    p_aruco = tmp_path / "aruco_gui_test.png"
    Image.fromarray(board).save(p_aruco)

    win._add_paths([p_aruco])
    win._run_aruco_on_current()
    assert win.batch_items[0].try_aruco_on_run is True
    assert win.batch_items[0].rectified_preview_rgb is not None
    expected_rect_shape = win.batch_items[0].rectified_preview_rgb.shape

    pipe = InspectionPipeline(registry=win.registry)
    captured: list = []
    worker = InspectionWorker(pipe, list(win.batch_items), win._build_normative_context())
    worker.finished_ok.connect(lambda res: captured.extend(res))
    worker.run()  # Ejecución directa síncrona en test

    assert len(captured) == 1
    assert captured[0].analyzed_rgb.shape == expected_rect_shape
    assert captured[0].result.cracks == []

    # 2. Human-in-the-Loop DESCARTADA recalcula prioridad a SIN_HALLAZGOS y excluye de KPIs
    p_crk = tmp_path / "crack_discard.png"
    Image.fromarray(_make_concrete_image(280, 200, cracks=[((20, 100), (260, 100), 8)])).save(p_crk)
    art_crk = pipe.inspect_single_image(
        p_crk,
        win._build_normative_context(),
        calibration_override=calibrate_two_points((0.0, 0.0), (250.0, 0.0), known_length_mm=10.0),
    )
    assert len(art_crk.result.cracks) >= 1
    assert art_crk.result.governing_priority >= PriorityLevel.MEDIA

    win.pipeline = pipe
    win._on_worker_finished([art_crk])
    idx_disc = win.cmb_review_status.findData(ReviewStatus.DESCARTADA.value)
    win.cmb_review_status.setCurrentIndex(idx_disc)
    win._save_current_review()

    assert art_crk.result.governing_priority == PriorityLevel.SIN_HALLAZGOS
    assert "SIN HALLAZGOS" in win.lst_results.item(0).text()

    out = pipe.export_run([art_crk], ProjectInfo(normative_context=win._build_normative_context()), output_root=tmp_path / "runs")
    assert out.manifest.summary_kpis["images_with_cracks"] == 0
    assert out.manifest.summary_kpis["total_crack_instances"] == 0
    assert out.manifest.summary_kpis["discarded_images"] == 1

    win.close()
    app.processEvents()

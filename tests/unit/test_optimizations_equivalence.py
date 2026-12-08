"""Pruebas de equivalencia numérica y casos borde para optimizaciones de segmentación, tiling ONNX y metrología."""

from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image
import pytest

from tesa_inspect.calibration.aruco_board import generate_aruco_frame_board
from tesa_inspect.metrology.skeleton_graph import analyze_skeleton_topology
from tesa_inspect.metrology.width_estimator import (
    _first_level_crossing,
    _first_level_crossings_batch,
    _mask_outside_radii,
    estimate_crack_width,
)
from tesa_inspect.pipeline import InspectionPipeline
from tesa_inspect.schemas import NormativeContext
from tesa_inspect.vision.inference_onnx import OnnxInspectionEngine
from tesa_inspect.vision.segmentation_classic import _ensure_odd, segment_cracks_classic
from tests.e2e.test_pipeline_e2e import (
    _create_dummy_classifier_onnx,
    _create_dummy_segmentation_onnx,
    _make_concrete_image,
)
from training.export_onnx import write_model_bundle_card


def _reference_full_frame_morphology_response(
    rgb: np.ndarray,
    roi_mask: np.ndarray,
    scales_px: tuple[int, ...],
) -> np.ndarray:
    """Referencia sin recorte ROI (exacta y piramidal k > 35) para verificar exactitud dentro de la ROI."""
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = gray_u8.astype(np.float32)
    h, w = gray.shape[:2]
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    base_for_close = cv2.morphologyEx(gray_u8, cv2.MORPH_OPEN, k3)
    max_allowed_k = _ensure_odd(max(7, min(121, int(round(0.32 * min(h, w))))))
    effective_scales = sorted({_ensure_odd(min(s, max_allowed_k)) for s in scales_px})

    response = np.zeros((h, w), dtype=np.float32)
    for k in effective_scales:
        if k <= 35:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            env = cv2.morphologyEx(base_for_close, cv2.MORPH_CLOSE, kernel).astype(np.float32)
        else:
            ds = max(2, k // 25)
            small_w, small_h = max(4, w // ds), max(4, h // ds)
            small = cv2.resize(base_for_close, (small_w, small_h), interpolation=cv2.INTER_AREA)
            ks = _ensure_odd(int(round(k / ds)))
            ker_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
            env_s = cv2.morphologyEx(small, cv2.MORPH_CLOSE, ker_s)
            env = cv2.resize(env_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        bh = np.clip(env - gray, 0.0, 255.0)
        np.maximum(response, bh, out=response)
    return np.where(roi_mask.astype(bool), response, 0.0)


def test_classic_segmentation_roi_crop_matches_full_frame_and_handles_edge_cases() -> None:
    """El recorte al bounding box de la ROI preserva exactitud dentro de la ROI y soporta ROIs borde/vacías."""
    rng = np.random.default_rng(2026)
    base = np.clip(rng.normal(190, 7, (420, 420)), 0, 255).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)

    # Grieta tocando exactamente el borde de la ROI + banda oscura justo fuera de la ROI
    rgb[140:146, 110:310] = (28, 28, 28)
    rgb[105:132, 130:290] = (20, 20, 20)

    roi = np.zeros((420, 420), dtype=bool)
    roi[140:280, 120:300] = True

    # 1. Exactitud bit a bit frente a referencia sin recorte en escalas exactas (k <= 35)
    scales_exact = (5, 11, 21, 35)
    mask_opt, prob_opt = segment_cracks_classic(rgb, roi_mask=roi, scales_px=scales_exact)
    ref_resp = _reference_full_frame_morphology_response(rgb, roi, scales_exact)
    assert np.any(mask_opt)
    assert not np.any(mask_opt & ~roi)
    assert float(np.max(prob_opt[~roi])) == 0.0
    # Verificar que el mapa normalizado dentro de la ROI coincide exactamente con la respuesta sin recorte
    scale_ref = max(float(np.percentile(ref_resp[mask_opt], 95)), 1.0)
    prob_ref = np.clip(ref_resp / scale_ref, 0.0, 1.0).astype(np.float32)
    assert np.array_equal(prob_opt, prob_ref)

    # 2. ROI no contigua (dos islas separadas)
    roi_islands = np.zeros((420, 420), dtype=bool)
    roi_islands[135:155, 130:220] = True
    roi_islands[320:380, 320:380] = True
    mask_isl, prob_isl = segment_cracks_classic(rgb, roi_mask=roi_islands)
    assert np.any(mask_isl)
    assert not np.any(mask_isl & ~roi_islands)
    assert float(np.max(prob_isl[~roi_islands])) == 0.0

    # 3. Casos borde: ROI vacía, ROI de 1 píxel, scales_px vacía, ROI de tamaño distinto
    empty_roi = np.zeros((420, 420), dtype=bool)
    m_empty, p_empty = segment_cracks_classic(rgb, roi_mask=empty_roi)
    assert not np.any(m_empty)
    assert float(np.max(p_empty)) == 0.0

    one_px_roi = np.zeros((420, 420), dtype=bool)
    one_px_roi[142, 150] = True
    m_1px, p_1px = segment_cracks_classic(rgb, roi_mask=one_px_roi)
    assert not np.any(m_1px)
    assert float(np.max(p_1px[~one_px_roi])) == 0.0

    m_noscl, p_noscl = segment_cracks_classic(rgb, roi_mask=roi, scales_px=())
    assert not np.any(m_noscl)
    assert float(np.max(p_noscl)) == 0.0

    small_roi = np.zeros((105, 105), dtype=bool)
    small_roi[35:70, 30:75] = True
    m_rsz, _ = segment_cracks_classic(rgb, roi_mask=small_roi)
    assert m_rsz.shape == (420, 420)


def test_onnx_skips_tiles_outside_roi_and_handles_empty_roi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifica salto real de tiles fuera de ROI, equivalencia exacta dentro de ROI y guarda if not tiles."""
    img = _make_concrete_image(256, 256, cracks=[((90, 128), (170, 128), 6)], seed=55)
    roi_center = np.zeros((256, 256), dtype=bool)
    roi_center[96:160, 96:160] = True
    roi_empty = np.zeros((256, 256), dtype=bool)

    # --- 1. Segmentación ONNX (con model_card) ---
    seg_dir = tmp_path / "seg_bundle"
    seg_dir.mkdir()
    seg_onnx = seg_dir / "model.onnx"
    _create_dummy_segmentation_onnx(seg_onnx, tile_size=64)
    write_model_bundle_card(
        seg_onnx,
        model_name="seg_roi_test",
        model_type="segmentation",
        input_size=(64, 64),
        temperature=1.0,
        threshold=0.50,
        trained_datasets=["synthetic"],
        test_metrics={"dice": 0.95},
    )
    eng_seg = OnnxInspectionEngine(seg_dir)

    tile_counts: list[int] = []
    orig_run_seg = eng_seg._run_in_batches

    def _spy_run_seg(tiles_rgb: list[np.ndarray], max_batch_size: int = 16) -> np.ndarray:
        tile_counts.append(len(tiles_rgb))
        return orig_run_seg(tiles_rgb, max_batch_size=max_batch_size)

    monkeypatch.setattr(eng_seg, "_run_in_batches", _spy_run_seg)

    out_full = eng_seg.predict(img, roi_mask=None, tile_overlap=0.50)
    full_tiles = tile_counts[-1]

    out_roi = eng_seg.predict(img, roi_mask=roi_center, tile_overlap=0.50)
    roi_tiles = tile_counts[-1]

    assert roi_tiles < full_tiles  # Se saltaron tiles fuera de la ROI
    assert np.allclose(out_roi.prob_map[roi_center], out_full.prob_map[roi_center], atol=1e-6)
    assert float(np.max(out_roi.prob_map[~roi_center])) == 0.0
    assert not np.any(out_roi.binary_mask & ~roi_center)
    assert out_roi.ml_prediction.tile_grid == out_full.ml_prediction.tile_grid

    # ROI completamente vacía -> no llama a _run_in_batches y no crashea
    calls_before = len(tile_counts)
    out_empty_seg = eng_seg.predict(img, roi_mask=roi_empty, tile_overlap=0.50)
    assert len(tile_counts) == calls_before
    assert out_empty_seg.ml_prediction.backend == "onnx_segmentation"
    assert out_empty_seg.use_prob_for_width is True
    assert out_empty_seg.ml_prediction.probability_crack == 0.0
    assert out_empty_seg.ml_prediction.predicted_positive is False
    assert not np.any(out_empty_seg.binary_mask)
    assert float(np.max(out_empty_seg.prob_map)) == 0.0

    # --- 2. Segmentación ONNX sin model_card.json (detección 4D desde metadata de salida) ---
    bare_seg = tmp_path / "bare_seg.onnx"
    _create_dummy_segmentation_onnx(bare_seg, tile_size=64)
    eng_bare = OnnxInspectionEngine(bare_seg)
    out_bare_empty = eng_bare.predict(img, roi_mask=roi_empty, tile_overlap=0.50)
    assert out_bare_empty.ml_prediction.backend == "onnx_segmentation"
    assert out_bare_empty.use_prob_for_width is True

    # --- 3. Classifier Tiling ONNX ---
    cls_dir = tmp_path / "cls_bundle"
    cls_dir.mkdir()
    cls_onnx = cls_dir / "model.onnx"
    _create_dummy_classifier_onnx(cls_onnx, tile_size=64)
    write_model_bundle_card(
        cls_onnx,
        model_name="cls_roi_test",
        model_type="classifier_tiling",
        input_size=(64, 64),
        temperature=1.0,
        threshold=0.50,
        trained_datasets=["synthetic"],
        test_metrics={"recall": 0.99},
    )
    eng_cls = OnnxInspectionEngine(cls_dir)

    cls_counts: list[int] = []
    orig_run_cls = eng_cls._run_in_batches

    def _spy_run_cls(tiles_rgb: list[np.ndarray], max_batch_size: int = 16) -> np.ndarray:
        cls_counts.append(len(tiles_rgb))
        return orig_run_cls(tiles_rgb, max_batch_size=max_batch_size)

    monkeypatch.setattr(eng_cls, "_run_in_batches", _spy_run_cls)

    out_cls_full = eng_cls.predict(img, roi_mask=None, tile_overlap=0.50)
    out_cls_roi = eng_cls.predict(img, roi_mask=roi_center, tile_overlap=0.50)
    assert cls_counts[-1] < cls_counts[-2]
    assert np.allclose(out_cls_roi.prob_map[roi_center], out_cls_full.prob_map[roi_center], atol=1e-6)
    assert float(np.max(out_cls_roi.prob_map[~roi_center])) == 0.0

    calls_before_cls = len(cls_counts)
    out_empty_cls = eng_cls.predict(img, roi_mask=roi_empty, tile_overlap=0.50)
    assert len(cls_counts) == calls_before_cls
    assert out_empty_cls.ml_prediction.backend == "onnx_classifier_tiling"
    assert out_empty_cls.use_prob_for_width is False
    assert out_empty_cls.ml_prediction.probability_crack == 0.0
    assert not np.any(out_empty_cls.binary_mask)

    # --- 4. Batch estático > 1 con ROI que toca 1 solo tile ---
    bs4_onnx = tmp_path / "fixed_bs4.onnx"
    X4 = helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 3, 64, 64])
    Y4 = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [4, 1, 64, 64])
    axes4 = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
    n4 = helper.make_node("ReduceMean", ["input", "axes"], ["logits"], keepdims=True)
    g4 = helper.make_graph([n4], "bs4_seg", [X4], [Y4], initializer=[axes4])
    onnx.save(helper.make_model(g4, opset_imports=[helper.make_opsetid("", 18)], ir_version=9), str(bs4_onnx))

    eng_bs4 = OnnxInspectionEngine(bs4_onnx)
    roi_corner = np.zeros((256, 256), dtype=bool)
    roi_corner[0:10, 0:10] = True
    out_bs4 = eng_bs4.predict(img, roi_mask=roi_corner, tile_overlap=0.0)
    assert out_bs4.prob_map.shape == (256, 256)
    assert float(np.max(out_bs4.prob_map[~roi_corner])) == 0.0


def test_vectorized_level_crossings_and_node_filter_exact_parity() -> None:
    """Verifica equivalencia exacta (0 ULP) entre versiones vectorizadas y escalares en todos los casos borde."""
    dt = 0.25
    level = 0.5

    # 1. Casos borde de _first_level_crossings_batch
    assert _first_level_crossings_batch(np.empty((0, 5), dtype=np.float32), dt, level).shape == (0,)
    assert np.array_equal(
        _first_level_crossings_batch(np.empty((3, 0), dtype=np.float32), dt, level),
        np.zeros(3, dtype=np.float64),
    )

    edge_samples = np.array(
        [
            [0.2, 0.1, 0.0, 0.0, 0.0],          # empieza debajo del nivel
            [1.0, 0.9, 0.8, 0.7, 0.6],          # nunca cae debajo del nivel
            [1.0, 0.0, 0.0, 0.0, 0.0],          # cruza en idx=1
            [1.0, 1.0, 1.0, 1.0, 0.0],          # cruza en último índice
            [0.5, 0.5 - 1e-12, 0.0, 0.0, 0.0],  # denom <= 1e-9
            [0.5, 0.4, 0.2, 0.0, 0.0],          # exacto en level y luego baja
            [np.nan, 0.8, 0.3, 0.0, 0.0],       # NaN inicial
            [0.9, np.nan, 0.3, 0.0, 0.0],       # NaN previo al cruce
        ],
        dtype=np.float64,
    )
    batch_res = _first_level_crossings_batch(edge_samples, dt, level)
    scalar_res = np.array([_first_level_crossing(row, dt, level) for row in edge_samples], dtype=np.float64)
    assert np.array_equal(batch_res, scalar_res)

    # 1 solo paso (n_steps=1)
    one_step = np.array([[0.2], [0.5], [0.9]], dtype=np.float32)
    assert np.array_equal(
        _first_level_crossings_batch(one_step, dt, level),
        np.array([_first_level_crossing(row, dt, level) for row in one_step], dtype=np.float64),
    )

    # 1000 perfiles aleatorios float32
    rng = np.random.default_rng(777)
    rand_samples = rng.uniform(0.0, 1.2, size=(1000, 40)).astype(np.float32)
    assert np.array_equal(
        _first_level_crossings_batch(rand_samples, dt, level),
        np.array([_first_level_crossing(row, dt, level) for row in rand_samples], dtype=np.float64),
    )

    # 2. _mask_outside_radii: exactitud en frontera <= r, vacíos y múltiples bloques
    cands = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 4.0 + 1e-9], [10.0, 10.0]], dtype=np.float64)
    excls = np.array([[0.0, 0.0]], dtype=np.float64)
    radii = np.array([5.0], dtype=np.float64)
    assert np.array_equal(_mask_outside_radii(cands, excls, radii), np.array([False, False, True, True]))
    assert np.array_equal(_mask_outside_radii(np.empty((0, 2)), excls, radii), np.empty((0,), dtype=bool))
    assert np.array_equal(_mask_outside_radii(cands, np.empty((0, 2)), np.empty((0,))), np.ones(4, dtype=bool))

    # Multi-bloque: 3000 candidatos x 200 exclusiones (600k pares > 262_144)
    big_cands = rng.uniform(0.0, 500.0, size=(3000, 2))
    big_excls = rng.uniform(0.0, 500.0, size=(200, 2))
    big_radii = rng.uniform(1.0, 12.0, size=(200,))
    got = _mask_outside_radii(big_cands, big_excls, big_radii)
    expected = np.array(
        [not np.any(np.hypot(big_excls[:, 0] - y, big_excls[:, 1] - x) <= big_radii) for y, x in big_cands],
        dtype=bool,
    )
    assert np.array_equal(got, expected)

    # 3. Casos borde de estimate_crack_width: máscara vacía, trazo de 1 px, y trazo corto (<3 nodos válidos tras endpoints)
    an_empty = analyze_skeleton_topology(np.zeros((20, 20), dtype=bool))
    est_empty = estimate_crack_width(an_empty)
    assert est_empty.sampled_profiles_count == 0
    assert est_empty.width_mean_px == 0.0

    m_tiny = np.zeros((30, 30), dtype=bool)
    m_tiny[15, 15] = True
    est_tiny = estimate_crack_width(analyze_skeleton_topology(m_tiny))
    assert est_tiny.width_mean_px >= 1.0

    m_short = np.zeros((30, 30), dtype=bool)
    m_short[14:16, 12:18] = True
    est_short = estimate_crack_width(analyze_skeleton_topology(m_short))
    assert est_short.sampled_profiles_count >= 1
    assert abs(est_short.width_mean_px - 2.0) < 0.25

    # 4. Perfiles con +inf/-inf en _first_level_crossings_batch: paridad exacta sin RuntimeWarning
    inf_samples = np.array(
        [
            [np.inf, 0.3, 0.0],
            [1.0, -np.inf, 0.0],
            [np.inf, -np.inf, 0.0],
            [np.nan, -np.inf, 0.0],
        ],
        dtype=np.float64,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch_inf = _first_level_crossings_batch(inf_samples, dt, level)
    assert not caught
    scalar_inf = np.array([_first_level_crossing(row, dt, level) for row in inf_samples], dtype=np.float64)
    assert np.array_equal(batch_inf, scalar_inf)

    # 5. Fallback cuando TODOS los nodos deg2 caen dentro del radio de exclusión de bifurcaciones
    m_t = np.zeros((100, 100), dtype=bool)
    m_t[47:53, 20:80] = True
    m_t[50:80, 47:53] = True
    an_t = analyze_skeleton_topology(m_t)
    assert len(an_t.junction_nodes) > 0
    est_all_excl = estimate_crack_width(an_t, junction_exclusion_factor=100.0)
    assert est_all_excl.sampled_profiles_count > 0
    assert np.isfinite(est_all_excl.width_mean_px)
    assert est_all_excl.width_mean_px > 0.0


def test_classic_segmentation_downsampled_scales_padding_and_phase_parity() -> None:
    """Verifica soporte exacto y alineación de fase para escalas piramidales k > 35 (ej. k=51 y default)."""
    # Caso regresivo k=51: ks=27, ds=2 -> soporte efectivo > 51 + 2; banda brillante a 51..54 px fuera de la ROI
    rgb_bright = np.full((600, 600, 3), 200, dtype=np.uint8)
    rgb_bright[200:260, 150:450] = (30, 30, 30)
    rgb_bright[146:150, 150:450] = (255, 255, 255)
    roi = np.zeros((600, 600), dtype=bool)
    roi[200:350, 200:400] = True

    mask_51, prob_51 = segment_cracks_classic(rgb_bright, roi_mask=roi, scales_px=(51,))
    ref_51 = _reference_full_frame_morphology_response(rgb_bright, roi, (51,))
    scale_51 = max(float(np.percentile(ref_51[mask_51], 95)), 1.0)
    prob_ref_51 = np.clip(ref_51 / scale_51, 0.0, 1.0).astype(np.float32)
    assert np.array_equal(prob_51, prob_ref_51)

    # Caso regresivo escalas por defecto (5, 11, 21, 35, 51, 81) sobre resolución divisible por lcm(2, 3)=6
    # con fisura ancha (60 px) tocando exactamente el borde de la ROI
    rng = np.random.default_rng(404)
    base = np.clip(rng.normal(190, 8, (600, 600)), 0, 255).astype(np.uint8)
    rgb_wide = np.stack([base, base, base], axis=-1)
    rgb_wide[200:260, 120:480] = (25, 25, 25)
    roi_wide = np.zeros((600, 600), dtype=bool)
    roi_wide[200:360, 180:420] = True

    default_scales = (5, 11, 21, 35, 51, 81)
    mask_def, prob_def = segment_cracks_classic(rgb_wide, roi_mask=roi_wide, scales_px=default_scales)
    ref_def = _reference_full_frame_morphology_response(rgb_wide, roi_wide, default_scales)
    assert np.any(mask_def)
    assert not np.any(mask_def & ~roi_wide)
    scale_def = max(float(np.percentile(ref_def[mask_def], 95)), 1.0)
    prob_ref_def = np.clip(ref_def / scale_def, 0.0, 1.0).astype(np.float32)
    assert np.array_equal(prob_def, prob_ref_def)


def test_onnx_aruco_pipeline_skips_marker_tiles_and_rejects_empty_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifica salto real de tiles en pipeline ArUco + ONNX y error explícito en _run_in_batches([])."""
    board_clean, _ = generate_aruco_frame_board(frame_size_mm=250.0, marker_size_mm=30.0, px_per_mm=4.0, margin_mm=15.0)
    board_crack = board_clean.copy()
    h, w = board_crack.shape[:2]
    cv2.line(board_crack, (w // 2 - 140, h // 2), (w // 2 + 140, h // 2), (25, 25, 25), thickness=8)

    p_clean = tmp_path / "aruco_clean.png"
    p_crack = tmp_path / "aruco_crack.png"
    Image.fromarray(board_clean).save(p_clean)
    Image.fromarray(board_crack).save(p_crack)

    seg_dir = tmp_path / "seg_aruco"
    seg_dir.mkdir()
    _create_dummy_segmentation_onnx(seg_dir / "model.onnx", tile_size=64)
    write_model_bundle_card(
        seg_dir / "model.onnx",
        model_name="seg_aruco_test",
        model_type="segmentation",
        input_size=(64, 64),
        temperature=1.0,
        threshold=0.50,
        trained_datasets=["synthetic"],
        test_metrics={"dice": 0.95},
    )
    eng = OnnxInspectionEngine(seg_dir)
    with pytest.raises(ValueError, match="vacío"):
        eng._run_in_batches([])

    ran_counts: list[int] = []
    orig_run = eng._run_in_batches

    def _spy(tiles_rgb: list[np.ndarray], max_batch_size: int = 16) -> np.ndarray:
        ran_counts.append(len(tiles_rgb))
        return orig_run(tiles_rgb, max_batch_size=max_batch_size)

    monkeypatch.setattr(eng, "_run_in_batches", _spy)

    pipe = InspectionPipeline(onnx_engine=eng)
    art_clean = pipe.inspect_single_image(p_clean, NormativeContext(), try_aruco=True, aruco_frame_mm=250.0, aruco_marker_mm=30.0)
    art_crack = pipe.inspect_single_image(p_crack, NormativeContext(), try_aruco=True, aruco_frame_mm=250.0, aruco_marker_mm=30.0)

    assert art_clean.result.cracks == []
    assert len(art_crack.result.cracks) == 1
    assert art_crack.result.ml_prediction.tile_grid is not None
    total_grid = art_crack.result.ml_prediction.tile_grid[0] * art_crack.result.ml_prediction.tile_grid[1]
    assert ran_counts[-1] < total_grid  # Los tiles sobre los marcadores ArUco fueron saltados

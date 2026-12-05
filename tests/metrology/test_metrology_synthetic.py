"""Banco metrológico sintético con ground truth exacto (W=1..40 px, 0°/30°/45°/90°, T/X, espolones, huecos, ArUco)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from tesa_inspect.calibration.aruco_board import (
    detect_and_rectify_aruco_frame,
    generate_aruco_frame_board,
)
from tesa_inspect.calibration.manual_scale import calibrate_two_points, rescale_px_per_mm
from tesa_inspect.metrology.instances import extract_crack_instances
from tesa_inspect.metrology.orientation import estimate_crack_orientation
from tesa_inspect.metrology.skeleton_graph import (
    analyze_skeleton_topology,
    build_skeleton_graph,
    prune_skeleton_graph,
)
from tesa_inspect.metrology.width_estimator import estimate_crack_width


def _draw_rotated_bar(
    canvas_size: int,
    length_px: float,
    width_px: float,
    angle_deg: float,
    *,
    supersample: int = 1,
) -> np.ndarray:
    """Genera máscara binaria (supersample=1) o mapa continuo antialias (supersample>1) de barra rotada."""
    n = canvas_size * supersample
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    # Centros de subpíxel alineados al centro entero de cada píxel
    yy = (yy + 0.5) / supersample - 0.5
    xx = (xx + 0.5) / supersample - 0.5
    cy = cx = canvas_size / 2.0
    rad = math.radians(angle_deg)
    u = (xx - cx) * math.cos(rad) + (yy - cy) * math.sin(rad)
    v = -(xx - cx) * math.sin(rad) + (yy - cy) * math.cos(rad)
    inside = (np.abs(u) <= length_px / 2.0) & (np.abs(v) < width_px / 2.0)
    if supersample == 1:
        return inside
    return inside.reshape(canvas_size, supersample, canvas_size, supersample).mean(axis=(1, 3)).astype(np.float32)


@pytest.mark.parametrize("width_px", [1, 2, 3, 4, 5, 6, 10, 20, 40])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_axis_aligned_widths_zero_parity_bias(width_px: int, orientation: str) -> None:
    """Verifica ausencia de sesgo -1 px en anchos pares (W=2,4,6,10,20,40) y exactitud desde W=1 px."""
    h, w = 220, 220
    mask = np.zeros((h, w), dtype=bool)
    if orientation == "horizontal":
        y0 = 100
        mask[y0 : y0 + width_px, 30:190] = True
    else:
        x0 = 100
        mask[30:190, x0 : x0 + width_px] = True

    skel = analyze_skeleton_topology(mask, min_branch_length_px=6.0)
    est = estimate_crack_width(skel)
    rel_err = abs(est.width_mean_px - width_px) / float(width_px)
    assert rel_err < 0.03, f"W={width_px} ({orientation}): medido={est.width_mean_px:.3f}, err={rel_err:.3%}"
    assert skel.sinuosity >= 1.0
    assert skel.sinuosity <= 1.02


@pytest.mark.parametrize("width_px", [4, 6, 10, 20])
@pytest.mark.parametrize("angle_deg", [30.0, 45.0])
def test_diagonal_width_length_and_sinuosity_ge_1(width_px: int, angle_deg: float) -> None:
    """En diagonales 30°/45°, ancho sub-píxel < 3 % (continuo) y < 6 % vs área binaria, sinuosidad >= 1.00."""
    # 1. Campo continuo sub-píxel (equivalente a imagen óptica real / prob_map V2)
    prob_bar = _draw_rotated_bar(
        canvas_size=260, length_px=150.0, width_px=float(width_px), angle_deg=angle_deg, supersample=4
    )
    mask_from_prob = prob_bar >= 0.5
    skel_c = analyze_skeleton_topology(mask_from_prob, min_branch_length_px=6.0)
    est_c = estimate_crack_width(skel_c, prob_map=prob_bar)
    rel_err_c = abs(est_c.width_mean_px - width_px) / float(width_px)
    assert rel_err_c < 0.03, f"Continuo angle={angle_deg}, W={width_px}: medido={est_c.width_mean_px:.3f}"

    # 2. Máscara binaria pura: comparar contra el ancho efectivo real de la máscara rasterizada (area/length)
    mask_bin = _draw_rotated_bar(canvas_size=260, length_px=150.0, width_px=float(width_px), angle_deg=angle_deg)
    skel_b = analyze_skeleton_topology(mask_bin, min_branch_length_px=6.0)
    est_b = estimate_crack_width(skel_b)
    true_raster_w = float(np.sum(mask_bin)) / 150.0
    rel_err_b = abs(est_b.width_mean_px - true_raster_w) / true_raster_w
    assert rel_err_b < 0.06, f"Binario angle={angle_deg}, W={width_px}: medido={est_b.width_mean_px:.3f}, raster={true_raster_w:.3f}"

    assert skel_b.sinuosity >= 1.00
    assert skel_b.sinuosity <= 1.15
    # Longitud euclidiana no debe estar subestimada un 29 % (como ocurría al contar píxeles)
    assert skel_b.main_path_length_px > 125.0


def test_t_and_x_junctions_no_width_inflation() -> None:
    """En cruces T y X de ancho constante W=6 px, p95 y max_sin_cruces deben tener < 5 % de inflación."""
    W = 6
    # Cruce en T
    mask_t = np.zeros((200, 200), dtype=bool)
    mask_t[97 : 97 + W, 20:180] = True
    mask_t[100:180, 97 : 97 + W] = True
    skel_t = analyze_skeleton_topology(mask_t, min_branch_length_px=6.0)
    est_t = estimate_crack_width(skel_t)
    assert skel_t.n_junctions >= 1
    assert abs(est_t.width_p95_px - W) / W < 0.05
    assert abs(est_t.width_max_no_junctions_px - W) / W < 0.05

    # Cruce en X
    mask_x = np.zeros((200, 200), dtype=bool)
    mask_x[97 : 97 + W, 20:180] = True
    mask_x[20:180, 97 : 97 + W] = True
    skel_x = analyze_skeleton_topology(mask_x, min_branch_length_px=6.0)
    est_x = estimate_crack_width(skel_x)
    assert skel_x.n_junctions >= 1
    assert abs(est_x.width_p95_px - W) / W < 0.05
    assert abs(est_x.width_max_no_junctions_px - W) / W < 0.05
    # Confirmar que el cálculo raw sí se habría inflado (> +20 %), demostrando eficacia de la exclusión
    assert est_x.width_max_raw_px > W * 1.15


def test_pruning_orthogonal_diagonal_spurs_star_and_internal_holes() -> None:
    """Corrige los 4 fallos algorítmicos de podar_esqueleto() y binary_fill_holes (Sección 2.4)."""
    # 1. Espolón ortogonal T de 1-3 px sobre tronco horizontal
    skel_t = np.zeros((30, 50), dtype=bool)
    skel_t[15, 5:45] = True
    skel_t[16:19, 25] = True  # espolón de 3 px
    G_t = prune_skeleton_graph(build_skeleton_graph(skel_t), min_branch_length_px=6.0)
    assert all(d <= 2 for _, d in G_t.degree())
    assert G_t.number_of_nodes() == 40

    # 2. Espolón diagonal a 45° de 2 pasos (~2.83 px) sobre tronco horizontal
    skel_d = np.zeros((30, 50), dtype=bool)
    skel_d[15, 5:45] = True
    skel_d[16, 26] = True
    skel_d[17, 27] = True
    G_d = prune_skeleton_graph(build_skeleton_graph(skel_d), min_branch_length_px=6.0)
    assert all(d <= 2 for _, d in G_d.degree())

    # 3. Estrella corta de 3 brazos < min_branch_length_px: NO debe destruirse completamente
    skel_star = np.zeros((30, 30), dtype=bool)
    skel_star[15, 15] = True
    skel_star[15, 16:19] = True  # brazo derecho 3 px
    skel_star[15, 12:15] = True  # brazo izquierdo 3 px
    skel_star[16:19, 15] = True  # brazo inferior 3 px
    G_star = prune_skeleton_graph(build_skeleton_graph(skel_star), min_branch_length_px=6.0)
    assert G_star.number_of_nodes() == 7  # se poda 1 brazo, quedan 2 formando línea continua de 7 nodos

    # 4. Hueco interno de 3x3 dentro de una barra: binary_fill_holes evita bucle cerrado / bifurcaciones falsas
    mask_hole = np.zeros((80, 140), dtype=bool)
    mask_hole[35:46, 15:125] = True
    mask_hole[39:42, 68:71] = False  # hueco interno 3x3
    an = analyze_skeleton_topology(mask_hole, min_branch_length_px=6.0)
    assert an.n_junctions == 0
    assert an.n_branches == 1


def test_orientation_no_vertical_bias_on_isotropic_blob() -> None:
    """Una mancha circular isotrópica no debe clasificarse como 'Vertical' por arctan2(0, 0)."""
    yy, xx = np.mgrid[0:100, 0:100]
    disk = ((yy - 50) ** 2 + (xx - 50) ** 2) <= 16**2
    skel = np.zeros_like(disk)
    skel[50, 50] = True
    ang, label, _ = estimate_crack_orientation(disk, skel, width_mean_px=12.0, coherence_threshold=0.30)
    assert label == "Indeterminada"
    assert ang is None

    # Barra horizontal -> Horizontal; Barra vertical -> Vertical
    h_mask = np.zeros((100, 140), dtype=bool)
    h_mask[47:53, 15:125] = True
    an_h = analyze_skeleton_topology(h_mask)
    _, lbl_h, _ = estimate_crack_orientation(an_h.filled_mask, an_h.pruned_skeleton, width_mean_px=6.0)
    assert lbl_h == "Horizontal"

    v_mask = np.zeros((140, 100), dtype=bool)
    v_mask[15:125, 47:53] = True
    an_v = analyze_skeleton_topology(v_mask)
    _, lbl_v, _ = estimate_crack_orientation(an_v.filled_mask, an_v.pruned_skeleton, width_mean_px=6.0)
    assert lbl_v == "Vertical"


@pytest.mark.parametrize("tilt_deg", [15.0, 30.0])
def test_aruco_four_marker_homography_recovers_scale_within_2pct(tilt_deg: float) -> None:
    """Recuperación de escala < 2 % tras proyección de perspectiva sintética (15° y 30°) con 4 marcadores ArUco."""
    frame_mm = 250.0
    marker_mm = 30.0
    base_px_per_mm = 6.0
    board_rgb, _ = generate_aruco_frame_board(
        frame_size_mm=frame_mm,
        marker_size_mm=marker_mm,
        px_per_mm=base_px_per_mm,
        margin_mm=15.0,
    )

    # Dibujar una fisura negra exacta de ancho 2.5 mm (= 15 px) y longitud 100 mm en el centro de la ventana
    h, w = board_rgb.shape[:2]
    cy, cx = h // 2, w // 2
    true_width_mm = 2.5
    true_width_px = int(round(true_width_mm * base_px_per_mm))  # 15 px
    y_start = cy - true_width_px // 2
    board_rgb[y_start : y_start + true_width_px, cx - 300 : cx + 300] = (20, 20, 20)

    # Aplicar homografía proyectiva simulando inclinación de cámara alrededor del eje X
    f = 1.2 * w
    theta = math.radians(tilt_deg)
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta), -math.sin(theta)],
            [0.0, math.sin(theta), math.cos(theta)],
        ],
        dtype=np.float64,
    )
    T = np.eye(3, dtype=np.float64)
    T[0, 2] = -w / 2.0
    T[1, 2] = -h / 2.0
    H_plane = np.column_stack([R[:, 0], R[:, 1], np.array([0.0, 0.0, f * 1.35])])
    H_warp = K @ H_plane @ T
    H_warp /= H_warp[2, 2]

    warped = cv2.warpPerspective(board_rgb, H_warp, (w, h), borderValue=(220, 220, 220))

    rect_rgb, cal = detect_and_rectify_aruco_frame(
        warped,
        frame_size_mm=frame_mm,
        marker_size_mm=marker_mm,
        target_px_per_mm=base_px_per_mm,
    )
    assert cal.rectified_perspective is True
    assert len(cal.detected_marker_ids) == 4
    assert cal.px_per_mm_effective is not None

    # Extraer fisura en la ventana central usando punto medio fotométrico real (245 + 20) / 2 = 132.5 y perfil continuo
    gray_rect = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2GRAY)
    inner = np.zeros_like(gray_rect, dtype=bool)
    pad = int(round((marker_mm + 15.0) * cal.px_per_mm_effective))
    inner[pad:-pad, pad:-pad] = True
    prob_rect = np.clip((245.0 - gray_rect.astype(np.float32)) / 225.0, 0.0, 1.0)
    crack_mask = (gray_rect < 132.5) & inner

    instances = extract_crack_instances(crack_mask, prob_map=prob_rect, min_area_px=20, min_length_px=20.0)
    assert len(instances) == 1

    # 1. Recuperación de escala métrica dentro del bastidor de 4 marcadores (< 2 % sobre patrón de 100 mm)
    bx0, _, bx1, _ = instances[0].bbox_px
    recovered_len_mm = (bx1 - bx0) / cal.px_per_mm_effective
    scale_err = abs(recovered_len_mm - 100.0) / 100.0
    assert scale_err < 0.02, f"tilt={tilt_deg}°: scale_err={scale_err:.3%} (len={recovered_len_mm:.2f} mm)"

    # 2. Error de ancho de fisura tras doble remuestreo proyectivo (< 5 %, muy por debajo del límite 8 %)
    measured_mm = instances[0].metrics_px.width_mean_px / cal.px_per_mm_effective
    width_err = abs(measured_mm - true_width_mm) / true_width_mm
    assert width_err < 0.05, f"tilt={tilt_deg}°: true={true_width_mm} mm, measured={measured_mm:.3f} mm (err={width_err:.2%})"


def test_manual_calibration_and_explicit_rescale() -> None:
    cal = calibrate_two_points((10.0, 20.0), (110.0, 20.0), known_length_mm=10.0)
    assert cal.px_per_mm_effective == pytest.approx(10.0)
    assert cal.rectified_perspective is False

    # Reescalado explícito de 4000 px -> 640 px corrige el factor 0.16x de Tesa_V0
    rescaled = rescale_px_per_mm(8.0, original_width_px=4000, working_width_px=640)
    assert rescaled == pytest.approx(1.28)


def test_reticular_closed_loop_preserved_and_prob_map_hole_no_collapse() -> None:
    """Los huecos pequeños (<=128 px) se rellenan, pero un bucle reticular grande NO se rellena sólido."""
    mask_loop = np.zeros((200, 200), dtype=bool)
    mask_loop[50:55, 50:150] = True
    mask_loop[145:150, 50:150] = True
    mask_loop[50:150, 50:55] = True
    mask_loop[50:150, 145:150] = True

    an_loop = analyze_skeleton_topology(mask_loop, min_branch_length_px=6.0)
    est_loop = estimate_crack_width(an_loop)
    assert int(an_loop.filled_mask.sum()) == int(mask_loop.sum())
    assert abs(est_loop.width_mean_px - 5.0) / 5.0 < 0.05

    # Vacío interno 4x4 dentro de un prob_map continuo no debe colapsar el ancho a 0.5 px
    mask = np.zeros((100, 160), dtype=bool)
    mask[45:55, 20:140] = True
    prob = mask.astype(np.float32)
    mask[48:52, 78:82] = False
    prob[48:52, 78:82] = 0.2
    an_h = analyze_skeleton_topology(mask)
    est_h = estimate_crack_width(an_h, prob_map=prob)
    assert abs(est_h.width_mean_px - 10.0) < 0.25


def test_classic_segmentation_wide_thin_shadows_noise_and_roi_confinement() -> None:
    """Verifica robustez de segment_cracks_classic: grietas finas y muy anchas, sombras, ruido y ROI."""
    from tesa_inspect.vision.segmentation_classic import segment_cracks_classic

    rng = np.random.default_rng(99)

    # 1. Hormigón ruidoso limpio (std=18) -> 0 falsos positivos
    noisy = np.clip(rng.normal(180, 18, (320, 320)), 0, 255).astype(np.uint8)
    m_noisy, _ = segment_cracks_classic(np.stack([noisy] * 3, axis=-1))
    assert int(m_noisy.sum()) == 0

    # 2. Escalones fuertes de sombra (diagonal, horizontal, vertical) -> 0 falsos positivos
    yy, xx = np.mgrid[0:320, 0:320]
    for cond in (xx + yy > 320, yy > 160, xx > 160):
        sh = np.clip(np.where(cond, 190, 110).astype(np.float32) + rng.normal(0, 6, (320, 320)), 0, 255).astype(np.uint8)
        m_sh, _ = segment_cracks_classic(np.stack([sh] * 3, axis=-1))
        assert int(m_sh.sum()) == 0

    # 3. Grietas finas (W=1, 4 px) y muy anchas (>10-20 % ROI: W=45, 70 px)
    base = np.clip(rng.normal(190, 6, (300, 300)), 0, 255).astype(np.uint8)
    for tw in (1, 4, 45, 70):
        img = np.stack([base.copy()] * 3, axis=-1)
        # Usar relleno rectangular exacto de altura tw para ground truth sin redondeo de cv2.line
        y0 = 150 - tw // 2
        img[y0 : y0 + tw, 30:270] = (35, 35, 35)
        m_c, _ = segment_cracks_classic(img)
        assert int(m_c.sum()) > 0, f"Grieta W={tw}px no detectada"
        an = analyze_skeleton_topology(m_c)
        est = estimate_crack_width(an)
        assert abs(est.width_mean_px - tw) / float(tw) < 0.12, f"W={tw}px: medido={est.width_mean_px:.2f}"

    # 4. Confinamiento estricto a ROI: grieta oscura fuera de la ROI no debe fugarse dentro
    img_roi = np.stack([base.copy()] * 3, axis=-1)
    img_roi[145:155, 10:290] = (20, 20, 20)
    roi_m = np.zeros((300, 300), dtype=bool)
    roi_m[10:120, 10:290] = True
    m_r, _ = segment_cracks_classic(img_roi, roi_mask=roi_m)
    assert int(m_r.sum()) == 0

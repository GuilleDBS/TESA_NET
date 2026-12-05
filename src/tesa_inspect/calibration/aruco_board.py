"""Calibración automática con bastidor rígido multi-marcador ArUco (4 esquinas) y rectificación proyectiva."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from tesa_inspect.schemas import CalibrationMode, CalibrationResult

ARUCO_DICT_MAP: dict[str, int] = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
}


def _get_aruco_dictionary(dict_name: str) -> cv2.aruco.Dictionary:
    if dict_name not in ARUCO_DICT_MAP:
        raise ValueError(f"Diccionario ArUco no soportado: {dict_name}. Opciones: {sorted(ARUCO_DICT_MAP)}")
    return cv2.aruco.getPredefinedDictionary(ARUCO_DICT_MAP[dict_name])


def _marker_world_corners_mm(
    frame_size_mm: float,
    marker_size_mm: float,
    marker_ids: Sequence[int] = (0, 1, 2, 3),
) -> dict[int, np.ndarray]:
    """Coordenadas físicas (mm) de las 4 esquinas (TL, TR, BR, BL) de los 4 marcadores del bastidor."""
    if len(marker_ids) != 4:
        raise ValueError("El bastidor ArUco requiere exactamente 4 IDs de marcadores (TL, TR, BR, BL).")
    if marker_size_mm <= 0 or frame_size_mm <= 2.2 * marker_size_mm:
        raise ValueError("frame_size_mm debe ser mayor que 2.2 * marker_size_mm para dejar ventana central abierta.")

    m = float(marker_size_mm)
    f = float(frame_size_mm)
    origins = [
        (0.0, 0.0),          # ID 0: superior izquierda
        (f - m, 0.0),        # ID 1: superior derecha
        (f - m, f - m),      # ID 2: inferior derecha
        (0.0, f - m),        # ID 3: inferior izquierda
    ]
    out: dict[int, np.ndarray] = {}
    for mid, (ox, oy) in zip(marker_ids, origins):
        out[int(mid)] = np.array(
            [
                [ox, oy],
                [ox + m, oy],
                [ox + m, oy + m],
                [ox, oy + m],
            ],
            dtype=np.float32,
        )
    return out


def generate_aruco_frame_board(
    *,
    frame_size_mm: float = 250.0,
    marker_size_mm: float = 30.0,
    px_per_mm: float = 4.0,
    dict_name: str = "DICT_4X4_50",
    marker_ids: Sequence[int] = (0, 1, 2, 3),
    margin_mm: float = 10.0,
) -> tuple[np.ndarray, float]:
    """Genera una imagen RGB del bastidor ArUco de 4 esquinas con ventana central blanca abierta."""
    aruco_dict = _get_aruco_dictionary(dict_name)
    total_mm = frame_size_mm + 2.0 * margin_mm
    side_px = int(round(total_mm * px_per_mm))
    canvas = np.full((side_px, side_px, 3), 245, dtype=np.uint8)

    corners_mm = _marker_world_corners_mm(frame_size_mm, marker_size_mm, marker_ids)
    marker_px = max(16, int(round(marker_size_mm * px_per_mm)))

    for mid, pts in corners_mm.items():
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, int(mid), marker_px)
        x0 = int(round((pts[0, 0] + margin_mm) * px_per_mm))
        y0 = int(round((pts[0, 1] + margin_mm) * px_per_mm))
        canvas[y0 : y0 + marker_px, x0 : x0 + marker_px] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2RGB)

    # Dibujar borde fino del marco de referencia exterior
    m0 = int(round(margin_mm * px_per_mm))
    m1 = int(round((margin_mm + frame_size_mm) * px_per_mm))
    cv2.rectangle(canvas, (m0, m0), (m1, m1), (80, 80, 80), 1)
    return canvas, float(px_per_mm)


def _estimate_tilt_deg_from_homography(
    H_img_to_world: np.ndarray,
    img_shape: tuple[int, int],
) -> float:
    """Estima el ángulo de inclinación fuera de plano (grados) a partir de la homografía."""
    h, w = img_shape
    # Aproximación de intrínsecos estándar (focal ~ 0.9 * max(w, h))
    f_est = 0.9 * float(max(w, h))
    K = np.array([[f_est, 0.0, w / 2.0], [0.0, f_est, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    try:
        H_world_to_img = np.linalg.inv(H_img_to_world)
        M = np.linalg.inv(K) @ H_world_to_img
        r1 = M[:, 0]
        r2 = M[:, 1]
        norm_scale = 0.5 * (np.linalg.norm(r1) + np.linalg.norm(r2))
        if norm_scale <= 1e-12:
            return 0.0
        r1 = r1 / norm_scale
        r2 = r2 / norm_scale
        r3 = np.cross(r1, r2)
        n3 = np.linalg.norm(r3)
        if n3 <= 1e-12:
            return 0.0
        cos_theta = float(np.clip(abs(r3[2] / n3), 0.0, 1.0))
        return float(math.degrees(math.acos(cos_theta)))
    except np.linalg.LinAlgError:
        return 0.0


def detect_and_rectify_aruco_frame(
    rgb: np.ndarray,
    *,
    frame_size_mm: float = 250.0,
    marker_size_mm: float = 30.0,
    dict_name: str = "DICT_4X4_50",
    marker_ids: Sequence[int] = (0, 1, 2, 3),
    target_px_per_mm: float | None = None,
    max_output_side_px: int = 4500,
) -> tuple[np.ndarray, CalibrationResult]:
    """Detecta marcadores ArUco del bastidor y rectifica la imagen en resolución nativa métrica."""
    aruco_dict = _get_aruco_dictionary(dict_name)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners_list, ids, _ = detector.detectMarkers(gray)

    if ids is None or len(ids) == 0:
        return rgb, CalibrationResult(
            mode=CalibrationMode.UNSCALED,
            px_per_mm_effective=None,
            rectified_perspective=False,
            warnings=["No se detectaron marcadores ArUco en la fotografía."],
        )

    expected_world = _marker_world_corners_mm(frame_size_mm, marker_size_mm, marker_ids)
    # Deduplicar por ID conservando el marcador de mayor perímetro (evita duplicados en el fondo)
    best_by_id: dict[int, tuple[float, np.ndarray, list[float]]] = {}

    for c_arr, raw_id in zip(corners_list, ids.flatten()):
        mid = int(raw_id)
        if mid not in expected_world:
            continue
        pts2d = c_arr.reshape(4, 2).astype(np.float32)
        edges = [float(np.linalg.norm(pts2d[(i + 1) % 4] - pts2d[i])) for i in range(4)]
        perim = sum(edges)
        if mid not in best_by_id or perim > best_by_id[mid][0]:
            best_by_id[mid] = (perim, pts2d, edges)

    src_pts: list[np.ndarray] = []
    dst_pts_mm: list[np.ndarray] = []
    detected_ids: list[int] = []
    marker_edge_px_samples: list[float] = []
    for mid in sorted(best_by_id):
        _, pts2d, edges = best_by_id[mid]
        src_pts.append(pts2d)
        dst_pts_mm.append(expected_world[mid])
        detected_ids.append(mid)
        marker_edge_px_samples.extend(edges)

    if not detected_ids:
        return rgb, CalibrationResult(
            mode=CalibrationMode.UNSCALED,
            px_per_mm_effective=None,
            rectified_perspective=False,
            warnings=[
                f"Se detectaron marcadores ArUco ({[int(x) for x in ids.flatten()]}), "
                f"pero ninguno coincide con los IDs esperados del bastidor {list(marker_ids)}."
            ],
        )

    native_px_per_mm = float(np.median(marker_edge_px_samples) / marker_size_mm)
    warnings: list[str] = []

    if len(detected_ids) < 3:
        warnings.append(
            f"Solo se detectaron {len(detected_ids)} de 4 marcadores del bastidor ({detected_ids}). "
            "No se aplica rectificación proyectiva global para evitar extrapolación mal condicionada."
        )
        return rgb, CalibrationResult(
            mode=CalibrationMode.ARUCO_MULTIMARKER,
            px_per_mm_effective=round(native_px_per_mm, 6),
            rectified_perspective=False,
            detected_marker_ids=sorted(detected_ids),
            frame_size_mm=float(frame_size_mm),
            warnings=warnings,
        )

    src_all = np.vstack(src_pts).astype(np.float32)
    dst_mm_all = np.vstack(dst_pts_mm).astype(np.float32)

    out_px_per_mm = float(target_px_per_mm) if target_px_per_mm is not None else native_px_per_mm
    max_feasible_px_per_mm = float(max_output_side_px) / float(frame_size_mm)
    if out_px_per_mm > max_feasible_px_per_mm:
        out_px_per_mm = max_feasible_px_per_mm
        warnings.append(
            f"Escala de salida acotada a {out_px_per_mm:.2f} px/mm (lado máximo {max_output_side_px} px)."
        )

    dst_px_all = dst_mm_all * out_px_per_mm
    H, _ = cv2.findHomography(src_all, dst_px_all, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if H is None:
        warnings.append("No pudo calcularse una homografía estable; se conserva la escala aproximada sin rectificar.")
        return rgb, CalibrationResult(
            mode=CalibrationMode.ARUCO_MULTIMARKER,
            px_per_mm_effective=round(native_px_per_mm, 6),
            rectified_perspective=False,
            detected_marker_ids=sorted(detected_ids),
            frame_size_mm=float(frame_size_mm),
            warnings=warnings,
        )

    # Error de reproyección en píxeles de salida
    projected = cv2.perspectiveTransform(src_all.reshape(-1, 1, 2), H).reshape(-1, 2)
    reproj_err = float(np.mean(np.linalg.norm(projected - dst_px_all, axis=1)))

    # Estimar ángulo de inclinación a partir de H_img_to_world (en mm)
    H_mm, _ = cv2.findHomography(src_all, dst_mm_all, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    tilt_deg = _estimate_tilt_deg_from_homography(H_mm, rgb.shape[:2]) if H_mm is not None else 0.0

    out_side = max(32, int(round(frame_size_mm * out_px_per_mm)))
    rectified = cv2.warpPerspective(rgb, H, (out_side, out_side), flags=cv2.INTER_CUBIC)

    # Ventana central abierta de hormigón (excluye los 4 marcadores ArUco y el borde rígido del bastidor)
    quiet_margin_mm = max(3.0, 0.02 * float(frame_size_mm))
    pad_px = int(round((float(marker_size_mm) + quiet_margin_mm) * out_px_per_mm))
    inspection_window_px: tuple[int, int, int, int] | None = None
    if 0 < pad_px < (out_side // 2 - 4):
        inspection_window_px = (pad_px, pad_px, out_side - pad_px, out_side - pad_px)

    if len(detected_ids) == 3:
        warnings.append("Se detectaron 3 de 4 marcadores ArUco; rectificación válida pero verificar esquinas.")
    if tilt_deg > 15.0:
        warnings.append(
            f"Ángulo de perspectiva elevado ({tilt_deg:.1f}° > 15°); se recomienda repetir la fotografía más perpendicular."
        )
    if reproj_err > 2.0:
        warnings.append(f"Error medio de reproyección elevado ({reproj_err:.2f} px); verificar planitud del bastidor.")

    return rectified, CalibrationResult(
        mode=CalibrationMode.ARUCO_MULTIMARKER,
        px_per_mm_effective=round(out_px_per_mm, 6),
        rectified_perspective=True,
        tilt_deg=round(tilt_deg, 2),
        reprojection_error_px=round(reproj_err, 3),
        detected_marker_ids=sorted(detected_ids),
        frame_size_mm=float(frame_size_mm),
        inspection_window_px=inspection_window_px,
        warnings=warnings,
    )


def build_aruco_inspection_roi_mask(
    img_shape: tuple[int, int],
    calibration: CalibrationResult,
) -> np.ndarray | None:
    """Construye la máscara booleana de la ventana central abierta del bastidor ArUco (excluye marcadores)."""
    win = calibration.inspection_window_px
    if win is None:
        return None
    h, w = img_shape[:2]
    x0, y0, x1, y1 = win
    x0 = max(0, min(w, int(x0)))
    y0 = max(0, min(h, int(y0)))
    x1 = max(0, min(w, int(x1)))
    y1 = max(0, min(h, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask

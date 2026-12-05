"""Renderizado determinista de overlays por instancia (OpenCV puro, sin fugas Matplotlib)."""

from __future__ import annotations

import cv2
import numpy as np

from tesa_inspect.metrology.instances import RawCrackInstance
from tesa_inspect.schemas import CalibrationResult, CrackInstance, PriorityLevel, ReviewStatus

# Paleta sobria de alto contraste (RGB) por prioridad (sin azul ni naranja)
PRIORITY_COLORS_RGB: dict[PriorityLevel, tuple[int, int, int]] = {
    PriorityLevel.SIN_HALLAZGOS: (75, 85, 99),     # Gris carbón
    PriorityLevel.BAJA: (21, 128, 61),             # Verde bosque
    PriorityLevel.MEDIA: (126, 34, 206),           # Morado sobrio
    PriorityLevel.ALTA: (185, 28, 28),             # Carmesí profundo
}


def _draw_scale_bar(canvas: np.ndarray, px_per_mm: float) -> None:
    """Dibuja una barra de escala métrica legible en la esquina inferior derecha."""
    h, w = canvas.shape[:2]
    target_px = max(60.0, min(220.0, 0.20 * w))
    candidates_mm = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0]
    chosen_mm = min(candidates_mm, key=lambda mm: abs(mm * px_per_mm - target_px))
    bar_px = max(20, int(round(chosen_mm * px_per_mm)))
    if bar_px > w - 40:
        return

    margin = max(12, int(round(0.02 * min(h, w))))
    x2 = w - margin
    x1 = x2 - bar_px
    y_bar = h - margin - 6

    # Caja semitransparente oscura para legibilidad sobre cualquier hormigón
    box_x1 = max(0, x1 - 10)
    box_y1 = max(0, y_bar - 28)
    box_x2 = min(w, x2 + 10)
    box_y2 = min(h, y_bar + 12)
    sub = canvas[box_y1:box_y2, box_x1:box_x2].astype(np.float32)
    canvas[box_y1:box_y2, box_x1:box_x2] = np.clip(sub * 0.35 + 15.0, 0, 255).astype(np.uint8)

    cv2.line(canvas, (x1, y_bar), (x2, y_bar), (245, 245, 245), 3, cv2.LINE_AA)
    cv2.line(canvas, (x1, y_bar - 5), (x1, y_bar + 5), (245, 245, 245), 2, cv2.LINE_AA)
    cv2.line(canvas, (x2, y_bar - 5), (x2, y_bar + 5), (245, 245, 245), 2, cv2.LINE_AA)

    label = f"{chosen_mm:g} mm ({px_per_mm:.1f} px/mm)"
    cv2.putText(
        canvas,
        label,
        (x1, max(16, y_bar - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (250, 250, 250),
        1,
        cv2.LINE_AA,
    )


def render_inspection_overlay(
    rgb: np.ndarray,
    raw_instances: list[RawCrackInstance],
    cracks: list[CrackInstance],
    calibration: CalibrationResult,
) -> np.ndarray:
    """Genera imagen RGB anotada con máscara por instancia, esqueleto, ID, punto crítico y barra de escala."""
    canvas = rgb.copy()
    h, w = canvas.shape[:2]
    crack_by_id = {c.crack_id: c for c in cracks}

    font_scale = max(0.45, min(0.85, min(h, w) / 900.0))
    thickness = max(1, int(round(font_scale * 2.2)))

    # Si existe ventana de inspección ArUco (excluyendo marcadores), delimitarla discretamente
    if calibration.inspection_window_px is not None:
        wx0, wy0, wx1, wy1 = calibration.inspection_window_px
        cv2.rectangle(canvas, (wx0, wy0), (wx1, wy1), (107, 33, 168), 1, cv2.LINE_AA)

    for raw in raw_instances:
        c = crack_by_id.get(raw.crack_id)
        is_discarded = c is not None and c.review_status == ReviewStatus.DESCARTADA
        priority = c.priority if c is not None else PriorityLevel.MEDIA
        color = (120, 120, 120) if is_discarded else PRIORITY_COLORS_RGB[priority]

        x0, y0 = raw.crop_origin_xy
        ch, cw = raw.mask_crop.shape[:2]
        roi = canvas[y0 : y0 + ch, x0 : x0 + cw]

        # Relleno semitransparente de la máscara de fisura
        mask = raw.mask_crop
        if np.any(mask):
            alpha = 0.25 if is_discarded else 0.45
            blended = (roi[mask].astype(np.float32) * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha)
            roi[mask] = np.clip(blended, 0, 255).astype(np.uint8)

        # Esqueleto podado en blanco/amarillo claro para contraste (atenuado si descartada)
        skel = raw.skeleton_crop
        if np.any(skel) and not is_discarded:
            roi[skel] = np.array([250, 245, 210], dtype=np.uint8)

        # Bounding box discreto
        bx0, by0, bx1, by1 = raw.bbox_px
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), color, max(1, thickness))

        # Punto crítico de ancho máximo (fuera de cruces) con retícula carmesí
        if not is_discarded:
            cx, cy = raw.metrics_px.critical_point_xy
            icx, icy = int(round(cx)), int(round(cy))
            rad = max(5, int(round(0.012 * min(h, w))))
            cv2.circle(canvas, (icx, icy), rad, (220, 38, 38), 2, cv2.LINE_AA)
            cv2.circle(canvas, (icx, icy), 2, (255, 255, 255), -1, cv2.LINE_AA)

        # Etiqueta de instancia con medida física o en píxeles
        if is_discarded:
            tag = f"{raw.crack_id} [DESCARTADA]"
        elif c is not None and c.metrics_mm is not None and c.uncertainty_budget is not None:
            tag = f"{raw.crack_id} | {c.metrics_mm.governing_width_mm:.2f}+/-{c.uncertainty_budget.U_k2_mm:.2f} mm"
        else:
            tag = f"{raw.crack_id} | {raw.metrics_px.width_p98_px:.1f} px"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        tx = max(4, min(w - tw - 8, bx0))
        ty = max(th + 8, by0 - 6)
        cv2.rectangle(canvas, (tx - 3, ty - th - 4), (tx + tw + 4, ty + 4), color, -1)
        cv2.putText(
            canvas,
            tag,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    if calibration.px_per_mm_effective is not None:
        _draw_scale_bar(canvas, calibration.px_per_mm_effective)

    return canvas

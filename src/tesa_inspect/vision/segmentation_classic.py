"""Segmentación clásica multiescala en resolución nativa con histéresis estrictamente confinada a ROI."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
from skimage.measure import label, regionprops

from tesa_inspect.metrology.skeleton_graph import fill_small_internal_holes


def _ensure_odd(n: int) -> int:
    n = max(3, int(n))
    return n if (n % 2 == 1) else (n + 1)


def _estimate_noise_sigma(gray_f32: np.ndarray, roi: np.ndarray) -> float:
    """Estimador robusto de ruido de alta frecuencia (Immerkær 3×3) inmune a fisuras y bordes."""
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
    resp = np.abs(cv2.filter2D(gray_f32, cv2.CV_32F, kernel))
    vals = resp[roi]
    if vals.size == 0:
        return 1.0
    # Para ruido N(0, sigma^2), |L| tiene mediana = 0.67449 * 6 * sigma
    return float(np.median(vals) / (0.67448975 * 6.0))


def _is_bilateral_dark_valley(
    gray: np.ndarray,
    labeled: np.ndarray,
    prop_label: int,
    comp_mask: np.ndarray,
    r0: int,
    c0: int,
    pad_d: int,
    min_contrast: float,
) -> bool:
    """Verifica que el componente sea un valle oscuro (más oscuro que AMBOS flancos externos) y no un borde de sombra."""
    h, w = gray.shape[:2]
    ys_c, xs_c = np.nonzero(comp_mask)
    if ys_c.size == 0:
        return False

    ys_g = ys_c + r0
    xs_g = xs_c + c0
    step = max(1, len(ys_g) // 250)
    ys_s, xs_s = ys_g[::step], xs_g[::step]
    c_vals = gray[ys_s, xs_s]

    # Comprobar 4 ejes (0°, 90°, +45°, -45°) exigiendo que AMBOS puntos caigan FUERA del componente.
    # En un escalón de sombra, los ejes transversales tienen 1 lado oscuro (contraste ~0) y el eje paralelo cae dentro.
    dirs = ((0.0, 1.0), (1.0, 0.0), (0.7071, 0.7071), (0.7071, -0.7071))
    best_axis_contrast = -1e6

    for dy, dx in dirs:
        y1 = np.clip(np.round(ys_s + dy * pad_d).astype(int), 0, h - 1)
        x1 = np.clip(np.round(xs_s + dx * pad_d).astype(int), 0, w - 1)
        y2 = np.clip(np.round(ys_s - dy * pad_d).astype(int), 0, h - 1)
        x2 = np.clip(np.round(xs_s - dx * pad_d).astype(int), 0, w - 1)

        both_outside = (labeled[y1, x1] != prop_label) & (labeled[y2, x2] != prop_label)
        if np.sum(both_outside) < max(3, int(0.20 * ys_s.size)):
            continue

        # Comparar medianas de ambos flancos externos (robusto a ruido gaussiano sin emborronar escalones de sombra)
        c_sub = c_vals[both_outside]
        d1 = float(np.median(gray[y1[both_outside], x1[both_outside]] - c_sub))
        d2 = float(np.median(gray[y2[both_outside], x2[both_outside]] - c_sub))
        axis_contrast = min(d1, d2)
        if axis_contrast > best_axis_contrast:
            best_axis_contrast = axis_contrast

    return best_axis_contrast >= min_contrast


def segment_cracks_classic(
    rgb: np.ndarray,
    *,
    roi_mask: np.ndarray | None = None,
    scales_px: Sequence[int] = (5, 11, 21, 35, 51, 81),
    contrast_floor: float = 14.0,
    min_area_px: int = 15,
    max_hole_area_px: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrae grietas oscuras finas y anchas mediante envolvente multiescala + histéresis confinada + filtro de valle."""
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = gray_u8.astype(np.float32)
    h, w = gray.shape[:2]

    if roi_mask is not None:
        roi = roi_mask.astype(bool)
        if roi.shape != (h, w):
            roi = cv2.resize(roi.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        row_idx = np.flatnonzero(np.any(roi, axis=1))
        if row_idx.size == 0:
            empty = np.zeros((h, w), dtype=bool)
            return empty, np.zeros((h, w), dtype=np.float32)
        col_idx = np.flatnonzero(np.any(roi, axis=0))
        roi_y0, roi_y1 = int(row_idx[0]), int(row_idx[-1]) + 1
        roi_x0, roi_x1 = int(col_idx[0]), int(col_idx[-1]) + 1
    else:
        roi = np.ones((h, w), dtype=bool)
        if h == 0 or w == 0:
            empty = np.zeros((h, w), dtype=bool)
            return empty, np.zeros((h, w), dtype=np.float32)
        roi_y0, roi_y1 = 0, h
        roi_x0, roi_x1 = 0, w

    noise_sigma = _estimate_noise_sigma(gray, roi)

    # Escalas hasta ~32 % del lado menor (cubre fisuras anchas 45-100+ px sin ahuecarlas y rápido vía pirámide)
    max_allowed_k = _ensure_odd(max(7, min(121, int(round(0.32 * min(h, w))))))
    effective_scales = sorted({_ensure_odd(min(s, max_allowed_k)) for s in scales_px})

    if not effective_scales:
        empty = np.zeros((h, w), dtype=bool)
        return empty, np.zeros((h, w), dtype=np.float32)

    # Recortar al bounding box de la ROI con margen suficiente para soporte completo de apertura 3×3 + cierre multiescala
    # - Para k <= 35: apertura 3×3 (radio 2) + cierre k×k (radio k - 1) -> soporte exacto k + 1 (+1 resguardo = k + 2)
    # - Para k > 35 (pirámide): cierre ks×ks en escala 1/ds + remuestreo INTER_AREA/INTER_LINEAR -> (ks + 1) * ds + 2
    pad = 0
    ds_step = 1
    for k in effective_scales:
        if k <= 35:
            pad = max(pad, k + 2)
        else:
            ds = max(2, k // 25)
            ks = _ensure_odd(int(round(k / ds)))
            pad = max(pad, (ks + 1) * ds + 2)
            ds_step = math.lcm(ds_step, ds)

    crop_y0 = max(0, roi_y0 - pad)
    crop_x0 = max(0, roi_x0 - pad)
    crop_y1 = min(h, roi_y1 + pad)
    crop_x1 = min(w, roi_x1 + pad)
    # Alinear bordes del recorte a múltiplos de ds para preservar la fase de submuestreo INTER_AREA en escalas k > 35
    if 1 < ds_step <= 12:
        crop_y0 = (crop_y0 // ds_step) * ds_step
        crop_x0 = (crop_x0 // ds_step) * ds_step
        crop_y1 = min(h, ((crop_y1 + ds_step - 1) // ds_step) * ds_step)
        crop_x1 = min(w, ((crop_x1 + ds_step - 1) // ds_step) * ds_step)

    gray_u8_crop = gray_u8[crop_y0:crop_y1, crop_x0:crop_x1]
    gray_crop = gray[crop_y0:crop_y1, crop_x0:crop_x1]
    ch, cw = gray_u8_crop.shape[:2]

    # Apertura 3×3 previa al cierre: suprime picos brillantes de ruido (+3.5*sigma) sin erosionar fisuras oscuras
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    base_for_close = cv2.morphologyEx(gray_u8_crop, cv2.MORPH_OPEN, k3)

    response_crop = np.zeros((ch, cw), dtype=np.float32)
    for k in effective_scales:
        if k <= 35:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            env = cv2.morphologyEx(base_for_close, cv2.MORPH_CLOSE, kernel).astype(np.float32)
        else:
            ds = max(2, k // 25)
            small_w, small_h = max(4, cw // ds), max(4, ch // ds)
            small = cv2.resize(base_for_close, (small_w, small_h), interpolation=cv2.INTER_AREA)
            ks = _ensure_odd(int(round(k / ds)))
            ker_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
            env_s = cv2.morphologyEx(small, cv2.MORPH_CLOSE, ker_s)
            env = cv2.resize(env_s, (cw, ch), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        bh = np.clip(env - gray_crop, 0.0, 255.0)
        np.maximum(response_crop, bh, out=response_crop)

    # Confinar estrictamente la respuesta al interior de la ROI ANTES de la histéresis (evita fugas externas)
    response_roi = np.zeros((h, w), dtype=np.float32)
    roi_crop = roi[crop_y0:crop_y1, crop_x0:crop_x1]
    response_roi[crop_y0:crop_y1, crop_x0:crop_x1] = np.where(roi_crop, response_crop, 0.0)
    roi_vals = response_crop[roi_crop]

    # Estadísticos del fondo sobre el 65 % inferior: inmune a fisuras anchas que ocupen >10-25 % de la ROI
    q65 = float(np.percentile(roi_vals, 65))
    bg_vals = roi_vals[roi_vals <= q65]
    if bg_vals.size < 16:
        bg_vals = roi_vals
    bg_med = float(np.median(bg_vals))
    bg_mad = float(np.median(np.abs(bg_vals - bg_med)))
    bg_sigma = max(1.4826 * bg_mad, noise_sigma, 1.0)
    p99 = float(np.percentile(roi_vals, 99.5))

    high_thr = max(contrast_floor * 1.8, bg_med + 4.8 * bg_sigma, min(0.45 * p99, bg_med + 10.0 * bg_sigma))
    low_thr = max(contrast_floor * 1.25, bg_med + 3.2 * bg_sigma, 0.58 * high_thr)

    if float(np.max(response_roi)) < high_thr:
        prob_norm = np.clip(response_roi / max(high_thr, 1.0), 0.0, 1.0).astype(np.float32)
        return np.zeros((h, w), dtype=bool), prob_norm

    hyst = apply_hysteresis_threshold(response_roi, low_thr, high_thr) & roi

    # Rellenado acotado de pequeños huecos internos (no rellena islas intactas de hormigón en fisuras reticulares)
    filled = fill_small_internal_holes(hyst, max_hole_area_px=max_hole_area_px) & roi

    min_valley_contrast = max(contrast_floor * 0.75, 2.2 * noise_sigma)

    # Filtrar ruido puntual y bordes de sombra conservando grietas finas, anchas y reticulares
    labeled = label(filled, connectivity=2)
    clean_mask = np.zeros((h, w), dtype=bool)
    for prop in regionprops(labeled):
        if prop.area < min_area_px:
            continue
        major = float(prop.axis_major_length)
        minor = max(float(prop.axis_minor_length), 1.0)
        elongation = major / minor
        if not (elongation >= 1.7 or major >= 18.0):
            continue

        r0, c0, r1, c1 = prop.bbox
        comp_local = labeled[r0:r1, c0:c1] == prop.label
        edt_max = float(ndi.distance_transform_edt(comp_local).max())
        pad_d = max(3, min(80, int(math.ceil(edt_max + 3.0))))
        if not _is_bilateral_dark_valley(gray, labeled, prop.label, comp_local, r0, c0, pad_d, min_valley_contrast):
            continue

        clean_mask[labeled == prop.label] = True

    scale_norm = max(float(np.percentile(response_roi[clean_mask], 95)) if np.any(clean_mask) else high_thr, 1.0)
    prob_map = np.clip(response_roi / scale_norm, 0.0, 1.0).astype(np.float32)
    return clean_mask, prob_map

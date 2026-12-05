"""Separación multi-fisura por fotografía (F-01, F-02, ...) con métricas geométricas independientes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.measure import label, regionprops

from tesa_inspect.metrology.orientation import classify_crack_pattern, estimate_crack_orientation
from tesa_inspect.metrology.skeleton_graph import analyze_skeleton_topology
from tesa_inspect.metrology.width_estimator import estimate_crack_width
from tesa_inspect.schemas import CrackMetricsPx


@dataclass
class RawCrackInstance:
    """Instancia geométrica individual antes de aplicar calibración física y evaluación normativa."""

    crack_id: str
    bbox_px: tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    mask_crop: np.ndarray               # bool (h_c, w_c)
    skeleton_crop: np.ndarray           # bool (h_c, w_c)
    crop_origin_xy: tuple[int, int]     # (x0, y0) en coordenadas de la imagen analizada
    metrics_px: CrackMetricsPx


def extract_crack_instances(
    binary_mask: np.ndarray,
    *,
    prob_map: np.ndarray | None = None,
    min_area_px: int = 15,
    min_length_px: float = 10.0,
    min_branch_length_px: float = 6.0,
    junction_exclusion_factor: float = 1.5,
    coherence_threshold: float = 0.30,
) -> list[RawCrackInstance]:
    """Separa componentes conexos en instancias independientes y calcula su metrología en píxeles."""
    mask = binary_mask.astype(bool)
    if not np.any(mask):
        return []

    h_img, w_img = mask.shape[:2]
    labeled = label(mask, connectivity=2)
    props = regionprops(labeled)

    preliminary: list[RawCrackInstance] = []
    pad = 4

    for prop in props:
        if prop.area < min_area_px:
            continue

        min_row, min_col, max_row, max_col = prop.bbox
        y0 = max(0, min_row - pad)
        x0 = max(0, min_col - pad)
        y1 = min(h_img, max_row + pad)
        x1 = min(w_img, max_col + pad)

        comp_crop = labeled[y0:y1, x0:x1] == prop.label
        prob_crop = prob_map[y0:y1, x0:x1] if prob_map is not None else None

        skel_analysis = analyze_skeleton_topology(
            comp_crop,
            min_branch_length_px=min_branch_length_px,
        )
        if skel_analysis.total_length_px < min_length_px:
            continue

        width_est = estimate_crack_width(
            skel_analysis,
            prob_map=prob_crop,
            junction_exclusion_factor=junction_exclusion_factor,
        )
        orient_deg, orient_label, coh_mean = estimate_crack_orientation(
            skel_analysis.filled_mask,
            skel_analysis.pruned_skeleton,
            width_mean_px=width_est.width_mean_px,
            coherence_threshold=coherence_threshold,
        )
        pattern = classify_crack_pattern(
            n_junctions=skel_analysis.n_junctions,
            n_branches=skel_analysis.n_branches,
            sinuosity=skel_analysis.sinuosity,
            orientation_label=orient_label,
        )

        crit_y_global = float(y0 + width_est.critical_point_yx[0])
        crit_x_global = float(x0 + width_est.critical_point_yx[1])

        metrics = CrackMetricsPx(
            length_px=round(skel_analysis.total_length_px, 2),
            main_path_length_px=round(skel_analysis.main_path_length_px, 2),
            width_mean_px=round(width_est.width_mean_px, 3),
            width_p95_px=round(width_est.width_p95_px, 3),
            width_p98_px=round(width_est.width_p98_px, 3),
            width_max_no_junctions_px=round(width_est.width_max_no_junctions_px, 3),
            width_max_raw_px=round(width_est.width_max_raw_px, 3),
            area_px=int(np.sum(skel_analysis.filled_mask)),
            sinuosity=round(skel_analysis.sinuosity, 3),
            n_branches=skel_analysis.n_branches,
            n_junctions=skel_analysis.n_junctions,
            orientation_deg=orient_deg,
            orientation_label=orient_label,
            coherence_mean=coh_mean,
            critical_point_xy=(round(crit_x_global, 2), round(crit_y_global, 2)),
            pattern_type=pattern,
            sampled_profiles_count=width_est.sampled_profiles_count,
        )

        preliminary.append(
            RawCrackInstance(
                crack_id="",
                bbox_px=(int(min_col), int(min_row), int(max_col), int(max_row)),
                mask_crop=skel_analysis.filled_mask,
                skeleton_crop=skel_analysis.pruned_skeleton,
                crop_origin_xy=(int(x0), int(y0)),
                metrics_px=metrics,
            )
        )

    # Ordenar de forma determinista por ancho p98 descendente y longitud descendente
    preliminary.sort(
        key=lambda item: (-item.metrics_px.width_p98_px, -item.metrics_px.length_px, item.bbox_px[0], item.bbox_px[1])
    )
    for idx, item in enumerate(preliminary, start=1):
        item.crack_id = f"F-{idx:02d}"

    return preliminary

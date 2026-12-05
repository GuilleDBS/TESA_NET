"""Estimación sub-píxel de ancho de fisura (d_izq + d_der) sin sesgo de paridad ni inflación en cruces T/X."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy import ndimage as ndi

from tesa_inspect.metrology.skeleton_graph import SkeletonAnalysis


@dataclass(frozen=True)
class WidthEstimate:
    """Estadísticos robustos de ancho en píxeles de una instancia de fisura."""

    width_mean_px: float
    width_p95_px: float
    width_p98_px: float
    width_max_no_junctions_px: float
    width_max_raw_px: float
    critical_point_yx: tuple[float, float]
    sampled_profiles_count: int


def _walk_along_branch(
    G: nx.Graph,
    start: tuple[int, int],
    first_step: tuple[int, int],
    max_steps: int = 4,
) -> tuple[int, int]:
    """Avanza hasta max_steps a lo largo de una rama del esqueleto sin cruzar bifurcaciones."""
    prev = start
    curr = first_step
    for _ in range(max_steps - 1):
        if G.degree(curr) != 2:
            break
        nbrs = [nb for nb in G.neighbors(curr) if nb != prev]
        if not nbrs:
            break
        prev, curr = curr, nbrs[0]
    return curr


def _estimate_local_normal(
    G: nx.Graph,
    node: tuple[int, int],
    window_steps: int = 4,
) -> tuple[float, float] | None:
    """Estima el vector normal unitario (ny, nx) perpendicular al esqueleto en el nodo."""
    nbrs = list(G.neighbors(node))
    if len(nbrs) == 2:
        p1 = _walk_along_branch(G, node, nbrs[0], max_steps=window_steps)
        p2 = _walk_along_branch(G, node, nbrs[1], max_steps=window_steps)
        ty = float(p2[0] - p1[0])
        tx = float(p2[1] - p1[1])
    elif len(nbrs) == 1:
        p2 = _walk_along_branch(G, node, nbrs[0], max_steps=window_steps)
        ty = float(p2[0] - node[0])
        tx = float(p2[1] - node[1])
    else:
        return None

    norm = math.hypot(ty, tx)
    if norm <= 1e-6:
        return None
    ty /= norm
    tx /= norm
    # Normal perpendicular a (ty, tx) -> (-tx, ty)
    return (-tx, ty)


def _first_level_crossing(values: np.ndarray, dt: float, level: float = 0.5) -> float:
    """Interpola linealmente el primer cruce por debajo de level a lo largo de un perfil muestreado."""
    if values.size == 0 or values[0] < level:
        return 0.0
    below = np.nonzero(values < level)[0]
    if below.size == 0:
        return float((values.size - 1) * dt)
    idx = int(below[0])
    if idx == 0:
        return 0.0
    v_prev = float(values[idx - 1])
    v_curr = float(values[idx])
    denom = v_prev - v_curr
    frac = (v_prev - level) / denom if denom > 1e-9 else 0.0
    frac = max(0.0, min(1.0, frac))
    return float((idx - 1 + frac) * dt)


def estimate_crack_width(
    skel_analysis: SkeletonAnalysis,
    *,
    prob_map: np.ndarray | None = None,
    junction_exclusion_factor: float = 1.5,
    ray_step_px: float = 0.25,
    level: float = 0.5,
) -> WidthEstimate:
    """Mide el ancho real (d_izq + d_der) sobre perfiles normales excluyendo cruces T/X y sin sesgo de paridad."""
    filled = skel_analysis.filled_mask
    G = skel_analysis.graph
    all_nodes = list(G.nodes())
    if not all_nodes:
        return WidthEstimate(0.0, 0.0, 0.0, 0.0, 0.0, (0.0, 0.0), 0)

    edt = ndi.distance_transform_edt(filled)
    raw_skel_vals = np.array([2.0 * float(edt[y, x]) for y, x in all_nodes], dtype=np.float64)
    width_max_raw_px = float(np.max(raw_skel_vals)) if raw_skel_vals.size else 0.0

    # 1. Filtrar nodos alejados de bifurcaciones/cruces T y X
    j_nodes = skel_analysis.junction_nodes
    j_coords = np.array(j_nodes, dtype=np.float64) if j_nodes else np.empty((0, 2), dtype=np.float64)
    j_radii = (
        np.array([max(2.5, junction_exclusion_factor * float(edt[jy, jx]) + 0.5) for jy, jx in j_nodes], dtype=np.float64)
        if j_nodes
        else np.empty((0,), dtype=np.float64)
    )

    ep_nodes = skel_analysis.endpoint_nodes
    ep_coords = np.array(ep_nodes, dtype=np.float64) if ep_nodes else np.empty((0, 2), dtype=np.float64)
    ep_radii = (
        np.array([max(1.5, 0.85 * float(edt[ey, ex])) for ey, ex in ep_nodes], dtype=np.float64)
        if ep_nodes
        else np.empty((0,), dtype=np.float64)
    )

    deg2_nodes = [n for n in all_nodes if G.degree(n) == 2]
    base_candidates = deg2_nodes if deg2_nodes else all_nodes

    def _filter_nodes(nodes: list[tuple[int, int]], exclude_endpoints: bool) -> list[tuple[int, int]]:
        kept: list[tuple[int, int]] = []
        for y, x in nodes:
            if j_coords.shape[0] > 0:
                dists_j = np.hypot(j_coords[:, 0] - y, j_coords[:, 1] - x)
                if np.any(dists_j <= j_radii):
                    continue
            if exclude_endpoints and ep_coords.shape[0] > 0:
                dists_e = np.hypot(ep_coords[:, 0] - y, ep_coords[:, 1] - x)
                if np.any(dists_e <= ep_radii):
                    continue
            kept.append((y, x))
        return kept

    valid_nodes = _filter_nodes(base_candidates, exclude_endpoints=True)
    if len(valid_nodes) < 3:
        valid_nodes = _filter_nodes(base_candidates, exclude_endpoints=False)
    if not valid_nodes:
        valid_nodes = base_candidates

    # 2. Preparar campo escalar continuo (prob_map en V2 o máscara binaria en V1/clásico)
    #    Si fill_small_internal_holes rellenó un pequeño vacío donde prob_map < level, elevar solo ese vacío
    #    para que los rayos no colapsen a 0.5 px sin alterar los bordes sub-píxel exteriores.
    if prob_map is not None:
        pm_f32 = prob_map.astype(np.float32)
        field = np.where(filled & (pm_f32 < level), 1.0, pm_f32).astype(np.float32)
    else:
        field = filled.astype(np.float32)

    # 3. Trazado vectorizado de rayos normales bilaterales (d_pos + d_neg)
    nodes_with_normals: list[tuple[tuple[int, int], tuple[float, float]]] = []
    max_edt_valid = 1.0
    for node in valid_nodes:
        normal = _estimate_local_normal(G, node, window_steps=4)
        if normal is not None:
            nodes_with_normals.append((node, normal))
            max_edt_valid = max(max_edt_valid, float(edt[node[0], node[1]]))

    if not nodes_with_normals:
        # Fallback seguro para trazos diminutos de 1-2 px
        y0, x0 = valid_nodes[0]
        w_fb = max(1.0, float(2.0 * edt[y0, x0]))
        return WidthEstimate(w_fb, w_fb, w_fb, w_fb, width_max_raw_px, (float(y0), float(x0)), len(valid_nodes))

    max_ray_len = max(12.0, 2.2 * max_edt_valid + 6.0)
    n_steps = int(math.ceil(max_ray_len / ray_step_px)) + 1
    t_vals = np.arange(n_steps, dtype=np.float32) * float(ray_step_px)

    n_pts = len(nodes_with_normals)
    y0s = np.array([n[0][0] for n in nodes_with_normals], dtype=np.float32)[:, None]
    x0s = np.array([n[0][1] for n in nodes_with_normals], dtype=np.float32)[:, None]
    nys = np.array([n[1][0] for n in nodes_with_normals], dtype=np.float32)[:, None]
    nxs = np.array([n[1][1] for n in nodes_with_normals], dtype=np.float32)[:, None]

    # Rayos en sentido +normal y -normal
    ys_pos = y0s + nys * t_vals[None, :]
    xs_pos = x0s + nxs * t_vals[None, :]
    ys_neg = y0s - nys * t_vals[None, :]
    xs_neg = x0s - nxs * t_vals[None, :]

    samples_pos = ndi.map_coordinates(
        field,
        [ys_pos.ravel(), xs_pos.ravel()],
        order=1,
        mode="constant",
        cval=0.0,
    ).reshape(n_pts, n_steps)

    samples_neg = ndi.map_coordinates(
        field,
        [ys_neg.ravel(), xs_neg.ravel()],
        order=1,
        mode="constant",
        cval=0.0,
    ).reshape(n_pts, n_steps)

    widths = np.empty(n_pts, dtype=np.float64)
    for i in range(n_pts):
        d_pos = _first_level_crossing(samples_pos[i], ray_step_px, level=level)
        d_neg = _first_level_crossing(samples_neg[i], ray_step_px, level=level)
        widths[i] = max(0.5, d_pos + d_neg)

    crit_idx = int(np.argmax(widths))
    crit_y, crit_x = nodes_with_normals[crit_idx][0]

    return WidthEstimate(
        width_mean_px=float(np.mean(widths)),
        width_p95_px=float(np.percentile(widths, 95)),
        width_p98_px=float(np.percentile(widths, 98)),
        width_max_no_junctions_px=float(np.max(widths)),
        width_max_raw_px=width_max_raw_px,
        critical_point_yx=(float(crit_y), float(crit_x)),
        sampled_profiles_count=n_pts,
    )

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


def _first_level_crossings_batch(samples: np.ndarray, dt: float, level: float = 0.5) -> np.ndarray:
    """Vectoriza la interpolación lineal del primer cruce por debajo de level sobre una matriz (N, S)."""
    n_pts, n_steps = samples.shape
    if n_pts == 0:
        return np.empty((0,), dtype=np.float64)
    if n_steps == 0:
        return np.zeros((n_pts,), dtype=np.float64)

    below = samples < level
    has_below = np.any(below, axis=1)
    first_idx = np.argmax(below, axis=1)

    out = np.zeros((n_pts,), dtype=np.float64)
    out[~has_below] = float((n_steps - 1) * dt)

    valid = has_below & (first_idx > 0)
    if np.any(valid):
        rows = np.flatnonzero(valid)
        idx = first_idx[rows]
        v_prev = samples[rows, idx - 1].astype(np.float64)
        v_curr = samples[rows, idx].astype(np.float64)
        denom = v_prev - v_curr
        good = (denom > 1e-9) & np.isfinite(denom)
        safe_denom = np.where(good, denom, 1.0)
        safe_num = np.where(good, v_prev - level, 0.0)
        frac = np.where(good, safe_num / safe_denom, np.where(np.isposinf(v_prev), 1.0, 0.0))
        frac = np.clip(frac, 0.0, 1.0)
        out[rows] = (idx - 1 + frac) * float(dt)
    return out


def _mask_outside_radii(
    cand_coords: np.ndarray,
    excl_coords: np.ndarray,
    excl_radii: np.ndarray,
) -> np.ndarray:
    """Devuelve máscara booleana de candidatos estrictamente fuera de todos los discos de exclusión."""
    n = cand_coords.shape[0]
    m = excl_coords.shape[0]
    keep = np.ones((n,), dtype=bool)
    if n == 0 or m == 0:
        return keep
    # Procesar en bloques acotados (~2 MB) para evitar picos de memoria en fisuras reticulares extensas
    chunk = max(1, 262_144 // m)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        dy = excl_coords[None, :, 0] - cand_coords[start:end, 0:1]
        dx = excl_coords[None, :, 1] - cand_coords[start:end, 1:2]
        keep[start:end] = ~np.any(np.hypot(dy, dx) <= excl_radii[None, :], axis=1)
    return keep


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
    all_arr = np.asarray(all_nodes, dtype=np.intp)
    width_max_raw_px = float(2.0 * np.max(edt[all_arr[:, 0], all_arr[:, 1]]))

    # 1. Filtrar nodos alejados de bifurcaciones/cruces T y X
    j_nodes = skel_analysis.junction_nodes
    if j_nodes:
        j_idx = np.asarray(j_nodes, dtype=np.intp)
        j_coords = j_idx.astype(np.float64)
        j_radii = np.maximum(2.5, junction_exclusion_factor * edt[j_idx[:, 0], j_idx[:, 1]] + 0.5)
    else:
        j_coords = np.empty((0, 2), dtype=np.float64)
        j_radii = np.empty((0,), dtype=np.float64)

    ep_nodes = skel_analysis.endpoint_nodes
    if ep_nodes:
        ep_idx = np.asarray(ep_nodes, dtype=np.intp)
        ep_coords = ep_idx.astype(np.float64)
        ep_radii = np.maximum(1.5, 0.85 * edt[ep_idx[:, 0], ep_idx[:, 1]])
    else:
        ep_coords = np.empty((0, 2), dtype=np.float64)
        ep_radii = np.empty((0,), dtype=np.float64)

    deg2_nodes = [n for n, d in G.degree() if d == 2]
    base_candidates = deg2_nodes if deg2_nodes else all_nodes

    cand_coords = np.asarray(base_candidates, dtype=np.float64)
    keep_j = _mask_outside_radii(cand_coords, j_coords, j_radii)
    keep_both = keep_j.copy()
    if ep_coords.shape[0] > 0 and np.any(keep_j):
        keep_both[keep_j] = _mask_outside_radii(cand_coords[keep_j], ep_coords, ep_radii)

    valid_idx = np.flatnonzero(keep_both)
    if valid_idx.size < 3:
        valid_idx = np.flatnonzero(keep_j)
    if valid_idx.size > 0:
        valid_nodes = [base_candidates[int(i)] for i in valid_idx]
    else:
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

    d_pos = _first_level_crossings_batch(samples_pos, ray_step_px, level=level)
    d_neg = _first_level_crossings_batch(samples_neg, ray_step_px, level=level)
    widths = np.maximum(0.5, d_pos + d_neg)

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

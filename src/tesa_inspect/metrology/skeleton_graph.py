"""Rellenado de huecos, grafo topológico 8-conexo sin atajos falsos, poda segura y longitud euclidiana."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

SQRT2 = math.sqrt(2.0)


@dataclass
class SkeletonAnalysis:
    """Resultado del análisis topológico del esqueleto de una instancia de fisura."""

    filled_mask: np.ndarray        # bool (H, W)
    raw_skeleton: np.ndarray       # bool (H, W)
    pruned_skeleton: np.ndarray    # bool (H, W)
    graph: nx.Graph                # Nodos (y, x) con peso euclidiano en aristas
    junction_nodes: list[tuple[int, int]]
    endpoint_nodes: list[tuple[int, int]]
    total_length_px: float
    main_path_length_px: float
    sinuosity: float
    n_junctions: int
    n_branches: int


def build_skeleton_graph(skel_bool: np.ndarray) -> nx.Graph:
    """Construye un grafo topológico sin triángulos diagonales redundantes en esquinas 90° o uniones T."""
    G = nx.Graph()
    ys, xs = np.nonzero(skel_bool)
    if len(ys) == 0:
        return G

    pixel_set: set[tuple[int, int]] = set(zip(ys.tolist(), xs.tolist()))
    for node in pixel_set:
        G.add_node(node)

    # 1. Aristas ortogonales (4-conexas, peso = 1.0)
    for y, x in pixel_set:
        if (y, x + 1) in pixel_set:
            G.add_edge((y, x), (y, x + 1), weight=1.0)
        if (y + 1, x) in pixel_set:
            G.add_edge((y, x), (y + 1, x), weight=1.0)

    # 2. Aristas diagonales (peso = sqrt(2)) SOLO si no existe puente 4-conexo compartido
    for y, x in pixel_set:
        if (y + 1, x + 1) in pixel_set:
            if (y + 1, x) not in pixel_set and (y, x + 1) not in pixel_set:
                G.add_edge((y, x), (y + 1, x + 1), weight=SQRT2)
        if (y + 1, x - 1) in pixel_set:
            if (y + 1, x) not in pixel_set and (y, x - 1) not in pixel_set:
                G.add_edge((y, x), (y + 1, x - 1), weight=SQRT2)

    return G


def _find_spur_branches(G: nx.Graph) -> list[tuple[float, list[tuple[int, int]]]]:
    """Encuentra todas las ramas terminales (extremo deg=1 hasta la primera bifurcación deg>=3)."""
    spurs: list[tuple[float, list[tuple[int, int]]]] = []
    endpoints = [n for n, d in G.degree() if d == 1]

    for ep in endpoints:
        path = [ep]
        length = 0.0
        prev = None
        curr = ep

        while True:
            nbrs = [nb for nb in G.neighbors(curr) if nb != prev]
            if not nbrs:
                break
            if len(nbrs) > 1:
                # Llegó a una bifurcación (deg >= 3)
                spurs.append((length, path))
                break
            nxt = nbrs[0]
            length += float(G[curr][nxt]["weight"])
            if G.degree(nxt) >= 3:
                # nxt es la bifurcación; no se elimina nxt, solo path
                spurs.append((length, path))
                break
            if G.degree(nxt) == 1:
                # Componente simple sin bifurcaciones (extremo a extremo): no es espolón
                break
            path.append(nxt)
            prev, curr = curr, nxt

    return spurs


def prune_skeleton_graph(G: nx.Graph, min_branch_length_px: float = 6.0) -> nx.Graph:
    """Poda iterativamente el espolón más corto < min_branch_length_px sin destruir estrellas ni troncos."""
    pruned = G.copy()
    if min_branch_length_px <= 0.0 or pruned.number_of_nodes() <= 2:
        return pruned

    while True:
        spurs = _find_spur_branches(pruned)
        candidates = [(length, nodes) for length, nodes in spurs if length < min_branch_length_px]
        if not candidates:
            break
        # Podar de uno en uno empezando por el espolón más corto (evita borrar 3 brazos de estrella a la vez)
        candidates.sort(key=lambda item: (item[0], len(item[1])))
        _, nodes_to_remove = candidates[0]
        pruned.remove_nodes_from(nodes_to_remove)

    return pruned


def _count_junction_clusters(G: nx.Graph, junction_nodes: list[tuple[int, int]]) -> int:
    """Agrupa nodos de bifurcación adyacentes (ej. cruce en X dividido en dos Y contiguas)."""
    if not junction_nodes:
        return 0
    sub = G.subgraph(junction_nodes)
    return int(nx.number_connected_components(sub))


def _compute_main_path_and_sinuosity(G: nx.Graph) -> tuple[float, float]:
    """Calcula la longitud euclidiana del camino principal (diámetro geodésico) y su sinuosidad >= 1.0."""
    if G.number_of_nodes() <= 1 or G.number_of_edges() == 0:
        return 0.0, 1.0

    # Trabajar sobre el componente conexo de mayor longitud total
    components = list(nx.connected_components(G))
    best_comp = max(
        components,
        key=lambda c: sum(G[u][v]["weight"] for u, v in G.subgraph(c).edges()),
    )
    sub = G.subgraph(best_comp)

    endpoints = [n for n, d in sub.degree() if d == 1]
    if len(endpoints) >= 2:
        # Doble Dijkstra desde extremos para obtener diámetro geodésico en árboles/grafos casi arbóreos
        best_dist = -1.0
        best_pair: tuple[tuple[int, int], tuple[int, int]] | None = None

        # Si hay pocos extremos (<= 24), evaluar todos los pares para exactitud total
        if len(endpoints) <= 24:
            for i, src in enumerate(endpoints):
                dists = nx.single_source_dijkstra_path_length(sub, src, weight="weight")
                for dst in endpoints[i + 1 :]:
                    d = float(dists.get(dst, 0.0))
                    if d > best_dist:
                        best_dist = d
                        best_pair = (src, dst)
        else:
            d0 = nx.single_source_dijkstra_path_length(sub, endpoints[0], weight="weight")
            far1 = max(d0, key=lambda k: d0[k])
            d1 = nx.single_source_dijkstra_path_length(sub, far1, weight="weight")
            far2 = max(d1, key=lambda k: d1[k])
            best_dist = float(d1[far2])
            best_pair = (far1, far2)

        if best_pair is not None and best_dist > 0.0:
            (y1, x1), (y2, x2) = best_pair
            chord = math.hypot(float(y2 - y1), float(x2 - x1))
            sinuosity = max(1.0, best_dist / chord) if chord > 1e-6 else 1.0
            return best_dist, sinuosity

    # Caso borde: bucle cerrado sin extremos
    total_len = float(sum(sub[u][v]["weight"] for u, v in sub.edges()))
    return total_len, 1.0


def _count_macro_branches(G: nx.Graph, junction_nodes: list[tuple[int, int]]) -> int:
    """Cuenta ramas reales (segmentos entre extremos y/o clústeres de bifurcación)."""
    if G.number_of_nodes() == 0:
        return 0
    if not junction_nodes:
        return int(nx.number_connected_components(G))

    jset = set(junction_nodes)
    non_j = [n for n in G.nodes() if n not in jset]
    if not non_j:
        return 1
    rem = G.subgraph(non_j)
    return int(nx.number_connected_components(rem))


def fill_small_internal_holes(mask_bool: np.ndarray, max_hole_area_px: int = 128) -> np.ndarray:
    """Rellena únicamente huecos internos pequeños (áridos/reflejos) sin colapsar bucles reticulares reales."""
    mask = mask_bool.astype(bool)
    if max_hole_area_px <= 0 or not np.any(mask):
        return mask

    inv = ~mask
    lbl_bg, n_bg = ndi.label(inv)
    if n_bg <= 1:
        # Un único componente de fondo conectado al borde -> no hay huecos internos
        return mask

    border_lbls = set(
        np.unique(
            np.concatenate([lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]])
        ).tolist()
    )
    counts = np.bincount(lbl_bg.ravel())
    fill_ids = [lid for lid in range(1, n_bg + 1) if lid not in border_lbls and counts[lid] <= max_hole_area_px]
    if not fill_ids:
        return mask
    return mask | np.isin(lbl_bg, fill_ids)


def analyze_skeleton_topology(
    mask_bool: np.ndarray,
    *,
    min_branch_length_px: float = 6.0,
    max_hole_area_px: int = 128,
) -> SkeletonAnalysis:
    """Rellena huecos internos pequeños, esqueletiza, poda espolones y calcula métricas topológicas exactas."""
    filled = fill_small_internal_holes(mask_bool, max_hole_area_px=max_hole_area_px)
    raw_skel = skeletonize(filled)

    G_raw = build_skeleton_graph(raw_skel)
    G_pruned = prune_skeleton_graph(G_raw, min_branch_length_px=min_branch_length_px)

    pruned_skel = np.zeros_like(raw_skel, dtype=bool)
    for y, x in G_pruned.nodes():
        pruned_skel[y, x] = True

    junction_nodes = [n for n, d in G_pruned.degree() if d >= 3]
    endpoint_nodes = [n for n, d in G_pruned.degree() if d == 1]

    if G_pruned.number_of_edges() > 0:
        total_length_px = float(sum(d["weight"] for _, _, d in G_pruned.edges(data=True)))
    elif G_pruned.number_of_nodes() == 1:
        total_length_px = 1.0
    else:
        total_length_px = 0.0

    main_path_length_px, sinuosity = _compute_main_path_and_sinuosity(G_pruned)
    n_junctions = _count_junction_clusters(G_pruned, junction_nodes)
    n_branches = _count_macro_branches(G_pruned, junction_nodes)

    return SkeletonAnalysis(
        filled_mask=filled,
        raw_skeleton=raw_skel,
        pruned_skeleton=pruned_skel,
        graph=G_pruned,
        junction_nodes=junction_nodes,
        endpoint_nodes=endpoint_nodes,
        total_length_px=total_length_px,
        main_path_length_px=main_path_length_px,
        sinuosity=sinuosity,
        n_junctions=n_junctions,
        n_branches=n_branches,
    )

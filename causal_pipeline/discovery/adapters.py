"""
Adaptadores: salidas nativas de causal-learn / lingam / tigramite → ``CausalGraph``.

Este es el ÚNICO módulo que conoce las codificaciones propias de cada librería.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..graph import CausalGraph, Edge, Mark

__all__ = [
    "from_causallearn", "to_causallearn",
    "from_lingam", "to_lingam",
    "from_varlingam", "to_varlingam",
    "from_tigramite", "to_tigramite",
]

# causal-learn: g[a, b] es la marca JUNTO A a en la arista a–b.
_CL_MARK = {-1: Mark.TAIL, 1: Mark.ARROW, 2: Mark.CIRCLE}
_CL_CODE = {Mark.TAIL: -1, Mark.ARROW: 1, Mark.CIRCLE: 2}


def from_causallearn(G, names: Sequence[str]) -> CausalGraph:
    """GeneralGraph o matriz de causal-learn → CausalGraph.

    Codificación: ``g[i,j]=-1, g[j,i]=1`` ⇒ i→j; ``-1,-1`` ⇒ i---j; ``1,1`` ⇒ i<->j;
    ``2`` = círculo junto al nodo de la fila.
    """
    g = np.asarray(getattr(G, "graph", G))
    p = g.shape[0]
    if len(names) != p:
        raise ValueError("names no coincide con la dimensión del grafo")
    out = CausalGraph(names)
    for i in range(p):
        for j in range(i + 1, p):
            a, b = int(g[i, j]), int(g[j, i])
            if a == 0 and b == 0:
                continue
            if a == 0 or b == 0 or a not in _CL_MARK or b not in _CL_MARK:
                raise ValueError(f"Codificación causal-learn inválida en ({i},{j}): {a},{b}")
            out.add_edge(Edge(names[i], names[j], 0, _CL_MARK[a], _CL_MARK[b]))
    return out


def to_causallearn(graph: CausalGraph) -> np.ndarray:
    """Inverso de ``from_causallearn`` (solo lag 0)."""
    p = len(graph.nodes)
    g = np.zeros((p, p), dtype=int)
    for e in graph.edges():
        if e.lag:
            continue
        i, j = graph.index(e.source), graph.index(e.target)
        g[i, j] = _CL_CODE[Mark(e.mark_source)]
        g[j, i] = _CL_CODE[Mark(e.mark_target)]
    return g


def from_lingam(B, names: Sequence[str], threshold: float = 0.0) -> CausalGraph:
    """Matriz de lingam (``B[i,j]≠0`` ⇒ j→i) → CausalGraph (DAG)."""
    B = np.asarray(B, dtype=float)
    out = CausalGraph(names)
    p = B.shape[0]
    for i in range(p):
        for j in range(p):
            if i != j and abs(B[i, j]) > threshold:
                if out.adjacent(names[j], names[i]):
                    continue  # no debería ocurrir en un DAG de lingam
                out.add_edge(Edge(names[j], names[i]))
    return out


def to_lingam(graph: CausalGraph) -> np.ndarray:
    """Inverso de ``from_lingam``: ``B[i,j]=1`` si j→i."""
    return graph.to_amat(0, "directed").T.astype(float)


def from_varlingam(adjacency_matrices, names: Sequence[str], threshold: float = 0.0) -> CausalGraph:
    """``M_k[i,j]≠0`` ⇒ x_j(t−k)→x_i(t). Acepta lista (L+1, p, p) o bloque (p, p·(L+1))."""
    M = np.asarray(adjacency_matrices, dtype=float)
    p = len(names)
    if M.ndim == 2:
        M = np.stack(np.split(M, M.shape[1] // p, axis=1))
    out = CausalGraph(names, max_lag=M.shape[0] - 1)
    for k in range(M.shape[0]):
        for i in range(p):
            for j in range(p):
                if k == 0 and i == j:
                    continue
                if abs(M[k, i, j]) > threshold:
                    if k == 0 and out.adjacent(names[j], names[i]):
                        continue
                    out.add_edge(Edge(names[j], names[i], k))
    return out


def to_varlingam(graph: CausalGraph) -> np.ndarray:
    """Inverso de ``from_varlingam``: arreglo (L+1, p, p)."""
    return np.stack([graph.to_amat(k, "directed").T.astype(float)
                     for k in range(graph.max_lag + 1)])


_TIG_CONTEMP = {
    "-->": (Mark.TAIL, Mark.ARROW, False),
    "<--": (Mark.ARROW, Mark.TAIL, False),
    "o-o": (Mark.CIRCLE, Mark.CIRCLE, False),
    "x-x": (Mark.CIRCLE, Mark.CIRCLE, True),
    "<->": (Mark.ARROW, Mark.ARROW, False),
    "o->": (Mark.CIRCLE, Mark.ARROW, False),
    "<-o": (Mark.ARROW, Mark.CIRCLE, False),
    "---": (Mark.TAIL, Mark.TAIL, False),
}


def from_tigramite(graph, names: Sequence[str], val_matrix=None, p_matrix=None) -> CausalGraph:
    """Grafo de tigramite (p, p, τ+1) de cadenas → CausalGraph con TODOS los rezagos.

    ``graph[i,j,τ]=="-->"`` ⇒ x_i(t−τ)→x_j(t). ``val_matrix`` y ``p_matrix`` se aceptan
    por compatibilidad; los valores se leen aparte con :func:`tigramite_values`.
    """
    g = np.asarray(graph)
    p, _, L = g.shape
    out = CausalGraph(names, max_lag=L - 1)
    for tau in range(L):
        for i in range(p):
            for j in range(p):
                s = str(g[i, j, tau])
                if s == "" or s == "0":
                    continue
                if tau == 0:
                    if i == j or j < i:
                        continue  # la simétrica [j,i,0] lleva la misma información
                    if s not in _TIG_CONTEMP:
                        raise ValueError(f"Marca tigramite desconocida: {s!r}")
                    ms, mt, conf = _TIG_CONTEMP[s]
                    out.add_edge(Edge(names[i], names[j], 0, ms, mt, conflict=conf))
                elif s == "-->":
                    out.add_edge(Edge(names[i], names[j], tau))
                else:
                    raise ValueError(f"Arista rezagada no dirigida en tigramite: {s!r}")
    return out


def to_tigramite(graph: CausalGraph, tau_max: int | None = None) -> np.ndarray:
    """Inverso de ``from_tigramite``."""
    L = (graph.max_lag if tau_max is None else tau_max) + 1
    p = len(graph.nodes)
    g = np.full((p, p, L), "", dtype="<U3")
    for e in graph.edges():
        i, j = graph.index(e.source), graph.index(e.target)
        if e.lag:
            g[i, j, e.lag] = "-->"
            continue
        et = e.edge_type
        g[i, j, 0] = et
        g[j, i, 0] = {"-->": "<--", "o->": "<-o"}.get(et, et)
    return g

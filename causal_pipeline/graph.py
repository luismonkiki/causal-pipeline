"""
Representación única de grafos causales (convención §0.6 de la SPEC).

- Arista ``i → j``: ``source = i``, ``target = j``.
- En matrices de adyacencia del paquete ``amat[i, j] != 0`` ⇔ i→j (fila = causa).
- ``(i, j, lag)`` significa x_i(t−lag) → x_j(t); toda arista con lag > 0 es ``-->``.
- Tipos simétricos (``---``, ``<->``, ``o-o``, ``x-x``) se guardan una sola vez con
  ``source`` = variable de menor índice.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterable, Literal, Sequence

import numpy as np

__all__ = ["Mark", "Edge", "CausalGraph", "enumerate_mec", "mec_size", "EDGE_TYPES"]

EDGE_TYPES = ("-->", "---", "<->", "o->", "o-o", "x-x")
SYMMETRIC_TYPES = ("---", "<->", "o-o", "x-x")


class Mark(str, Enum):
    """Marca de extremo de arista."""

    TAIL = "-"
    ARROW = ">"
    CIRCLE = "o"


# (marca junto a source, marca junto a target) -> tipo
_TYPE_FROM_MARKS = {
    (Mark.TAIL, Mark.ARROW): "-->",
    (Mark.TAIL, Mark.TAIL): "---",
    (Mark.ARROW, Mark.ARROW): "<->",
    (Mark.CIRCLE, Mark.ARROW): "o->",
    (Mark.CIRCLE, Mark.CIRCLE): "o-o",
    (Mark.CIRCLE, Mark.TAIL): "o--",
}
_MARKS_FROM_TYPE = {v: k for k, v in _TYPE_FROM_MARKS.items()}
_MARKS_FROM_TYPE["x-x"] = (Mark.CIRCLE, Mark.CIRCLE)


@dataclass(frozen=True)
class Edge:
    """Arista con marcas en ambos extremos. ``lag`` ≥ 0."""

    source: str
    target: str
    lag: int = 0
    mark_source: Mark = Mark.TAIL
    mark_target: Mark = Mark.ARROW
    conflict: bool = False

    @property
    def edge_type(self) -> str:
        """Tipo textual: ``-->``, ``---``, ``<->``, ``o->``, ``o-o``, ``x-x``."""
        if self.conflict:
            return "x-x"
        key = (Mark(self.mark_source), Mark(self.mark_target))
        if key in _TYPE_FROM_MARKS:
            return _TYPE_FROM_MARKS[key]
        # Marcas invertidas (p. ej. "<--", "<-o"): se describen como su reverso.
        rev = _TYPE_FROM_MARKS.get((key[1], key[0]))
        return rev[::-1].replace(">", "<", 1) if rev else "?"

    @property
    def is_directed(self) -> bool:
        return self.edge_type == "-->"

    @classmethod
    def from_type(cls, source: str, target: str, edge_type: str, lag: int = 0) -> "Edge":
        """Construye una arista a partir de su tipo textual (admite ``<--`` y ``<-o``)."""
        if edge_type == "<--":
            return cls(target, source, lag)
        if edge_type == "<-o":
            return cls(target, source, lag, Mark.CIRCLE, Mark.ARROW)
        if edge_type == "x-x":
            return cls(source, target, lag, Mark.CIRCLE, Mark.CIRCLE, conflict=True)
        if edge_type not in _MARKS_FROM_TYPE:
            raise ValueError(f"Tipo de arista desconocido: {edge_type!r}")
        ms, mt = _MARKS_FROM_TYPE[edge_type]
        return cls(source, target, lag, ms, mt)

    def reversed(self) -> "Edge":
        """Misma arista vista desde el otro extremo (intercambia marcas)."""
        return replace(self, source=self.target, target=self.source,
                       mark_source=self.mark_target, mark_target=self.mark_source)


class CausalGraph:
    """Grafo causal (DAG, CPDAG, PAG o grafo temporal con rezagos)."""

    def __init__(self, nodes: Sequence[str], edges: Iterable[Edge] = (), max_lag: int = 0):
        self.nodes: list[str] = [str(n) for n in nodes]
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("Nombres de nodo duplicados")
        self.max_lag: int = int(max_lag)
        self._idx = {n: i for i, n in enumerate(self.nodes)}
        self._edges: dict[tuple[int, int, int], Edge] = {}
        self.meta: dict = {}  # información auxiliar (p. ej. p-valores nativos); no entra en __eq__
        for e in edges:
            self.add_edge(e)

    # ── Construcción ────────────────────────────────────
    def index(self, name: str) -> int:
        try:
            return self._idx[name]
        except KeyError as exc:
            raise ValueError(f"Nodo desconocido: {name!r}") from exc

    def _key(self, a: str, b: str, lag: int) -> tuple[int, int, int]:
        i, j = self.index(a), self.index(b)
        if lag == 0:
            return (min(i, j), max(i, j), 0)
        return (i, j, lag)

    def _normalize(self, e: Edge) -> Edge:
        """Devuelve la arista en orientación canónica (§0.6)."""
        if e.lag < 0:
            raise ValueError("lag debe ser ≥ 0")
        et = e.edge_type
        if e.lag > 0 and et != "-->":
            raise ValueError(f"Arista rezagada debe ser '-->' (recibido {et!r})")
        if e.lag == 0 and e.source == e.target:
            raise ValueError("Autolazo contemporáneo no permitido")
        i, j = self.index(e.source), self.index(e.target)
        if et.startswith("<") and et not in ("<->",):
            e = e.reversed()
            et = e.edge_type
        if et == "--o":
            e = e.reversed()
        if (et in SYMMETRIC_TYPES or e.conflict) and i > j:
            e = e.reversed()
        return e

    def add_edge(self, e: Edge) -> None:
        """Añade una arista; ValueError si es rezagada no dirigida o si el par ya existe."""
        e = self._normalize(e)
        key = self._key(e.source, e.target, e.lag)
        if key in self._edges:
            raise ValueError(f"Ya existe una arista para ({e.source}, {e.target}, lag={e.lag})")
        self._edges[key] = e
        self.max_lag = max(self.max_lag, e.lag)

    def remove_edge(self, a: str, b: str, lag: int = 0) -> None:
        self._edges.pop(self._key(a, b, lag), None)

    def copy(self) -> "CausalGraph":
        g = CausalGraph(self.nodes, max_lag=self.max_lag)
        g._edges = dict(self._edges)
        return g

    # ── Consulta ────────────────────────────────────────
    def edges(self) -> list[Edge]:
        return [self._edges[k] for k in sorted(self._edges, key=lambda k: (k[2], k[0], k[1]))]

    def edge(self, a: str, b: str, lag: int = 0) -> Edge | None:
        return self._edges.get(self._key(a, b, lag))

    def adjacent(self, a: str, b: str, lag: int = 0) -> bool:
        return self.edge(a, b, lag) is not None

    def __len__(self) -> int:
        return len(self._edges)

    def __repr__(self) -> str:
        return f"CausalGraph(p={len(self.nodes)}, edges={len(self._edges)}, max_lag={self.max_lag})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalGraph):
            return NotImplemented
        return self.nodes == other.nodes and set(self._edges.values()) == set(other._edges.values())

    __hash__ = None  # type: ignore[assignment]

    def is_dag(self) -> bool:
        """True si las aristas de lag 0 son todas dirigidas y acíclicas (Kahn, iterativo)."""
        if any(e.lag == 0 and e.edge_type != "-->" for e in self._edges.values()):
            return False
        p = len(self.nodes)
        children: list[list[int]] = [[] for _ in range(p)]
        indeg = np.zeros(p, dtype=int)
        for e in self._edges.values():
            if e.lag == 0:
                i, j = self._idx[e.source], self._idx[e.target]
                children[i].append(j)
                indeg[j] += 1
        q = deque(i for i in range(p) if indeg[i] == 0)
        seen = 0
        while q:
            u = q.popleft()
            seen += 1
            for v in children[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        return seen == p

    def is_cpdag_like(self) -> bool:
        return all(e.edge_type in ("-->", "---") for e in self._edges.values() if e.lag == 0)

    # ── Conversión a/desde matrices ─────────────────────
    def to_amat(self, lag: int = 0,
                kind: Literal["directed", "cpdag", "skeleton"] = "directed") -> np.ndarray:
        """
        Matriz (p, p) para un rezago.

        directed: amat[i,j]=1 si i-->j (las no dirigidas ponen 1 en ambos sentidos).
        cpdag:    1 = i-->j; 2 en [i,j] y [j,i] = no dirigida (formato gadjid).
        skeleton: simétrica.
        """
        p = len(self.nodes)
        A = np.zeros((p, p), dtype=np.int8)
        for e in self._edges.values():
            if e.lag != lag:
                continue
            i, j = self._idx[e.source], self._idx[e.target]
            if kind == "skeleton":
                A[i, j] = A[j, i] = 1
            elif e.edge_type == "-->":
                A[i, j] = 1
            else:
                v = 2 if kind == "cpdag" else 1
                A[i, j] = A[j, i] = v
        return A

    @classmethod
    def from_amat(cls, A, nodes: Sequence[str] | None = None,
                  convention: Literal["row_is_cause", "row_is_child"] = "row_is_cause",
                  threshold: float = 0.0) -> "CausalGraph":
        """Crea un grafo desde una matriz; entradas simétricas ⇒ ``---``."""
        A = np.asarray(A, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A debe ser cuadrada")
        if convention == "row_is_child":
            A = A.T
        elif convention != "row_is_cause":
            raise ValueError(f"Convención desconocida: {convention}")
        p = A.shape[0]
        nodes = list(nodes) if nodes is not None else [f"X{i}" for i in range(p)]
        g = cls(nodes)
        M = np.abs(A) > threshold
        for i in range(p):
            for j in range(i + 1, p):
                if M[i, j] and M[j, i]:
                    g.add_edge(Edge(nodes[i], nodes[j], 0, Mark.TAIL, Mark.TAIL))
                elif M[i, j]:
                    g.add_edge(Edge(nodes[i], nodes[j]))
                elif M[j, i]:
                    g.add_edge(Edge(nodes[j], nodes[i]))
        return g

    # ── CPDAG ───────────────────────────────────────────
    def _directed_undirected(self) -> tuple[np.ndarray, np.ndarray]:
        p = len(self.nodes)
        D = np.zeros((p, p), dtype=bool)
        U = np.zeros((p, p), dtype=bool)
        for e in self._edges.values():
            if e.lag != 0:
                continue
            i, j = self._idx[e.source], self._idx[e.target]
            if e.edge_type == "-->":
                D[i, j] = True
            elif e.edge_type == "---":
                U[i, j] = U[j, i] = True
            else:
                raise NotImplementedError("PAG: usar criterios de ajuste para PAG")
        return D, U

    def to_cpdag(self) -> "CausalGraph":
        """DAG → CPDAG: conserva v-estructuras y aplica las reglas de Meek R1–R4."""
        if not self.is_dag():
            raise ValueError("to_cpdag requiere un DAG")
        D, _ = self._directed_undirected()
        S = D | D.T
        p = len(self.nodes)
        compelled = np.zeros_like(D)
        for c in range(p):
            pa = np.flatnonzero(D[:, c])
            for x in range(len(pa)):
                for y in range(x + 1, len(pa)):
                    a, b = pa[x], pa[y]
                    if not S[a, b]:
                        compelled[a, c] = compelled[b, c] = True
        U = S & ~(compelled | compelled.T)
        Dn, Un = _meek(compelled.copy(), U.copy())
        return _graph_from_DU(self.nodes, Dn, Un)

    def summary(self) -> "CausalGraph":
        """Grafo resumen: i-->j si hay alguna arista dirigida (rezagada o contemporánea).

        Si hay dirección en ambos sentidos se representa como ``<->`` (bucle de
        retroalimentación en el resumen, no confusión latente).
        """
        p = len(self.nodes)
        D = np.zeros((p, p), dtype=bool)
        other: dict[tuple[int, int], Edge] = {}
        for e in self._edges.values():
            i, j = self._idx[e.source], self._idx[e.target]
            if i == j:
                continue
            if e.edge_type == "-->":
                D[i, j] = True
            else:
                other[(min(i, j), max(i, j))] = e
        g = CausalGraph(self.nodes)
        for i in range(p):
            for j in range(i + 1, p):
                if D[i, j] and D[j, i]:
                    g.add_edge(Edge(self.nodes[i], self.nodes[j], 0, Mark.ARROW, Mark.ARROW))
                elif D[i, j]:
                    g.add_edge(Edge(self.nodes[i], self.nodes[j]))
                elif D[j, i]:
                    g.add_edge(Edge(self.nodes[j], self.nodes[i]))
                elif (i, j) in other:
                    g.add_edge(replace(other[(i, j)], lag=0))
        return g

    def to_networkx(self):
        """``nx.DiGraph`` (solo si ``is_dag()``); usado por DoWhy."""
        import networkx as nx

        if not self.is_dag():
            raise ValueError("to_networkx requiere un DAG")
        G = nx.DiGraph()
        G.add_nodes_from(self.nodes)
        G.add_edges_from((e.source, e.target) for e in self._edges.values() if e.lag == 0)
        return G

    def to_dot(self) -> str:
        """Formato DOT; las aristas no dirigidas se marcan con ``dir=none``."""
        lines = ["digraph {"]
        for n in self.nodes:
            lines.append(f'  "{n}";')
        for e in self.edges():
            src = e.source if e.lag == 0 else f"{e.source}(t-{e.lag})"
            if e.edge_type == "-->":
                lines.append(f'  "{src}" -> "{e.target}";')
            else:
                lines.append(f'  "{src}" -> "{e.target}" [dir=none, label="{e.edge_type}"];')
        lines.append("}")
        return "\n".join(lines)


# ── Utilidades internas de CPDAG/MEC ───────────────────────

def _graph_from_DU(nodes: Sequence[str], D: np.ndarray, U: np.ndarray) -> CausalGraph:
    g = CausalGraph(nodes)
    p = len(nodes)
    for i in range(p):
        for j in range(p):
            if D[i, j]:
                g.add_edge(Edge(nodes[i], nodes[j]))
            elif j > i and U[i, j]:
                g.add_edge(Edge(nodes[i], nodes[j], 0, Mark.TAIL, Mark.TAIL))
    return g


def _orient(D: np.ndarray, U: np.ndarray, a: int, b: int) -> None:
    D[a, b] = True
    U[a, b] = U[b, a] = False


def _meek(D: np.ndarray, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cierre con las reglas de Meek R1–R4 (in situ y devuelve)."""
    p = D.shape[0]
    changed = True
    while changed:
        changed = False
        adj = D | D.T | U
        for a, b in zip(*np.nonzero(np.triu(U))):
            for x, y in ((a, b), (b, a)):
                if not U[x, y]:
                    break
                # R1: c→x, x—y, c no adyacente a y ⇒ x→y
                cs = np.flatnonzero(D[:, x] & ~adj[:, y])
                cs = cs[cs != y]
                if len(cs):
                    _orient(D, U, x, y); changed = True; break
                # R2: x→c→y y x—y ⇒ x→y
                if np.any(D[x, :] & D[:, y]):
                    _orient(D, U, x, y); changed = True; break
                # R3: x—c→y, x—d→y, c,d no adyacentes ⇒ x→y
                cand = np.flatnonzero(U[x, :] & D[:, y])
                hit = False
                for ci in range(len(cand)):
                    for di in range(ci + 1, len(cand)):
                        if not adj[cand[ci], cand[di]]:
                            hit = True; break
                    if hit:
                        break
                if hit:
                    _orient(D, U, x, y); changed = True; break
                # R4: x—d, d→c→y, x adyacente a c, d no adyacente a y ⇒ x→y
                hit = False
                for d in np.flatnonzero(U[x, :]):
                    for c in np.flatnonzero(D[d, :] & D[:, y]):
                        if adj[x, c] and not adj[d, y] and d != y:
                            hit = True; break
                    if hit:
                        break
                if hit:
                    _orient(D, U, x, y); changed = True; break
            adj = D | D.T | U
    return D, U


def _vstructs(D: np.ndarray, U: np.ndarray | None = None) -> set[tuple[int, int, int]]:
    S = D | D.T if U is None else D | D.T | U
    out = set()
    for c in range(D.shape[0]):
        pa = np.flatnonzero(D[:, c])
        for x in range(len(pa)):
            for y in range(x + 1, len(pa)):
                if not S[pa[x], pa[y]]:
                    out.add((min(pa[x], pa[y]), c, max(pa[x], pa[y])))
    return out


def _acyclic(D: np.ndarray) -> bool:
    indeg = D.sum(axis=0).astype(int)
    q = deque(np.flatnonzero(indeg == 0).tolist())
    seen = 0
    while q:
        u = q.popleft(); seen += 1
        for v in np.flatnonzero(D[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return seen == D.shape[0]


def enumerate_mec(cpdag: CausalGraph, max_dags: int = 100) -> list[CausalGraph]:
    """
    Enumera DAGs de la clase de equivalencia de un CPDAG.

    Orientación recursiva (con pila explícita) de una arista no dirigida, cierre
    de Meek R1–R4 y rechazo de ciclos y de v-estructuras nuevas.
    """
    if any(e.lag != 0 for e in cpdag.edges()):
        raise ValueError("enumerate_mec solo admite grafos contemporáneos (lag 0)")
    D0, U0 = cpdag._directed_undirected()  # NotImplementedError si PAG
    base_v = _vstructs(D0, U0)
    out: list[CausalGraph] = []
    seen: set[bytes] = set()
    stack = [_meek(D0.copy(), U0.copy())]
    while stack and len(out) < max_dags:
        D, U = stack.pop()
        if not _acyclic(D):
            continue
        und = np.argwhere(np.triu(U))
        if len(und) == 0:
            if _vstructs(D) != base_v:
                continue
            key = np.packbits(D).tobytes()
            if key not in seen:
                seen.add(key)
                out.append(_graph_from_DU(cpdag.nodes, D, np.zeros_like(U)))
            continue
        a, b = und[0]
        for x, y in ((b, a), (a, b)):
            D2, U2 = D.copy(), U.copy()
            _orient(D2, U2, x, y)
            D2, U2 = _meek(D2, U2)
            if _acyclic(D2) and not (_vstructs(D2, U2) - base_v):
                stack.append((D2, U2))
    return out


def mec_size(cpdag: CausalGraph, cap: int = 10_000) -> int:
    """Tamaño de la clase de equivalencia (enumeración acotada por ``cap``)."""
    return len(enumerate_mec(cpdag, max_dags=cap))

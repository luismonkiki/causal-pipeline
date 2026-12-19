"""
Conocimiento previo (aristas prohibidas/requeridas y niveles) y su traducción
a cada librería: causal-learn (BackgroundKnowledge), tigramite (link_assumptions)
y lingam (matriz ``prior_knowledge``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

__all__ = ["PriorKnowledge"]


@dataclass
class PriorKnowledge:
    """Restricciones a priori. ``(a, b)`` siempre significa a-->b en lag 0."""

    forbidden: list[tuple[str, str]] = field(default_factory=list)
    required: list[tuple[str, str]] = field(default_factory=list)
    tiers: list[list[str]] = field(default_factory=list)
    tiers_apply_to_lagged: bool = False

    def __post_init__(self) -> None:
        self.forbidden = [tuple(map(str, e)) for e in self.forbidden]  # type: ignore[misc]
        self.required = [tuple(map(str, e)) for e in self.required]  # type: ignore[misc]
        self.tiers = [[str(v) for v in t] for t in self.tiers]

    @classmethod
    def from_config(cls, cfg: dict | None) -> "PriorKnowledge":
        """Lee ``prior_knowledge.{forbidden_edges, required_edges, tier_ordering}``."""
        cfg = cfg or {}
        if "prior_knowledge" in cfg:
            cfg = cfg["prior_knowledge"] or {}
        return cls(
            forbidden=[tuple(e) for e in cfg.get("forbidden_edges", []) or []],
            required=[tuple(e) for e in cfg.get("required_edges", []) or []],
            tiers=[list(t) for t in cfg.get("tier_ordering", []) or []],
            tiers_apply_to_lagged=bool(cfg.get("tiers_apply_to_lagged", False)),
        )

    def is_empty(self) -> bool:
        return not (self.forbidden or self.required or self.tiers)

    def names(self) -> set[str]:
        out = {v for e in self.forbidden + self.required for v in e}
        out |= {v for t in self.tiers for v in t}
        return out

    def validate(self, columns: Sequence[str]) -> None:
        """ValueError si algún nombre no está en las columnas o hay contradicciones."""
        missing = sorted(self.names() - set(map(str, columns)))
        if missing:
            raise ValueError(f"prior_knowledge menciona variables inexistentes: {missing}")
        clash = set(self.forbidden) & set(self.required)
        if clash:
            raise ValueError(f"Aristas a la vez prohibidas y requeridas: {sorted(clash)}")
        cyc = self._required_cycle()
        if cyc:
            raise ValueError(f"Las aristas requeridas forman un ciclo: {' --> '.join(cyc)}")
        for a, b in self.required:
            if self.violates(a, b, 0):
                raise ValueError(f"Arista requerida {a}-->{b} viola los niveles (tiers)")

    def _required_cycle(self) -> list[str]:
        """Ciclo dirigido entre aristas requeridas (lista de nodos) o lista vacía."""
        adj: dict[str, list[str]] = {}
        for a, b in self.required:
            adj.setdefault(a, []).append(b)
        color: dict[str, int] = {}
        for start in list(adj):
            if color.get(start):
                continue
            stack = [(start, iter(adj.get(start, [])))]
            path = [start]
            color[start] = 1
            while stack:
                node, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    color[node] = 2
                    stack.pop(); path.pop()
                elif color.get(nxt) == 1:
                    return path[path.index(nxt):] + [nxt]
                elif not color.get(nxt):
                    color[nxt] = 1
                    stack.append((nxt, iter(adj.get(nxt, []))))
                    path.append(nxt)
        return []

    # ── Consultas ───────────────────────────────────────
    def tier_of(self, v: str) -> int | None:
        for k, t in enumerate(self.tiers):
            if v in t:
                return k
        return None

    def violates(self, a: str, b: str, lag: int = 0) -> str:
        """Motivo por el que a(t−lag)-->b estaría prohibida: ``forbidden``, ``tier_violation`` o ``""``."""
        if lag == 0 and (a, b) in self.forbidden:
            return "forbidden"
        if lag == 0 or self.tiers_apply_to_lagged:
            ta, tb = self.tier_of(a), self.tier_of(b)
            if ta is not None and tb is not None and ta > tb:
                return "tier_violation"
        return ""

    # ── Traducciones ────────────────────────────────────
    def to_background_knowledge(self, names: Sequence[str]):
        """``causallearn.utils.PCUtils.BackgroundKnowledge`` (nodos por nombre)."""
        from causallearn.graph.GraphNode import GraphNode
        from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

        bk = BackgroundKnowledge()
        nodes = {n: GraphNode(n) for n in names}
        for a, b in self.forbidden:
            bk.add_forbidden_by_node(nodes[a], nodes[b])
        for a, b in self.required:
            bk.add_required_by_node(nodes[a], nodes[b])
        for k, t in enumerate(self.tiers):
            for v in t:
                bk.add_node_to_tier(nodes[v], k)
        return bk

    def to_lingam_matrix(self, names: Sequence[str]) -> np.ndarray:
        """Matriz ``prior_knowledge`` de lingam.

        Convención de lingam: ``pk[i, j] = 0`` ⇒ NO hay camino dirigido x_j ⇝ x_i;
        ``1`` ⇒ hay camino x_j ⇝ x_i; ``-1`` ⇒ desconocido. Prohibir a-->b se traduce
        (de forma más fuerte) en «ningún camino a ⇝ b».
        """
        idx = {n: i for i, n in enumerate(names)}
        p = len(names)
        pk = -np.ones((p, p), dtype=int)
        np.fill_diagonal(pk, -1)
        for a, b in self.forbidden:
            pk[idx[b], idx[a]] = 0
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j and self.violates(a, b, 0) == "tier_violation":
                    pk[j, i] = 0
        for a, b in self.required:
            pk[idx[b], idx[a]] = 1
        return pk

    def to_link_assumptions(self, names: Sequence[str], tau_max: int,
                            candidates: dict[int, set[tuple[int, int]]] | None = None
                            ) -> dict[int, dict[tuple[int, int], str]]:
        """``link_assumptions`` de tigramite. Prohibida ⇒ ausente (lag 0: sentido prohibido).

        ``candidates`` (preselección R19): j → {(i, -τ)} permitidos con τ ≥ 1.
        """
        p = len(names)
        la: dict[int, dict[tuple[int, int], str]] = {j: {} for j in range(p)}
        for j in range(p):
            for i in range(p):
                for tau in range(0, tau_max + 1):
                    if tau == 0 and i == j:
                        continue
                    if tau > 0:
                        if candidates is not None and i != j and (i, -tau) not in candidates.get(j, set()):
                            continue
                        if self.violates(names[i], names[j], tau):
                            continue
                        la[j][(i, -tau)] = "-?>"
                    else:
                        fwd = bool(self.violates(names[i], names[j], 0))  # i->j prohibida
                        bwd = bool(self.violates(names[j], names[i], 0))  # j->i prohibida
                        if fwd and bwd:
                            continue
                        if fwd:
                            la[j][(i, 0)] = "<?-"
                        elif bwd:
                            la[j][(i, 0)] = "-?>"
                        else:
                            la[j][(i, 0)] = "o?o"
        return la

    def to_dict(self) -> dict[str, Any]:
        return {"forbidden": [list(e) for e in self.forbidden],
                "required": [list(e) for e in self.required],
                "tiers": self.tiers, "tiers_apply_to_lagged": self.tiers_apply_to_lagged}

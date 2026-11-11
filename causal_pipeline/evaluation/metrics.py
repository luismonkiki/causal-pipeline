"""
Métricas de recuperación de grafos sobre ``CausalGraph`` (R21).

- Esqueleto y orientación (la orientación solo sobre pares verdaderamente
  adyacentes; las marcas no direccionales cuentan en ``n_unoriented``, no como FP).
- SHD en el espacio de comparación (CPDAG por defecto).
- AUPRC con ``average_precision_score`` sobre todos los pares candidatos.
- AID (gadjid) con ``edge_direction="from row to column"``; NaN y nota si falla.
- Series: ``lagged_f1``, ``contemp_f1``, ``summary_f1`` y ``lag_accuracy``.
"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..graph import CausalGraph

__all__ = ["evaluate", "auprc", "f1"]


def f1(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    """(precisión, recall, F1); NaN donde el denominador es 0 (F1=0 si tp=0 y hay casos)."""
    prec = tp / (tp + fp) if tp + fp > 0 else float("nan")
    rec = tp / (tp + fn) if tp + fn > 0 else float("nan")
    if tp == 0:
        f = 0.0 if (tp + fp + fn) > 0 else float("nan")
    else:
        f = 2 * prec * rec / (prec + rec)
    return prec, rec, f


def _keys(g: CausalGraph, lags: str = "all") -> dict[tuple[str, str, int], str]:
    """Clave canónica → tipo. Lag 0: par ordenado por índice; lag>0: triple dirigido."""
    out = {}
    for e in g.edges():
        if lags == "contemp" and e.lag:
            continue
        if lags == "lagged" and not e.lag:
            continue
        if e.lag == 0:
            i, j = g.index(e.source), g.index(e.target)
            a, b = (e.source, e.target) if i < j else (e.target, e.source)
            out[(a, b, 0)] = e.edge_type if i < j or e.edge_type != "-->" else "<--"
            if e.edge_type == "o->" and i > j:
                out[(a, b, 0)] = "<-o"
        else:
            out[(e.source, e.target, e.lag)] = "-->"
    return out


def _summary_set(g: CausalGraph) -> set[tuple[str, str]]:
    """Pares dirigidos del grafo resumen (las no dirigidas cuentan en ambos sentidos)."""
    out = set()
    for e in g.edges():
        if e.source == e.target:
            continue
        out.add((e.source, e.target))
        if e.edge_type != "-->":
            out.add((e.target, e.source))
    return out


def _check(est: CausalGraph, truth: CausalGraph) -> None:
    if list(est.nodes) != list(truth.nodes):
        raise ValueError(f"Nodos distintos entre estimación ({len(est.nodes)}) y verdad "
                         f"({len(truth.nodes)}); no se comparan grafos de formas distintas")


def auprc(scores: np.ndarray, truth: CausalGraph,
          kind: Literal["adjacency", "directed"] = "adjacency") -> float:
    """AUPRC de una matriz de puntuaciones (p, p[, L+1]) contra la verdad."""
    from sklearn.metrics import average_precision_score

    S = np.asarray(scores, dtype=float)
    if S.ndim == 2:
        S = S[:, :, None]
    p = len(truth.nodes)
    L = max(S.shape[2], truth.max_lag + 1)
    if S.shape[0] != p or S.shape[1] != p:
        raise ValueError(f"Forma de puntuaciones {S.shape} incompatible con p={p}")
    if S.shape[2] < L:
        S = np.concatenate([S, np.zeros((p, p, L - S.shape[2]))], axis=2)
    y, s = [], []
    for k in range(L):
        T = truth.to_amat(k, "skeleton" if kind == "adjacency" else "directed") if k <= truth.max_lag \
            else np.zeros((p, p))
        for i in range(p):
            for j in range(p):
                if k == 0 and (i == j or (kind == "adjacency" and j < i)):
                    continue
                y.append(1 if T[i, j] else 0)
                s.append(S[i, j, k])
    y = np.asarray(y)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, np.asarray(s)))


def _aid(truth: CausalGraph, est: CausalGraph, notes: list[str]) -> tuple[float, float]:
    try:
        import gadjid
    except ImportError:
        notes.append("AID: gadjid no instalado")
        return float("nan"), float("nan")
    if truth.max_lag or est.max_lag:
        notes.append("AID: no aplica a grafos con rezagos")
        return float("nan"), float("nan")
    if not est.is_cpdag_like() or not truth.is_cpdag_like():
        notes.append("AID: la estimación contiene marcas de PAG")
        return float("nan"), float("nan")
    try:
        Gt = truth.to_amat(0, "cpdag").astype(np.int8)
        Ge = est.to_amat(0, "cpdag").astype(np.int8)
        pa = gadjid.parent_aid(Gt, Ge, edge_direction="from row to column")[0]
        an = gadjid.ancestor_aid(Gt, Ge, edge_direction="from row to column")[0]
        return float(pa), float(an)
    except Exception as exc:  # gadjid rechaza grafos no válidos
        notes.append(f"AID no computable: {type(exc).__name__}: {exc}")
        return float("nan"), float("nan")


def evaluate(estimate, truth: CausalGraph, compare_to: Literal["cpdag", "dag"] = "cpdag",
             score: Literal["adjacency", "directed"] | None = "adjacency") -> dict[str, Any]:
    """Compara una estimación (``DiscoveryResult`` o ``CausalGraph``) con la verdad."""
    result_obj = None
    if hasattr(estimate, "consensus") and hasattr(estimate, "score_matrix"):
        result_obj, est = estimate, estimate.consensus
    elif isinstance(estimate, CausalGraph):
        est = estimate
    else:
        raise TypeError("estimate debe ser DiscoveryResult o CausalGraph")
    _check(est, truth)
    notes: list[str] = []
    temporal = truth.max_lag > 0 or est.max_lag > 0
    T = truth
    if compare_to == "cpdag" and not temporal and truth.is_dag():
        T = truth.to_cpdag()
    elif compare_to not in ("cpdag", "dag"):
        raise ValueError(f"compare_to desconocido: {compare_to}")

    kt, ke = _keys(T), _keys(est)
    tp = len(set(kt) & set(ke))
    sp, sr, sf = f1(tp, len(set(ke) - set(kt)), len(set(kt) - set(ke)))
    # Orientación (lag 0, pares verdaderamente adyacentes)
    otp = ofp = n_unor = 0
    n_true_dir = sum(1 for k, v in kt.items() if k[2] == 0 and v in ("-->", "<--"))
    for k, v in ke.items():
        if k[2] != 0 or k not in kt:
            continue
        if v in ("-->", "<--"):
            if kt[k] == v:
                otp += 1
            else:
                ofp += 1
        else:
            n_unor += 1
    op, orc, of = f1(otp, ofp, n_true_dir - otp)
    shd = sum(1 for k in set(kt) | set(ke) if kt.get(k) != ke.get(k))
    n_true = len(kt)
    out: dict[str, Any] = {
        "skeleton_precision": sp, "skeleton_recall": sr, "skeleton_f1": sf,
        "orient_precision": op, "orient_recall": orc, "orient_f1": of, "n_unoriented": n_unor,
        "shd": int(shd), "shd_normalized": shd / max(n_true, 1),
        "n_true_edges": n_true, "n_est_edges": len(ke),
    }
    # AUPRC
    for kind in ("adjacency", "directed"):
        if result_obj is not None and score is not None:
            S = result_obj.score_matrix(kind)
        else:
            S = np.stack([est.to_amat(k, "skeleton" if kind == "adjacency" else "directed")
                          for k in range(est.max_lag + 1)], axis=2).astype(float)
        out[f"auprc_{kind}"] = auprc(S, T if kind == "adjacency" else truth, kind)
    out["parent_aid"], out["ancestor_aid"] = _aid(T, est, notes)
    if temporal:
        lt, le = _keys(truth, "lagged"), _keys(est, "lagged")
        out["lagged_f1"] = f1(len(set(lt) & set(le)), len(set(le) - set(lt)), len(set(lt) - set(le)))[2]
        ct, ce = _keys(truth, "contemp"), _keys(est, "contemp")
        out["contemp_f1"] = f1(len(set(ct) & set(ce)), len(set(ce) - set(ct)), len(set(ct) - set(ce)))[2]
        st, se = _summary_set(truth), _summary_set(est)
        out["summary_f1"] = f1(len(st & se), len(se - st), len(st - se))[2]
        est_pairs = {(a, b) for a, b, _ in le}
        hits = [(a, b, k) in le for a, b, k in lt if (a, b) in est_pairs]
        out["lag_accuracy"] = float(np.mean(hits)) if hits else float("nan")
    out["notes"] = "; ".join(notes)
    return out

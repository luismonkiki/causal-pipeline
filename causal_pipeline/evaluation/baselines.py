"""
Líneas base triviales y sortabilidad (R22).

CausalDisco usa ``W[i,j]≠0 ⇒ i→j``, igual que la convención del paquete.
Todas las líneas base devuelven matrices de puntuación (p, p) o (p, p, L+1).
"""
from __future__ import annotations

import numpy as np

from ..graph import CausalGraph

__all__ = ["var_sortability", "r2_sortability", "baseline_var_sort", "baseline_r2_sort",
           "baseline_random", "baseline_empty", "baseline_lagged_corr"]


def _W(truth: CausalGraph | np.ndarray) -> np.ndarray:
    if isinstance(truth, CausalGraph):
        return truth.to_amat(0, "directed").astype(float)
    return np.asarray(truth, dtype=float)


def var_sortability(X: np.ndarray, truth: CausalGraph | np.ndarray,
                    measure: str = "path_lengths") -> float:
    """Var-sortability (Reisach et al. 2021; ``measure="path_lengths"`` es su definición)."""
    from CausalDisco.analytics import var_sortability as vs

    return float(vs(np.asarray(X, dtype=float), _W(truth), measure=measure))


def r2_sortability(X: np.ndarray, truth: CausalGraph | np.ndarray,
                   measure: str = "path_lengths") -> float:
    """R²-sortability (Reisach et al. 2023)."""
    from CausalDisco.analytics import r2_sortability as rs

    return float(rs(np.asarray(X, dtype=float), _W(truth), measure=measure))


def baseline_var_sort(X: np.ndarray) -> np.ndarray:
    """|coef| de ``var_sort_regress``: ordena por varianza y regresa (trampa de escala)."""
    from CausalDisco.baselines import var_sort_regress

    return np.abs(var_sort_regress(np.asarray(X, dtype=float)))


def baseline_r2_sort(X: np.ndarray) -> np.ndarray:
    """|coef| de ``r2_sort_regress`` (invariante a la escala)."""
    from CausalDisco.baselines import r2_sort_regress

    return np.abs(r2_sort_regress(np.asarray(X, dtype=float)))


def baseline_random(p: int, n_edges: int, seed: int = 0) -> np.ndarray:
    """DAG aleatorio con ``n_edges`` aristas (densidad igual a la verdad)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(p)
    pairs = [(perm[a], perm[b]) for a in range(p) for b in range(a + 1, p)]
    n_edges = min(n_edges, len(pairs))
    W = np.zeros((p, p))
    for k in rng.choice(len(pairs), size=n_edges, replace=False):
        W[pairs[k]] = 1.0
    return W


def baseline_empty(p: int) -> np.ndarray:
    """Grafo vacío."""
    return np.zeros((p, p))


def baseline_lagged_corr(X: np.ndarray, tau_max: int) -> np.ndarray:
    """Series: |corr(x_i(t−τ), x_j(t))| como puntuación, forma (p, p, τ+1)."""
    X = np.asarray(X, dtype=float)
    T, p = X.shape
    S = np.zeros((p, p, tau_max + 1))
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    for k in range(tau_max + 1):
        A, B = Z[:T - k], Z[k:]
        C = np.abs(A.T @ B) / (T - k)
        if k == 0:
            np.fill_diagonal(C, 0.0)
        S[:, :, k] = C
    return S

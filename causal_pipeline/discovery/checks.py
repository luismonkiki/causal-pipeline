"""
Avisos sobre limitaciones del método (validación independiente, F1/F4/F6).

No resuelven las limitaciones: las hacen visibles en la tabla y en ``warnings``.

- ``latent_marks``: marca PAG de FCI (tabular) o LPCMCI (series) para cada fila, para
  señalar posibles confusores ocultos sin cambiar el consenso.
- ``half_sample_agreement``: acuerdo de adyacencia entre la primera y la segunda mitad
  (detecta quiebres de régimen).
- ``seasonal_series`` / ``deseasonalize``: estacionalidad común.
- ``multiplicative_columns``: datos positivos y muy asimétricos (sugerir logaritmos).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..graph import CausalGraph
from .aggregate import count_runs

__all__ = ["latent_marks", "half_sample_agreement", "season_period_from_index",
           "seasonal_series", "deseasonalize", "multiplicative_columns", "CONFOUNDER_MARKS"]

# Marcas (en la orientación de la fila source→target) que admiten un confusor latente.
# "<->" = confusor según FCI/LPCMCI; "o->" = efecto directo o confusor; "<-o" = efecto en
# sentido contrario o confusor. "o-o" no se cuenta (no informa) y "-->" excluye el confusor.
CONFOUNDER_MARKS = ("<->", "o->", "<-o")
_REVERSE = {"-->": "<--", "<--": "-->", "o->": "<-o", "<-o": "o->"}


def _rev(m: str) -> str:
    return _REVERSE.get(m, m)


def latent_marks(edges: pd.DataFrame, X: np.ndarray, names: Sequence[str], mode: str,
                 alpha: float, tau_max: int, fci_graph: CausalGraph | None = None,
                 discrete: bool = False, pc_max_k: int | None = None) -> tuple[list[str], str]:
    """Marca PAG por fila (orientación source→target; "" = no adyacente en el PAG).

    Tabular: FCI con datos completos (se reutiliza la corrida del ensamble si existe).
    Series: LPCMCI (tigramite) con datos completos. Devuelve (marcas, método).
    """
    idx = {n: i for i, n in enumerate(names)}
    if mode == "tabular":
        if fci_graph is None:
            from .algorithms import AlgoContext, run_fci
            fci_graph = run_fci(X, list(names), AlgoContext(alpha=alpha, discrete=discrete,
                                                            pc_max_k=pc_max_k))
        out = []
        for r in edges.itertuples(index=False):
            e = fci_graph.edge(r.source, r.target, 0) if int(r.lag) == 0 else None
            if e is None:
                out.append("")
            else:
                out.append(e.edge_type if e.source == r.source else _rev(e.edge_type))
        return out, "fci"
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.lpcmci import LPCMCI

    res = LPCMCI(pp.DataFrame(X, var_names=list(names)), ParCorr(significance="analytic"),
                 verbosity=0).run_lpcmci(tau_max=tau_max, pc_alpha=alpha)
    G = np.asarray(res["graph"])
    out = []
    for r in edges.itertuples(index=False):
        s, t, k = idx[r.source], idx[r.target], int(r.lag)
        m = str(G[s, t, k]) if k <= tau_max else ""
        out.append(m)
    return out, "lpcmci"


def half_sample_agreement(edges: pd.DataFrame, run_full, algorithms: Sequence[str],
                          X: np.ndarray, names: Sequence[str], max_lag: int
                          ) -> tuple[np.ndarray, dict[str, Any]]:
    """Acuerdo entre mitades: 1 − |h1 − h2| con h_k la fracción de algoritmos adyacentes en la mitad k.

    ``run_full(alg, X_half)`` ejecuta la corrida completa de un algoritmo. Devuelve la
    columna y un resumen (aristas estables en ambas mitades pero ausentes del consenso).
    """
    T = X.shape[0]
    halves = [X[: T // 2], X[T // 2:]]
    h = []
    errors: dict[str, str] = {}
    for k, Xh in enumerate(halves):
        graphs = {}
        for a in algorithms:
            try:
                graphs[a] = run_full(a, Xh)
            except Exception as exc:  # anotado en el resumen
                errors[f"{a}@mitad{k + 1}"] = f"{type(exc).__name__}: {exc}"
        if not graphs:
            return np.full(len(edges), np.nan), {"errors": errors}
        F = np.mean([count_runs([g], names, max_lag).freq for g in graphs.values()], axis=0)
        h.append(F)
    idx = {n: i for i, n in enumerate(names)}
    agree = []
    for r in edges.itertuples(index=False):
        s, t, k = idx[r.source], idx[r.target], int(r.lag)
        agree.append(1.0 - abs(h[0][s, t, k] - h[1][s, t, k]))
    both = np.argwhere((h[0] >= 0.5) & (h[1] >= 0.5))
    in_table = {(idx[a], idx[b], int(k)) for a, b, k, c in
                zip(edges.source, edges.target, edges.lag, edges.in_consensus) if c}
    in_table |= {(b, a, 0) for a, b, k in in_table if k == 0}
    missing = [(names[i], names[j], int(k)) for i, j, k in both
               if i != j and (k > 0 or i < j) and (i, j, k) not in in_table]
    return np.asarray(agree), {"errors": errors, "stable_in_both_halves_not_in_consensus": missing}


def season_period_from_index(index) -> int | None:
    """Periodo estacional a partir de la frecuencia del índice (mensual 12, trimestral 4)."""
    freq = None
    if isinstance(index, pd.PeriodIndex):
        freq = index.freqstr
    elif isinstance(index, pd.DatetimeIndex):
        freq = index.freqstr or pd.infer_freq(index) if len(index) >= 3 else None
    if not freq:
        return None
    f = freq.upper()
    if f.startswith("M"):
        return 12
    if f.startswith("Q"):
        return 4
    return None


def _acf(x: np.ndarray, lag: int) -> float:
    x = x - x.mean()
    d = float(x @ x)
    return float(x[lag:] @ x[:-lag]) / d if d > 0 and lag < len(x) else 0.0


def seasonal_series(df: pd.DataFrame, period: int, min_acf: float = 0.2) -> dict[str, float]:
    """Series con pico de autocorrelación en el rezago estacional: acf(s) ≥ min_acf y acf(s) > acf(s−1)."""
    out = {}
    for c in df.columns:
        x = df[c].to_numpy(dtype=float)
        if len(x) <= 2 * period:
            continue
        a, b = _acf(x, period), _acf(x, period - 1)
        if a >= min_acf and a > b:
            out[str(c)] = a
    return out


def deseasonalize(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """Resta la media de cada estación (dummies estacionales por posición t mod period)."""
    pos = np.arange(len(df)) % period
    out = df.copy()
    for c in df.columns:
        x = df[c].to_numpy(dtype=float)
        means = np.array([x[pos == k].mean() for k in range(period)])
        out[c] = x - means[pos] + x.mean()
    return out


def multiplicative_columns(df: pd.DataFrame, min_skew: float = 1.0, min_ratio: float = 10.0) -> list[str]:
    """Columnas positivas, muy asimétricas y con rango multiplicativo amplio (candidatas a log)."""
    out = []
    for c in df.columns:
        x = df[c].to_numpy(dtype=float)
        if len(x) < 10 or np.any(x <= 0):
            continue
        sk = float(pd.Series(x).skew())
        if sk >= min_skew and x.max() / x.min() >= min_ratio:
            out.append(str(c))
    return out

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
           "seasonal_series", "deseasonalize", "multiplicative_columns", "CONFUSOR_STATES",
           "confusor_check"]

# Clasificación del diagnóstico de confusores (marca en la orientación source→target).
# Validador final (INFORME_VALIDACION_FINAL): en tabular la cola de FCI (``-->``/``<--``) apareció en
# 5/112 aristas espurias por latente (4 %) y en el 18 % de las verdaderas; solo DESCARTA bajo los
# supuestos de FCI (fidelidad, sin sesgo de selección, tests correctos). En series (LPCMCI) no es
# fiable: la espuria de un latente rezagado quedó como ``-->`` en 3 de 4 corridas. Cualquier otra
# marca (``o->``, ``o-o``, ``x-x``…) cuenta como ``no_descartado``.
CONFUSOR_STATES = ("descartado", "indicado", "no_descartado", "no_evaluado")


def confusor_check(mark: str) -> str:
    """``descartado`` (cola: -->/<--), ``indicado`` (<->), ``no_descartado`` (círculos u otras
    marcas), ``no_evaluado`` (par no adyacente en el PAG o diagnóstico no ejecutado)."""
    m = str(mark)
    if m in ("", "n/a", "nan"):
        return "no_evaluado"
    if m in ("-->", "<--"):
        return "descartado"
    if m == "<->":
        return "indicado"
    return "no_descartado"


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


def _lpcmci_graph(X: np.ndarray, names: Sequence[str], alpha: float, tau_max: int) -> np.ndarray:
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.lpcmci import LPCMCI

    res = LPCMCI(pp.DataFrame(X, var_names=list(names)), ParCorr(significance="analytic"),
                 verbosity=0).run_lpcmci(tau_max=tau_max, pc_alpha=alpha)
    return np.asarray(res["graph"])


def local_latent_marks(edges: pd.DataFrame, X: np.ndarray, names: Sequence[str], alpha: float,
                       tau_max: int, max_vars: int) -> tuple[list[str], dict[str, Any]]:
    """LPCMCI LOCAL para series con p > ``max_vars`` (VALF-3).

    Solo se evalúan las aristas del consenso (candidatas). Si las variables que tocan alguna
    arista del consenso son ≤ ``max_vars``, se corre UNA vez LPCMCI sobre ellas (las excluidas no
    tienen aristas en el consenso). Si son más, cada arista s–t se evalúa en su vecindario
    {s, t} ∪ adyacentes de s y t en el consenso (los de mayor adjacency_freq hasta ``max_vars``).
    Las filas fuera del consenso quedan "n/a" (``no_evaluado``).
    """
    idx = {n: i for i, n in enumerate(names)}
    cons = edges[edges.in_consensus & (edges.source != edges.target)]
    active = sorted({idx[v] for v in pd.concat([cons.source, cons.target])})
    out = ["n/a"] * len(edges)
    info: dict[str, Any] = {"method": "lpcmci_local", "n_active": len(active)}
    if not active:
        return out, info
    pos = {k: i for i, k in enumerate(edges.index)}
    if len(active) <= max_vars:
        G = _lpcmci_graph(X[:, active], [names[i] for i in active], alpha, tau_max)
        loc = {v: k for k, v in enumerate(active)}
        for i, r in cons.iterrows():
            k = int(r.lag)
            out[pos[i]] = str(G[loc[idx[r.source]], loc[idx[r.target]], k]) if k <= tau_max else ""
        info["scope"] = "subgrafo_activo"
        return out, info
    nb: dict[int, dict[int, float]] = {}
    for r in cons.itertuples(index=False):
        a, b, f = idx[r.source], idx[r.target], float(r.adjacency_freq)
        nb.setdefault(a, {})[b] = max(f, nb.get(a, {}).get(b, 0.0))
        nb.setdefault(b, {})[a] = max(f, nb.get(b, {}).get(a, 0.0))
    cache: dict[tuple[int, ...], np.ndarray] = {}
    for i, r in cons.iterrows():
        s, t, k = idx[r.source], idx[r.target], int(r.lag)
        if k > tau_max:
            out[pos[i]] = ""
            continue
        extra = {**nb.get(s, {}), **{u: max(w, nb.get(s, {}).get(u, 0.0))
                                     for u, w in nb.get(t, {}).items()}}
        extra.pop(s, None)
        extra.pop(t, None)
        keep = [u for u, _ in sorted(extra.items(), key=lambda kv: (-kv[1], kv[0]))][: max(max_vars - 2, 0)]
        vs = tuple(sorted({s, t, *keep}))
        if vs not in cache:
            cache[vs] = _lpcmci_graph(X[:, list(vs)], [names[v] for v in vs], alpha, tau_max)
        loc = {v: j for j, v in enumerate(vs)}
        out[pos[i]] = str(cache[vs][loc[s], loc[t], k])
    info.update(scope="vecindario_por_arista", n_runs=len(cache))
    return out, info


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
    """Periodo estacional según el TIPO de offset del índice: mensual → 12, trimestral → 4.

    Frecuencias como minutos («min»), horas, días o semanas → None (no se asume estacionalidad).
    """
    off = None
    if isinstance(index, pd.PeriodIndex):
        off = index.freq
    elif isinstance(index, pd.DatetimeIndex) and len(index) >= 3:
        off = index.freq
        if off is None:
            f = pd.infer_freq(index)
            off = pd.tseries.frequencies.to_offset(f) if f else None
    if off is None:
        return None
    from pandas.tseries import offsets as o
    monthly = (o.MonthBegin, o.MonthEnd, o.BusinessMonthBegin, o.BusinessMonthEnd,
               o.SemiMonthBegin, o.SemiMonthEnd)
    quarterly = (o.QuarterBegin, o.QuarterEnd, o.BQuarterBegin, o.BQuarterEnd)
    if isinstance(off, monthly) and getattr(off, "n", 1) == 1 and not isinstance(
            off, (o.SemiMonthBegin, o.SemiMonthEnd)):
        return 12
    if isinstance(off, quarterly) and getattr(off, "n", 1) == 1:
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

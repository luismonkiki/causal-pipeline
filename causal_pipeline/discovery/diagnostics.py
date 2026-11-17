"""
Diagnósticos previos al descubrimiento (R16): columnas constantes, dependencias
deterministas, gaussianidad de residuos y raíces unitarias.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["constant_columns", "deterministic_variables", "gaussianity",
           "stationarity", "lagged_design"]

R2_DETERMINISTIC = 0.999


def constant_columns(df: pd.DataFrame, tol: float = 1e-12) -> list[str]:
    """Columnas con desviación típica ~0."""
    sd = df.std(axis=0, ddof=0)
    return [str(c) for c in df.columns if not np.isfinite(sd[c]) or sd[c] <= tol]


def _ols_residuals(y: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, float]:
    Z1 = np.column_stack([np.ones(len(y)), Z]) if Z.size else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(Z1, y, rcond=None)
    r = y - Z1 @ beta
    var = np.var(y)
    r2 = 1.0 - np.var(r) / var if var > 0 else 0.0
    return r, float(r2)


def lagged_design(X: np.ndarray, tau_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (Y_t, [X_{t-1},…,X_{t-τ}]) alineados."""
    T = X.shape[0]
    Y = X[tau_max:]
    lags = [X[tau_max - k:T - k] for k in range(1, tau_max + 1)]
    return Y, (np.hstack(lags) if lags else np.empty((len(Y), 0)))


MIN_RESID_DOF = 10


def deterministic_identifiable(n: int, p: int, min_dof: int = MIN_RESID_DOF) -> bool:
    """El R² de una variable sobre las otras p−1 solo informa si quedan ≥ ``min_dof`` g.l.

    Con n − p ≤ min_dof el R² ≈ 1 es trivial (sub-identificación), no una identidad.
    """
    return n - p >= min_dof


def deterministic_variables(X: np.ndarray, names: list[str],
                            threshold: float = R2_DETERMINISTIC) -> dict[str, float]:
    """Variables con R² > ``threshold`` al regresarlas (MCO) sobre las demás.

    Devuelve {} si no hay grados de libertad suficientes (ver ``deterministic_identifiable``).
    """
    out: dict[str, float] = {}
    n, p = X.shape
    if p < 2 or not deterministic_identifiable(n, p):
        return out
    for j in range(p):
        _, r2 = _ols_residuals(X[:, j], np.delete(X, j, axis=1))
        if r2 > threshold:
            out[names[j]] = r2
    return out


def gaussianity(X: np.ndarray, names: list[str], tau_max: int = 0,
                alpha: float = 0.05) -> dict[str, Any]:
    """Jarque-Bera sobre residuos MCO de cada variable respecto a las demás.

    En series (``tau_max>0``) el regresor incluye además los rezagos 1..τ de todas.
    ``is_gaussian`` = más de la mitad de las variables con p > ``alpha``.
    """
    if tau_max > 0:
        Y, L = lagged_design(X, tau_max)
    else:
        Y, L = X, np.empty((X.shape[0], 0))
    pvals: dict[str, float] = {}
    for j in range(X.shape[1]):
        Z = np.hstack([np.delete(Y, j, axis=1), L])
        r, _ = _ols_residuals(Y[:, j], Z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pvals[names[j]] = float(stats.jarque_bera(r).pvalue) if np.std(r) > 0 else 0.0
    frac = float(np.mean([v > alpha for v in pvals.values()])) if pvals else 0.0
    return {"jb_pvalues": pvals, "frac_gaussian": frac, "is_gaussian": frac > 0.5}


def stationarity(df: pd.DataFrame, alpha: float = 0.05) -> dict[str, Any]:
    """ADF por serie; p > ``alpha`` ⇒ posible raíz unitaria."""
    from statsmodels.tsa.stattools import adfuller

    pvals: dict[str, float] = {}
    errors: dict[str, str] = {}
    for c in df.columns:
        x = df[c].to_numpy(dtype=float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pvals[str(c)] = float(adfuller(x, autolag="AIC")[1])
        except Exception as exc:  # serie demasiado corta o constante: se anota
            pvals[str(c)] = float("nan")
            errors[str(c)] = f"{type(exc).__name__}: {exc}"
    unit = [c for c, v in pvals.items() if np.isfinite(v) and v > alpha]
    return {"adf_pvalues": pvals, "unit_root": unit, "errors": errors}


def describe_identities(df: pd.DataFrame, det: list[str], tol: float = 1e-3) -> list[str]:
    """Describe las identidades entre variables deterministas en unidades originales.

    Para cada variable de ``det`` se regresa sobre las demás de ``det`` (MCO) y se conservan
    los coeficientes relevantes. Se marca como «agregado» la variable cuya combinación tiene
    todos los coeficientes positivos (p. ej. Y = C + I + G + NX); si ninguna lo cumple se
    describe la combinación lineal sin señalar agregado.
    """
    if len(det) < 2:
        return []
    Z = df[det].to_numpy(dtype=float)
    eqs: list[tuple[str, dict[str, float], float]] = []
    for k, v in enumerate(det):
        others = [c for c in det if c != v]
        A = np.column_stack([np.ones(len(Z)), np.delete(Z, k, axis=1)])
        beta, *_ = np.linalg.lstsq(A, Z[:, k], rcond=None)
        r = Z[:, k] - A @ beta
        r2 = 1 - r.var() / Z[:, k].var() if Z[:, k].var() > 0 else 0.0
        sd = Z.std(axis=0)
        coefs = {o: float(b) for o, b in zip(others, beta[1:])
                 if abs(b) * sd[det.index(o)] > tol * sd[k]}
        eqs.append((v, coefs, r2))
    aggs = [(v, c, r2) for v, c, r2 in eqs if c and all(b > 0 for b in c.values()) and r2 > R2_DETERMINISTIC]
    out = []
    if aggs:
        for v, c, _ in aggs:
            rhs = " + ".join(f"{b:.3g}·{o}" for o, b in c.items())
            if all(abs(b - 1) < 0.05 for b in c.values()):  # suma simple: agregado claro
                out.append(f"identidad: {v} ≈ {rhs} ({v} parece el agregado; componentes: "
                           f"{', '.join(c)})")
            else:
                others = []
                for w, cw, _ in eqs:
                    if w != v and cw:
                        others.append(f"{w} ≈ " + " ".join(
                            f"{'+' if b >= 0 else '−'} {abs(b):.3g}·{o}" for o, b in cw.items()).lstrip("+ "))
                out.append(f"identidad: {v} ≈ {rhs} ({v} es un posible agregado; la identidad admite "
                           f"otras formas: {'; '.join(others)})")
    else:
        v, c, _ = max(eqs, key=lambda e: (e[2], len(e[1])))
        if c:
            rhs = " ".join(f"{'+' if b >= 0 else '−'} {abs(b):.3g}·{o}" for o, b in c.items())
            out.append(f"combinación lineal exacta: {v} ≈ {rhs.lstrip('+ ')} (sin agregado claro)")
    return out

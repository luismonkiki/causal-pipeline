"""
Sensibilidad a la confusión oculta por hipótesis (R54): Cinelli y Hazlett (2020), JRSS-B 82(1).

Fórmulas cerradas del artículo (las mismas que ``sensemakr`` / PySensemakr 0.0.8):

- valor de robustez RV_q (q = 1 anula la estimación; con α, la significación);
- cotas del confusor «k veces tan fuerte como la covariable observada X_j»
  (``ovb_partial_r2_bound``);
- estimación y error estándar ajustados por ese confusor (``adjusted_estimate``,
  ``adjusted_se``).

No depende de PySensemakr (arrastra 84 paquetes). Los valores de referencia de INFORME_TEORICO
(R54) se comprueban en ``tests/test_redesign.py::test_sensitivity_golden``.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

__all__ = ["robustness_value", "partial_r2_bounds", "adjusted_estimate", "adjusted_se",
           "partial_r2_from_t", "ols_t", "edge_sensitivity", "k_to_nullify"]


def robustness_value(t: float, dof: int, q: float = 1.0, alpha: float | None = None) -> float:
    """RV_q (estimación puntual si ``alpha`` es None; RV_{q,α} si no)."""
    if not np.isfinite(t) or dof < 2:
        return float("nan")
    fq = q * abs(t) / math.sqrt(dof)
    if alpha is None:
        return 0.5 * (math.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2)
    f_crit = abs(stats.t.ppf(alpha / 2, dof - 1)) / math.sqrt(dof - 1)
    fqa = fq - f_crit
    if fqa < 0:
        return 0.0
    if fq > 1 / f_crit:
        return (fq ** 2 - f_crit ** 2) / (1 + fq ** 2)
    return 0.5 * (math.sqrt(fqa ** 4 + 4 * fqa ** 2) - fqa ** 2)


def partial_r2_bounds(r2dxj_x: float, r2yxj_dx: float, kd: float = 1.0,
                      ky: float | None = None) -> tuple[float, float]:
    """(r2dz_x, r2yz_dx) de un confusor kd/ky veces tan fuerte como X_j."""
    ky = kd if ky is None else ky
    if not (0 <= r2dxj_x < 1 and 0 <= r2yxj_dx < 1):
        return float("nan"), float("nan")
    r2dz = kd * r2dxj_x / (1 - r2dxj_x)
    if r2dz >= 1:
        return float("nan"), float("nan")
    r2zxj = kd * r2dxj_x ** 2 / ((1 - kd * r2dxj_x) * (1 - r2dxj_x))
    if r2zxj >= 1:
        return r2dz, 1.0
    r2yz = ((math.sqrt(ky) + math.sqrt(r2zxj)) / math.sqrt(1 - r2zxj)) ** 2 * \
        (r2yxj_dx / (1 - r2yxj_dx))
    return r2dz, min(r2yz, 1.0)


def _bias(se: float, dof: int, r2dz: float, r2yz: float) -> float:
    return se * math.sqrt(dof * r2yz * r2dz / (1 - r2dz))


def adjusted_estimate(beta: float, se: float, dof: int, r2dz: float, r2yz: float) -> float:
    """|β| reducido por el sesgo máximo del confusor, con el signo de β (reduce_to_zero)."""
    return float(np.sign(beta) * (abs(beta) - _bias(se, dof, r2dz, r2yz)))


def adjusted_se(se: float, dof: int, r2dz: float, r2yz: float) -> float:
    return se * math.sqrt((1 - r2yz) / (1 - r2dz) * dof / (dof - 1))


def partial_r2_from_t(t: float, dof: int) -> float:
    return t * t / (t * t + dof)


def ols_t(y: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """MCO de y sobre [1, M]: (β, se, t, gl), sin la constante."""
    A = np.column_stack([np.ones(len(y)), M])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    dof = len(y) - A.shape[1]
    sigma2 = float(res @ res) / max(dof, 1)
    cov = sigma2 * np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    return beta[1:], se[1:], t[1:], dof


def k_to_nullify(beta: float, se: float, dof: int, r2dxj_x: float, r2yxj_dx: float,
                 k_cap: float = 100.0) -> float:
    """Menor k tal que un confusor «k veces tan fuerte como X_j» (kd = ky = k) lleva la
    estimación ajustada a 0 (R67, punto 1: «k veces más fuerte que {bench_var}»).

    Bisección sobre k ∈ (0, k_max), con k_max = min(``k_cap``, (1 − R²)/R²) (fuera de ese
    rango la cota no existe). Devuelve ``inf`` si ni con k_max se anula.
    """
    if not (np.isfinite(beta) and np.isfinite(se) and se > 0 and 0 < r2dxj_x < 1 and 0 < r2yxj_dx < 1):
        return float("inf")
    kmax = min(k_cap, (1 - r2dxj_x) / r2dxj_x * 0.999)

    def adj(k: float) -> float:
        r2dz, r2yz = partial_r2_bounds(r2dxj_x, r2yxj_dx, k, k)
        if not (np.isfinite(r2dz) and np.isfinite(r2yz)) or r2yz >= 1 or r2dz >= 1:
            return -1.0
        return abs(beta) - _bias(se, dof, r2dz, r2yz)

    if adj(kmax) > 0:
        return float("inf")
    lo, hi = 0.0, kmax
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if adj(mid) > 0:
            lo = mid
        else:
            hi = mid
    return float(hi)


def edge_sensitivity(y: np.ndarray, x: np.ndarray, Z: np.ndarray, bench_cols: list[int],
                     bench_names: list[str], alpha: float = 0.05) -> dict:
    """R54 por arista. y, x se estandarizan dentro de las filas del diseño.

    ``bench_cols``: columnas de Z elegibles como covariable de referencia (sin los rezagos
    propios de s ni de t). La referencia es la de mayor R² parcial con s dado el resto de Z.
    """
    out = {"rv": np.nan, "rv_a05": np.nan, "bench_var": "ninguna", "effect_adj_k1": np.nan,
           "t_adj_k1": np.nan, "robust_k1": False, "k_bench": np.nan, "_beta_std": np.nan,
           "_se_std": np.nan, "_n_design": len(y)}
    sy, sx = y.std(), x.std()
    if sy == 0 or sx == 0:
        return out
    ys, xs = (y - y.mean()) / sy, (x - x.mean()) / sx
    M = np.column_stack([xs, Z]) if Z.size else xs[:, None]
    beta, se, t, dof = ols_t(ys, M)
    if dof < 3 or not np.isfinite(t[0]):
        return out
    out["_beta_std"], out["_se_std"] = float(beta[0]), float(se[0])
    out["rv"] = robustness_value(t[0], dof)
    out["rv_a05"] = robustness_value(t[0], dof, alpha=alpha)
    if not bench_cols:
        return out
    # R² parcial de s con cada candidata dado el resto de Z
    _, _, tz, dz = ols_t(xs, Z)
    r2d = np.array([partial_r2_from_t(tz[j], dz) for j in bench_cols])
    if not np.isfinite(r2d).any():
        return out
    jj = int(np.nanargmax(r2d))
    j = bench_cols[jj]
    r2dxj = float(r2d[jj])
    r2yxj = partial_r2_from_t(t[1 + j], dof)
    out["bench_var"] = bench_names[jj]
    out["k_bench"] = k_to_nullify(beta[0], se[0], dof, r2dxj, r2yxj)
    r2dz, r2yz = partial_r2_bounds(r2dxj, r2yxj, 1.0, 1.0)
    if not (np.isfinite(r2dz) and np.isfinite(r2yz)) or r2yz >= 1:
        out.update(effect_adj_k1=0.0, t_adj_k1=0.0, robust_k1=False)
        return out
    b_adj = adjusted_estimate(beta[0], se[0], dof, r2dz, r2yz)
    se_adj = adjusted_se(se[0], dof, r2dz, r2yz)
    t_adj = (abs(beta[0]) - _bias(se[0], dof, r2dz, r2yz)) / se_adj if se_adj > 0 else np.nan
    crit = abs(stats.t.ppf(alpha / 2, dof - 1))
    out.update(effect_adj_k1=b_adj, t_adj_k1=float(t_adj),
               robust_k1=bool(np.isfinite(t_adj) and t_adj > crit))
    return out

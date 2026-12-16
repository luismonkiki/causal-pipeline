"""
Mapa de identificabilidad (R66, etapa E0 del rediseño, REDISENO_PIPELINE §2 y §5).

Para cada fuente de identificación F1–F9 dice si está **disponible**, **no disponible** o
**no evaluada**, y por qué. Es descriptivo: ninguna clase depende de él (las pruebas son al
5 % por diagnóstico, con Bonferroni entre series donde se indica).

Fuentes calculadas en esta vuelta (P0):

- **F1** latente pervasivo: el resultado de la etapa E2 (R65, ``factors.estimate_factors``).
- **F2** no gaussianidad: IC bootstrap (normal, B = ``N_BOOT``) de la asimetría y del exceso
  de curtosis de los residuos de cada variable sobre las demás (y sus rezagos en series), con
  Bonferroni sobre 2·p intervalos. Si los dos IC contienen 0 en todas las variables, F2 no
  está disponible.
- **F3** quiebres de varianza: CUSUM de cuadrados de Inclán y Tiao (1994) **corregido por
  curtosis** (estadístico κ₁ de Sansó, Aragó y Carrión, 2004) sobre las innovaciones AR(τ)
  de cada serie; p asintótico de sup|puente browniano| (Kolmogorov), Bonferroni sobre p.
  Sin la corrección, el CUSUM rechaza de más con colas pesadas (31 % con Laplace, R04).
- **F4** panel o entornos: disponible si el usuario declaró una columna de entornos o unidades.
- **F5** anclas exógenas: no evaluada (R71, P1: la API todavía no admite declararlas).
- Raíz unitaria (ADF de ``discover``) y estacionalidad (``discover``) se copian de los
  diagnósticos existentes.
- **F6–F9**: no evaluadas (P2).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

__all__ = ["cusum_sq_kappa", "nongauss_ci", "residuals_for_gaussianity", "break_scan",
           "build_id_map", "STATES", "N_BOOT", "F_LABELS"]

STATES = ("disponible", "no disponible", "no evaluada")
N_BOOT = 200
ALPHA = 0.05
MIN_SEGMENT_FRAC = 0.05   # el quiebre no puede estar en el 5 % de cada extremo (se recorta)
F_LABELS = {
    "F1": "latente pervasivo (factores)",
    "F2": "no gaussianidad",
    "F3": "quiebres o heterocedasticidad",
    "F4": "panel de unidades o entornos",
    "F5": "anclas exógenas por dominio físico",
    "F6": "proxies del confusor",
    "F7": "restricciones de rango o tétradas",
    "F8": "frecuencias de muestreo distintas",
    "F9": "no estacionariedad suave",
}


# ── F3: CUSUM de cuadrados corregido por curtosis ────────

def cusum_sq_kappa(e: np.ndarray, trim: float = MIN_SEGMENT_FRAC) -> dict:
    """CUSUM de cuadrados de Inclán–Tiao con la corrección por curtosis (κ₁).

    B_k = (C_k − (k/T)·C_T) / √(T·(η̂₄ − σ̂⁴)), con C_k = Σ_{s≤k} e_s², σ̂² = C_T/T y
    η̂₄ = Σ e_s⁴/T. Bajo la nula (varianza constante, e independientes) sup_k |B_k| converge a
    sup |W°(r)| (puente browniano), cuyo p es la cola de Kolmogorov. El estadístico de
    Inclán–Tiao original divide por √(2T)·σ̂², que solo vale con curtosis gaussiana.

    Devuelve ``stat``, ``p``, ``k`` (índice 0-based de la primera observación del segundo
    régimen), ``stat_it`` y ``p_it`` (sin corrección, solo diagnóstico).
    """
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    T = len(e)
    out = {"stat": float("nan"), "p": float("nan"), "k": -1, "stat_it": float("nan"),
           "p_it": float("nan"), "T": T}
    if T < 30:
        return out
    e = e - e.mean()
    e2 = e * e
    C = np.cumsum(e2)
    CT = C[-1]
    if CT <= 0:
        return out
    sigma2 = CT / T
    eta4 = float(np.mean(e2 * e2))
    den = math.sqrt(T * max(eta4 - sigma2 ** 2, 1e-12))
    k = np.arange(1, T + 1)
    B = (C - k / T * CT) / den
    lo, hi = int(trim * T), int((1 - trim) * T)
    absB = np.abs(B[lo:hi]) if hi > lo else np.abs(B)
    j = int(np.argmax(absB)) + (lo if hi > lo else 0)
    stat = float(np.abs(B[j]))
    D = C / CT - k / T
    stat_it = float(math.sqrt(T / 2) * np.max(np.abs(D[lo:hi] if hi > lo else D)))
    out.update(stat=stat, p=float(stats.kstwobign.sf(stat)), k=j + 1, stat_it=stat_it,
               p_it=float(stats.kstwobign.sf(stat_it)))
    return out


def _ar_resid(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k))
    if len(x) <= 3 * k + 5:
        return x - x.mean()
    Y = x[k:]
    L = np.column_stack([np.ones(len(Y))] + [x[k - j:len(x) - j] for j in range(1, k + 1)])
    beta, *_ = np.linalg.lstsq(L, Y, rcond=None)
    return Y - L @ beta


def break_scan(X: np.ndarray, names: list[str], tau: int, alpha: float = ALPHA) -> dict:
    """CUSUM-κ por serie sobre sus innovaciones AR(τ). Devuelve, por serie, p, p de Bonferroni y
    la posición del quiebre en las filas de X (o −1)."""
    p = X.shape[1]
    tau = max(1, int(tau))
    per = {}
    for j in range(p):
        r = cusum_sq_kappa(_ar_resid(X[:, j], tau))
        pb = min(1.0, r["p"] * p) if np.isfinite(r["p"]) else float("nan")
        per[names[j]] = {"p": r["p"], "p_bonf": pb, "stat": r["stat"], "p_sin_correccion": r["p_it"],
                         "row": (r["k"] + tau) if r["k"] >= 0 else -1,
                         "quiebre": bool(np.isfinite(pb) and pb < alpha)}
    return per


# ── F2: no gaussianidad ──────────────────────────────────

def _skew_kurt(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = R - R.mean(axis=-1, keepdims=True)
    c2 = c * c
    m2 = c2.mean(axis=-1)
    m3 = (c2 * c).mean(axis=-1)
    m4 = (c2 * c2).mean(axis=-1)
    m2 = np.where(m2 > 0, m2, np.nan)
    return m3 / m2 ** 1.5, m4 / (m2 * m2) - 3.0


def nongauss_ci(r: np.ndarray, level: float, B: int = N_BOOT,
                rng: np.random.Generator | None = None) -> dict:
    """IC bootstrap (normal: estimación ± z·ee bootstrap) de la asimetría y del exceso de
    curtosis de ``r``, al nivel ``level``. ``gauss`` = los dos IC contienen 0."""
    rng = rng or np.random.default_rng(0)
    r = np.asarray(r, dtype=float)
    n = len(r)
    sk, ku = _skew_kurt(r[None, :])
    idx = rng.integers(0, n, size=(B, n))
    bs, bk = _skew_kurt(r[idx])
    z = stats.norm.ppf(0.5 + level / 2)
    ci_s = (float(sk[0] - z * np.nanstd(bs)), float(sk[0] + z * np.nanstd(bs)))
    ci_k = (float(ku[0] - z * np.nanstd(bk)), float(ku[0] + z * np.nanstd(bk)))
    gauss = bool(ci_s[0] <= 0 <= ci_s[1] and ci_k[0] <= 0 <= ci_k[1])
    return {"skew": float(sk[0]), "kurt": float(ku[0]), "ci_skew": ci_s, "ci_kurt": ci_k,
            "gauss": gauss}


def residuals_for_gaussianity(X: np.ndarray, tau: int) -> np.ndarray:
    """Residuos MCO de cada variable sobre las demás (y, en series, los rezagos 1..τ de todas).

    Se calculan todos a la vez con la inversa de la matriz de Gram centrada G = AᵀA, A = [Y, L]:
    el residuo de la columna j sobre las demás es (A·G⁻¹)_{·j} / (G⁻¹)_{jj}. Con pocas filas por
    parámetro (n < 3·columnas), solo sobre los rezagos (o, en tabular, sin regresores).
    """
    from .discovery.diagnostics import lagged_design

    if tau > 0:
        Y, L = lagged_design(X, tau)
    else:
        Y, L = X, np.empty((X.shape[0], 0))
    n, p = Y.shape
    A = np.hstack([Y, L])
    A = A - A.mean(axis=0)
    if n >= 3 * (A.shape[1] + 1):
        P = np.linalg.pinv(A.T @ A)
        d = np.diag(P)[:p]
        return (A @ P[:, :p]) / np.where(d > 0, d, np.inf)
    Yc = A[:, :p]
    if L.size and n >= 3 * (L.shape[1] + 1):
        Lc = A[:, p:]
        B, *_ = np.linalg.lstsq(Lc, Yc, rcond=None)
        return Yc - Lc @ B
    return Yc


# ── Mapa ─────────────────────────────────────────────────

def _entry(state: str, reason: str, **kw) -> dict:
    assert state in STATES
    return {"estado": state, "razon": reason, **kw}


def build_id_map(*, X_all: np.ndarray, names: list[str], mode: str, tau: int, fm,
                 diagnostics: dict, env_kind: str, env_labels, index=None, offset: int = 0,
                 config: dict | None = None, seed: int = 0, prior=None) -> dict:
    """Mapa de identificabilidad (R66). ``X_all``: la muestra completa con la misma
    transformación que D (estandarizada); ``offset``: filas perdidas al transformar (para
    traducir la posición de un quiebre a una fecha de ``index``)."""
    config = config or {}
    p = X_all.shape[1]
    out: dict = {"schema": "id_map-1.0", "mode": mode, "n": int(X_all.shape[0]), "p": int(p)}

    def _date(row: int) -> str:
        if index is None or row < 0:
            return str(row)
        i = int(row) + int(offset)
        return str(index[i]) if 0 <= i < len(index) else str(row)

    # F1
    if fm is None:
        out["F1"] = _entry("no evaluada", "etapa E2 desactivada (factors=False)", k=0)
    elif fm.available:
        out["F1"] = _entry("disponible", fm.reason, k=int(fm.k), k_niveles=int(fm.k_levels),
                           er_innovaciones=float(fm.er_innov))
    else:
        out["F1"] = _entry("no disponible", fm.reason, k=0, k_niveles=int(fm.k_levels),
                           er_innovaciones=float(fm.er_innov))
    # F2
    tau_g = int(tau) if mode == "timeseries" else 0
    R = residuals_for_gaussianity(X_all, tau_g)
    level = 1 - ALPHA / (2 * p)
    rng = np.random.default_rng(seed + 31_337)
    per2 = {}
    for j in range(p):
        per2[names[j]] = nongauss_ci(R[:, j], level, rng=rng)
    ng = [v for v, d in per2.items() if not d["gauss"]]
    if ng:
        out["F2"] = _entry("disponible",
                           f"{len(ng)} de {p} variables con residuos no gaussianos (IC bootstrap de "
                           f"asimetría o curtosis sin el 0, Bonferroni sobre {2 * p} IC)",
                           variables=ng)
    else:
        out["F2"] = _entry("no disponible",
                           "los IC bootstrap de asimetría y de curtosis de los residuos contienen el 0 "
                           f"en las {p} variables (datos compatibles con ruido gaussiano)", variables=[])
    out["gaussianidad"] = {v: {"asimetria": d["skew"], "curtosis_exceso": d["kurt"],
                               "ic_asimetria": d["ci_skew"], "ic_curtosis": d["ci_kurt"],
                               "gaussiana": d["gauss"]} for v, d in per2.items()}
    # F3
    if mode == "timeseries":
        per3 = break_scan(X_all, names, max(1, int(tau)))
        brk = {v: d for v, d in per3.items() if d["quiebre"]}
        for d in per3.values():
            d["fecha"] = _date(d["row"]) if d["quiebre"] else None
        if brk:
            out["F3"] = _entry("disponible",
                               f"quiebre de varianza (CUSUM de cuadrados corregido por curtosis, "
                               f"Bonferroni sobre {p} series) en {len(brk)} serie(s)",
                               series={v: d["fecha"] for v, d in brk.items()})
        else:
            out["F3"] = _entry("no disponible", "ninguna serie con quiebre de varianza en sus "
                                                "innovaciones (CUSUM-κ, 5 % con Bonferroni)", series={})
        out["quiebres"] = per3
    else:
        out["F3"] = _entry("no evaluada", "tabular: el orden de las filas no tiene significado")
    # F4
    if env_labels is not None and str(env_kind).startswith("usuario"):
        labs = sorted(map(str, np.unique(np.asarray(env_labels))))
        out["F4"] = _entry("disponible", f"columna de entornos o unidades declarada ({len(labs)} "
                                         "niveles); la invarianza focal y TOST entre unidades es "
                                         "P1 (R70)", niveles=labs)
    else:
        out["F4"] = _entry("no disponible", "sin columna de unidad ni entornos declarados"
                           + (" (los bloques automáticos de C no son entornos exógenos)"
                              if mode == "timeseries" else ""))
    # F5
    tier0 = list(prior.tiers[0]) if prior is not None and getattr(prior, "tiers", None) else []
    out["F5"] = _entry("no evaluada", "P1 (R71): la API todavía no admite anclas declaradas"
                       + (f"; el tier 0 del prior ({', '.join(map(str, tier0))}) se declara exógeno "
                          "pero no se verifica como ancla" if tier0 else ""))
    for f in ("F6", "F7", "F8", "F9"):
        out[f] = _entry("no evaluada", "P2")
    if config.get("aggregated"):
        out["F8"]["razon"] += "; datos declarados o detectados como agregados en el tiempo"
    # Raíz unitaria y estacionalidad (diagnósticos de discover)
    st = (diagnostics or {}).get("stationarity") or {}
    if mode == "timeseries":
        ur = list(st.get("unit_root", []))
        out["raiz_unitaria"] = {"estado": "evaluada" if st else "no evaluada",
                                "prueba": "ADF (discover, en D)", "series": ur,
                                "transformacion": config.get("transform", "none")}
        seas = (diagnostics or {}).get("seasonality") or {}
        out["estacionalidad"] = {"estado": "evaluada" if seas or st else "no evaluada",
                                 "periodo": seas.get("period"),
                                 "series": sorted((seas.get("series") or {}).keys()),
                                 "desestacionalizado": bool(config.get("deseasonalize"))}
    else:
        out["raiz_unitaria"] = {"estado": "no aplica (tabular)"}
        out["estacionalidad"] = {"estado": "no aplica (tabular)"}
    out["fuentes"] = {f: out[f]["estado"] for f in F_LABELS}
    return out


def id_map_lines(m: dict) -> list[str]:
    """Texto del mapa para ``summary()``."""
    if not m:
        return []
    lines = ["Mapa de identificabilidad (E0): qué fuentes de identificación traen estos datos"]
    for f, lab in F_LABELS.items():
        e = m.get(f) or {}
        extra = ""
        if f == "F1" and e.get("estado") == "disponible":
            extra = f" (k̂={e.get('k')})"
        if f == "F3" and e.get("series"):
            extra = " (" + ", ".join(f"{v} en {d}" for v, d in list(e["series"].items())[:5]) + ")"
        lines.append(f"  {f} {lab}: {e.get('estado', '?')}{extra} — {e.get('razon', '')}")
    ru = m.get("raiz_unitaria") or {}
    if ru.get("series") is not None:
        lines.append(f"  raíz unitaria (ADF): {', '.join(ru['series']) or 'ninguna'}; "
                     f"transformación={ru.get('transformacion')}")
    es = m.get("estacionalidad") or {}
    if "periodo" in es:
        lines.append(f"  estacionalidad: periodo={es.get('periodo')}; "
                     f"series={', '.join(es.get('series') or []) or 'ninguna'}")
    return lines

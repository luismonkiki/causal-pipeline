"""
Factores pervasivos en D (R65, etapa E2 del rediseño).

Un latente que mueve a muchas series deja una huella de factor en los niveles estandarizados.
Se exige que exista en los niveles de D (razón de autovalores de Ahn–Horenstein, 2013; IC_p2 de
Bai–Ng, 2002, como respaldo) y, sobre todo, en las **innovaciones** de un VAR(τ) de D, que es
donde se valida y de donde salen las cargas que se usan.

**Guardia (generador observado).** Una serie observada que causa a muchas otras (un *hub*), o
una cadena de series observadas, también produce un factor. Para no confundirlo con un latente:

1. el factor debe estar en las innovaciones de un VAR(τ) de D (τ = ``tau_max`` efectivo):
   razón de autovalores ER > ``INNOV_RATIO_MIN``. Un hub con rezago 1..τ lo absorbe el VAR y
   no deja factor en las innovaciones;
2. **serie dominante**: con rezago 0 el hub sí deja factor en las innovaciones, pero ese factor
   es casi la innovación de una sola serie observada. Si |corr(factor j, u_i)| ≥
   ``DOMINANCE_CORR`` para alguna serie i **y** las innovaciones de las demás series cargadas
   quedan esféricas tras quitarles u_i (Bartlett: no se rechaza a ``SPHERICITY_ALPHA`` =
   0.001), el factor j se trata como observado;
3. **conjunto observado** (cadenas y redes observadas): entre las series cargadas en el factor
   j (|corr| ≥ ``LOADED_CORR``), se cuentan los pares con |ρ_ab| ≥ ``SEP_MIN_CORR`` cuya
   correlación la explica UNA sola serie observada m (min_m |ρ_ab·m|/|ρ_ab| ≤ ``SEP_RATIO``).
   Si esa fracción es ≥ ``SEP_FRAC`` (con ≥ ``SEP_MIN_PAIRS`` pares), el factor j es una
   red de series observadas y no se usa. Un latente con indicadores ruidosos nunca anula un
   par condicionando en una sola serie (ver ``separable_fraction``).

Un factor que la guardia marca como observado se **salta** y se siguen evaluando los demás
factores de las innovaciones; ``k`` es el número de factores que pasan.

**Puntajes.** Se usan las cargas de los factores de innovaciones que pasan la guardia (el mismo
factor que se validó), solo en las series cargadas en ese factor (|corr| ≥ ``LOADED_CORR``; el
resto, con cargas de ruido, vale 0), aplicadas a los niveles estandarizados de D y de C. Para la
arista →t, F(t) se calcula **quitando las filas** de t y de sus descendientes contemporáneos en D
(sin reestimar; ver ``hypotheses.factor_exclusion``); F(t−1)…F(t−τ) usan todas las filas. Sin la
restricción a las series cargadas, una fuente s no cargada recibe carga de ruido a través de su
hijo t cargado, y F(t) la contiene: el efecto contemporáneo s→t se atenúa (≈ 0.73 del efecto).

Umbrales y la simulación que los respalda: docs/DESVIACIONES.md, «Iteración 8a» y
«Correcciones tras la revisión de 8a».
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

__all__ = ["FactorModel", "estimate_factors", "ahn_horenstein_k", "bai_ng_k",
           "var_innovations", "corr_eigen", "bartlett_sphericity_p", "separable_fraction",
           "INNOV_RATIO_MIN", "DOMINANCE_CORR", "FACTOR_MIN_P", "K_MAX", "SEP_FRAC"]

K_MAX = 8
INNOV_RATIO_MIN = 1.3      # razón de autovalores de las innovaciones (R65 pedía 1.5; ver DESVIACIONES)
DOMINANCE_CORR = 0.75      # |corr| factor de innovaciones ↔ innovación de una serie (prefiltro)
LOADED_CORR = 0.3          # series «cargadas» en el factor de innovaciones (para Bartlett)
SPHERICITY_ALPHA = 0.001
SEP_FRAC = 0.40            # fracción de pares separados por una serie: generador observado
SEP_RATIO = 0.25           # |ρ_ab·m| / |ρ_ab| ≤ 0.25: el par lo «explica» la serie m
SEP_MIN_CORR = 0.2         # pares con |ρ_ab| ≥ 0.2
SEP_MIN_PAIRS = 3
FACTOR_MIN_P = 10          # con menos series no se estima un factor pervasivo


def _standardize(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (X - X.mean(axis=0)) / sd


def corr_eigen(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Autovalores (descendentes) y autovectores de la matriz de correlación de X."""
    Z = _standardize(X)
    R = (Z.T @ Z) / len(Z)
    w, V = np.linalg.eigh(R)
    order = np.argsort(w)[::-1]
    return np.clip(w[order], 0.0, None), V[:, order]


def ahn_horenstein_k(eig: np.ndarray, kmax: int) -> tuple[int, float]:
    """Razón de autovalores ER(k) = μ_k/μ_{k+1}, k = 1..kmax; devuelve (argmax, ER máximo).

    Sin el autovalor ficticio μ_0: la existencia del factor la decide la guardia de las
    innovaciones, no este criterio (con μ_0, k = 4 cargadas en p = 30 casi nunca se detecta).
    """
    kmax = int(min(kmax, len(eig) - 1))
    if kmax < 1:
        return 0, float("nan")
    ratios = eig[:kmax] / np.maximum(eig[1:kmax + 1], 1e-12)
    k = int(np.argmax(ratios)) + 1
    return k, float(ratios[k - 1])


def bai_ng_k(eig: np.ndarray, n_obs: int, kmax: int) -> int:
    """IC_p2 de Bai–Ng (2002) sobre autovalores de la correlación: argmin_k ln V(k) + k·g(N,T)."""
    N = len(eig)
    kmax = int(min(kmax, N - 1))
    g = (N + n_obs) / (N * n_obs) * math.log(min(N, n_obs))
    tot = eig.sum()
    ic = [math.log(max(eig[k:].sum() / tot, 1e-12)) + k * g for k in range(kmax + 1)]
    return int(np.argmin(ic))


def var_innovations(X: np.ndarray, tau: int) -> np.ndarray:
    """Residuos de un VAR(τ) con constante, ajustado por MCO ecuación por ecuación.

    Si hay pocas filas por parámetro (< 2), se usa ridge (λ = 0.1·n) para no dejar residuos nulos.
    """
    tau = max(1, int(tau))
    T, p = X.shape
    Y = X[tau:]
    L = np.column_stack([np.ones(T - tau)] + [X[tau - k:T - k] for k in range(1, tau + 1)])
    if len(Y) >= 2 * L.shape[1]:
        B, *_ = np.linalg.lstsq(L, Y, rcond=None)
    else:
        lam = 0.1 * len(Y)
        P = np.eye(L.shape[1]) * lam
        P[0, 0] = 0.0
        B = np.linalg.solve(L.T @ L + P, L.T @ Y)
    return Y - L @ B


def bartlett_sphericity_p(U: np.ndarray) -> float:
    """p de la prueba de esfericidad de Bartlett (H0: correlación = identidad)."""
    n, m = U.shape
    if m < 2 or n <= m + 5:
        return float("nan")
    Z = _standardize(U)
    R = (Z.T @ Z) / n
    sign, logdet = np.linalg.slogdet(R)
    if sign <= 0:
        return 0.0
    chi2 = -(n - 1 - (2 * m + 5) / 6) * logdet
    return float(stats.chi2.sf(chi2, m * (m - 1) / 2))


def separable_fraction(Uz: np.ndarray, loaded: np.ndarray, min_corr: float = SEP_MIN_CORR,
                        ratio: float = SEP_RATIO) -> tuple[float, int]:
    """Fracción de pares (a, b) de series cargadas, con |ρ_ab| ≥ ``min_corr``, cuya correlación
    explica UNA sola serie observada m del conjunto: min_m |ρ_ab·m| / |ρ_ab| ≤ ``ratio``.

    Un latente con indicadores ruidosos deja ρ_ab·m/ρ_ab ≈ (1 − l_m²)/√((1 − l_a²l_m²)(1 −
    l_b²l_m²)) > 0.5; un generador observado (hub, cadena) la anula en casi todos los pares no
    adyacentes (independencia condicional). Devuelve (fracción, número de pares).
    """
    L = np.asarray(loaded, dtype=int)
    m = len(L)
    if m < 3:
        return float("nan"), 0
    R = np.corrcoef(Uz[:, L], rowvar=False)
    ia, ib = np.triu_indices(m, 1)
    r = R[ia, ib]
    ok = np.abs(r) >= min_corr
    ia, ib, r = ia[ok], ib[ok], r[ok]
    if len(r) == 0:
        return float("nan"), 0
    Ra, Rb = R[ia], R[ib]                       # (pares, m): ρ_a·, ρ_b·
    num = r[:, None] - Ra * Rb
    den = np.sqrt(np.clip((1 - Ra ** 2) * (1 - Rb ** 2), 1e-12, None))
    part = np.abs(num / den) / np.abs(r)[:, None]
    part[np.arange(len(r)), ia] = np.inf          # m ∉ {a, b}
    part[np.arange(len(r)), ib] = np.inf
    best = part.min(axis=1)
    return float((best <= ratio).mean()), int(len(r))


@dataclass
class FactorModel:
    """Resultado de E2. ``k`` es el número de factores que se usan (0 = F1 no disponible)."""

    k: int
    names: list[str]
    tau: int
    k_levels: int = 0
    k_ah: int = 0
    k_bn: int = 0
    er_levels: float = float("nan")
    k_innov: int = 0
    er_innov: float = float("nan")
    dominant: dict | None = None          # primer factor saltado por serie dominante (hub)
    observed: list[dict] = field(default_factory=list)  # todos los factores saltados
    used_factors: list[int] = field(default_factory=list)  # índices (1..) de los usados
    reason: str = ""
    eig_levels: list[float] = field(default_factory=list)
    eig_innov: list[float] = field(default_factory=list)
    _D: np.ndarray | None = field(default=None, repr=False)
    _W: np.ndarray | None = field(default=None, repr=False)
    _loaded: np.ndarray | None = field(default=None, repr=False)
    load_corr: np.ndarray | None = field(default=None, repr=False)  # (p, k) corr(u_i, f_m) en D
    _lam: np.ndarray | None = field(default=None, repr=False)  # (p, k) cargas de un factor (ejes principales)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def available(self) -> bool:
        return self.k > 0

    def loadings(self, exclude: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
        """(columnas usadas, cargas p'×k): las de los factores de innovaciones validados por la
        guardia, solo en las series cargadas (|corr| ≥ ``LOADED_CORR``; las demás valen 0) y sin
        las filas ``exclude``. Cada columna se vuelve a normalizar; no se reestima."""
        key = tuple(sorted(set(int(e) for e in exclude)))
        if key not in self._cache:
            keep = np.array([j for j in range(self._W.shape[0]) if j not in key])
            W = np.where(self._loaded[keep], self._W[keep], 0.0)
            W = W / np.maximum(np.linalg.norm(W, axis=0), 1e-12)
            self._cache[key] = (keep, W)
        return self._cache[key]

    def scores(self, Xz: np.ndarray, exclude: tuple[int, ...] = ()) -> np.ndarray:
        """Puntajes (T, k) de los niveles Xz (ya estandarizados) sin las filas ``exclude``."""
        keep, W = self.loadings(exclude)
        return Xz[:, keep] @ W

    def proxy_residual_corr(self, s: int, t: int, exclude: tuple[int, ...] = ()) -> float:
        """8b (guardia de factores): correlación parcial ρ(u_s, u_t | F) que deja el error de
        medida del puntaje F bajo la nula «sin arista s—t». Con el modelo de factores de las
        innovaciones Σ = ΛΛᵀ + Ψ (Λ por ejes principales en las series cargadas de cada factor,
        Ψ = 1 − diag(ΛΛᵀ)) y F = Wᵀu con los mismos pesos y exclusiones que ``scores``, es la
        correlación parcial analítica de (s, t) dado F. Un F perfecto da 0; un proxy ruidoso
        deja ≈ λ_sλ_t·Var(L | F). 0 si s o t no cargan en ningún factor usado."""
        if not self.available or self._lam is None:
            return 0.0
        lam = self._lam
        if not (np.any(lam[s] != 0) and np.any(lam[t] != 0)):
            return 0.0
        keep, W = self.loadings(exclude)
        Wf = np.zeros((lam.shape[0], W.shape[1]))
        Wf[keep] = W
        S = lam @ lam.T
        S[np.diag_indices_from(S)] = 1.0
        idx = [s, t]
        Sxx = S[np.ix_(idx, idx)]
        Sxf = S[idx] @ Wf
        Sff = Wf.T @ S @ Wf
        C = Sxx - Sxf @ np.linalg.pinv(Sff) @ Sxf.T
        d = math.sqrt(max(C[0, 0] * C[1, 1], 1e-12))
        return float(C[0, 1] / d)

    def innovation_scores(self, X: np.ndarray) -> np.ndarray:
        """(T−τ, k): serie de cada factor de innovaciones en una muestra X (estandarizada), con
        un VAR(τ) ajustado a X y las cargas validadas en D (solo series cargadas); cada columna
        se estandariza. Descriptivo: sirve para fechar los choques del factor (R67)."""
        if not self.available:
            return np.zeros((max(0, len(X) - self.tau), 0))
        U = _standardize(var_innovations(np.asarray(X, dtype=float), self.tau))
        _, W = self.loadings(())
        return _standardize(U @ W)

    def to_dict(self) -> dict:
        return {"k": self.k, "k_levels": self.k_levels, "k_ah": self.k_ah, "k_bn": self.k_bn,
                "er_levels": self.er_levels, "k_innov": self.k_innov, "er_innov": self.er_innov,
                "tau": self.tau, "dominant": self.dominant, "observed": self.observed,
                "used_factors": self.used_factors, "reason": self.reason,
                "loadings_from": "innovaciones VAR(τ) de D",
                "eig_levels": self.eig_levels[:10], "eig_innov": self.eig_innov[:10],
                "thresholds": {"innov_ratio_min": INNOV_RATIO_MIN,
                               "dominance_corr": DOMINANCE_CORR, "loaded_corr": LOADED_CORR,
                               "sphericity_alpha": SPHERICITY_ALPHA, "sep_frac": SEP_FRAC,
                               "sep_ratio": SEP_RATIO, "sep_min_corr": SEP_MIN_CORR,
                               "k_max": K_MAX,
                               "min_p": FACTOR_MIN_P}}


def _load_corr(Uz: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(p, k): corr(u_i, f_m) con signo (la «carga» |λ| que reporta el plan de medición)."""
    if W.shape[1] == 0:
        return np.zeros(W.shape)
    Fz = Uz @ W
    return (Uz.T @ Fz) / (len(Uz) * np.maximum(Fz.std(0), 1e-12))


def _loaded_mask(Uz: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(p, k): serie i cargada en el factor m si |corr(u_i, f_m)| ≥ ``LOADED_CORR``."""
    if W.shape[1] == 0:
        return np.zeros(W.shape, bool)
    Fz = Uz @ W
    c = np.abs(Uz.T @ Fz) / (len(Uz) * np.maximum(Fz.std(0), 1e-12))
    return c >= LOADED_CORR


def _principal_axis(R: np.ndarray, iters: int = 50) -> np.ndarray:
    """Cargas de UN factor (ejes principales iterados) de una matriz de correlación R."""
    h = np.clip(1 - 1 / np.diag(np.linalg.pinv(R)), 0.05, 0.995)   # comunalidades iniciales (SMC)
    lam = np.zeros(len(R))
    for _ in range(iters):
        Rr = R.copy()
        Rr[np.diag_indices_from(Rr)] = h
        w, V = np.linalg.eigh(Rr)
        lam = V[:, -1] * math.sqrt(max(w[-1], 0.0))
        h = np.clip(lam ** 2, 0.05, 0.995)
    return lam * np.sign(lam.sum() or 1.0)


def _factor_loadings(Uz: np.ndarray, loaded: np.ndarray) -> np.ndarray:
    """(p, k): cargas λ de cada factor usado, por ejes principales en sus series cargadas (0 en
    las demás). Signo alineado con la correlación serie–factor."""
    lam = np.zeros(loaded.shape)
    for m in range(loaded.shape[1]):
        L = np.flatnonzero(loaded[:, m])
        if len(L) >= 3:
            lam[L, m] = np.abs(_principal_axis(np.corrcoef(Uz[:, L], rowvar=False)))
    return lam


def _observed_generator(Uz: np.ndarray, v: np.ndarray, names: list[str], j: int,
                        dominance_corr: float, sep_frac: float) -> dict | None:
    """Guardia de un factor de innovaciones (cargas ``v``): dict si es observado, None si no."""
    f = Uz @ v
    c = np.abs((Uz.T @ f) / (len(f) * f.std()))
    i_dom = int(np.argmax(c))
    if c[i_dom] >= dominance_corr:
        loaded = [i for i in np.flatnonzero(c >= LOADED_CORR) if i != i_dom]
        sph = float("nan")
        if len(loaded) >= 2:
            ud = Uz[:, i_dom]
            R = Uz[:, loaded] - np.outer(ud, (ud @ Uz[:, loaded]) / (ud @ ud))
            sph = bartlett_sphericity_p(R)
        if not (np.isfinite(sph) and sph <= SPHERICITY_ALPHA):
            return {"factor": j + 1, "kind": "serie", "series": names[i_dom],
                    "corr": float(c[i_dom]), "n_loaded": len(loaded), "sphericity_p": sph}
    if sep_frac <= 1.0:
        loaded = np.flatnonzero(c >= LOADED_CORR)
        frac, npairs = separable_fraction(Uz, loaded)
        if npairs >= SEP_MIN_PAIRS and frac >= sep_frac:
            return {"factor": j + 1, "kind": "conjunto",
                    "series": [names[i] for i in loaded], "sep_frac": frac, "n_pairs": npairs}
    return None


def estimate_factors(Dz: np.ndarray, names: list[str], tau: int, *, timeseries: bool = True,
                     kmax: int = K_MAX, guard: bool = True,
                     innov_ratio_min: float = INNOV_RATIO_MIN,
                     dominance_corr: float = DOMINANCE_CORR,
                     sep_frac: float = SEP_FRAC) -> FactorModel:
    """E2: factores pervasivos en D estandarizada, con la guardia de generador observado.

    En tabular no hay innovaciones: la guardia usa los propios datos (un hub contemporáneo es
    exactamente el caso de rezago 0). ``guard=False`` (solo diagnóstico) usa los factores de
    las innovaciones sin la guardia.
    """
    Dz = np.asarray(Dz, dtype=float)
    T, p = Dz.shape
    names = list(names)
    fm = FactorModel(k=0, names=names, tau=int(tau), _D=_standardize(Dz))
    if p < FACTOR_MIN_P:
        fm.reason = f"p={p} < {FACTOR_MIN_P}: no se estima un factor pervasivo"
        return fm
    kmax = int(min(kmax, max(1, (p - 1) // 2)))
    eig, _ = corr_eigen(Dz)
    fm.eig_levels = eig.tolist()
    fm.k_ah, fm.er_levels = ahn_horenstein_k(eig, kmax)
    fm.k_bn = bai_ng_k(eig, T, kmax)
    # Respaldo: si la razón de AH no es finita (autovalores ~0), se usa Bai–Ng
    fm.k_levels = fm.k_ah if np.isfinite(fm.er_levels) else fm.k_bn
    if fm.k_levels == 0:
        fm.reason = "sin factor en niveles"
        return fm
    U = var_innovations(Dz, tau) if timeseries else Dz.copy()
    Uz = _standardize(U)
    eu, Vu = corr_eigen(U)
    fm.eig_innov = eu.tolist()
    k_u, er_u = ahn_horenstein_k(eu, kmax)
    fm.er_innov = er_u
    if not guard:
        fm.k_innov = k_u if np.isfinite(er_u) else 0
        fm.used_factors = list(range(1, fm.k_innov + 1))
        fm._W, fm.k = Vu[:, :fm.k_innov], fm.k_innov
        fm._loaded = _loaded_mask(Uz, fm._W)
        fm.load_corr = _load_corr(Uz, fm._W)
        fm.reason = "sin guardia (solo diagnóstico)"
        return fm
    fm.k_innov = k_u if np.isfinite(er_u) and er_u > innov_ratio_min else 0
    if fm.k_innov == 0:
        fm.reason = (f"factor en niveles (k={fm.k_levels}) ausente en las innovaciones del "
                     f"VAR({max(1, int(tau))}) (ER={er_u:.2f} ≤ {innov_ratio_min}): hub observado "
                     "con rezago o dinámica propia")
        return fm
    keep_f: list[int] = []
    for j in range(fm.k_innov):
        obs = _observed_generator(Uz, Vu[:, j], names, j, dominance_corr, sep_frac)
        if obs is None:
            keep_f.append(j)
            continue
        fm.observed.append(obs)
        if obs["kind"] == "serie" and fm.dominant is None:
            fm.dominant = obs
    fm.used_factors = [j + 1 for j in keep_f]
    fm._W = Vu[:, keep_f]
    fm._loaded = _loaded_mask(Uz, fm._W)
    fm.load_corr = _load_corr(Uz, fm._W)
    fm._lam = _factor_loadings(Uz, fm._loaded) * np.sign(fm.load_corr)
    fm.k = len(keep_f)
    skipped = "; ".join(
        f"factor {o['factor']} saltado: "
        + (f"dominado por {o['series']} (|corr|={o['corr']:.2f}; resto esférico, "
           f"p={o['sphericity_p']:.2g})" if o["kind"] == "serie" else
           f"generador observado: {o['sep_frac']:.0%} de {o['n_pairs']} pares de series "
           "cargadas separados por una sola serie (cadena o red observada)")
        for o in fm.observed)
    if fm.k > 0:
        fm.reason = (f"F1 disponible: k={fm.k} (factores de innovaciones {fm.used_factors} de "
                     f"{fm.k_innov}; niveles {fm.k_levels})" + (f"; {skipped}" if skipped else ""))
    else:
        fm.reason = f"todos los factores de las innovaciones son observados: {skipped}"
    return fm

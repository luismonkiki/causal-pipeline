"""
Hipótesis causales rankeadas con nivel de evidencia (SPEC_ADDENDUM_01, R36–R50).

Flujo: la muestra se divide en D (descubrimiento) y C (confirmación). ``discover`` ve solo D;
cada arista del consenso de D se confirma en C con una correlación parcial (o DML), se
corrige por pruebas múltiples con Benjamini–Yekutieli, se somete a placebos (desfase
circular o permutación, adelanto tipo Sims) y, si hay entornos informativos, a una prueba
de invarianza. El resultado es una escala ORDINAL de supervivencia a pruebas (0–4), no una
probabilidad de causalidad.
"""
from __future__ import annotations

import json
import math
import time
import warnings as _warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from . import api as _api
from .discovery import checks
from .discovery.prior import PriorKnowledge

__all__ = ["generate_hypotheses", "HypothesisResult", "evidence_level", "LEVEL_LABELS",
           "by_qvalues", "replicated_mask", "parcorr_test", "confirm_design", "lead_design",
           "invariance_test", "env_informative_p",
           "HYP_SCHEMA_VERSION", "HYP_COLUMNS"]

HYP_SCHEMA_VERSION = "hyp-1.0"
LEVEL_LABELS = {0: "asociacion", 1: "estable", 2: "replicada", 3: "sobrevive_controles",
                4: "invariante"}
HYP_COLUMNS = [
    "rank_evidence", "rank_novelty", "source", "target", "lag", "edge_type", "evidence_level",
    "evidence_label", "evidence_reasons", "flags", "adjacency_freq", "directed_stability",
    "half_agreement", "pag_mark", "confusor_check", "confirm_n", "confirm_stat", "confirm_p", "confirm_q",
    "confirm_sign_agree", "effect_confirm", "effect_ci_low", "effect_ci_high", "placebo_shift_p",
    "placebo_lead_p", "placebo_lead_fail", "invariance_status", "invariance_p",
    "env_informative_p", "icp_parent", "novelty", "llm_prior", "hypothesis_text",
]
# Topes (R43): el nivel no puede superar el valor indicado
CAPS = {"deterministic": 0, "prior_violation": 0, "bidireccional_pag": 1, "no_invariante": 2,
        "confirmacion_insuficiente": 1}
# Penalizaciones (−1 cada una, después de los topes)
PENALTIES = ("posible_confusor", "estacionalidad_comun", "entornos_estimados")
# Solo documentan (no restan). VALF-2: ``desacuerdo_mitades`` (half_agreement < 0.5) pasó de
# penalización a información: en los escenarios de series del validador marcó al 20 % de las
# hipótesis correctas (44 % en el caso realista p=32) frente al 41 % de las incorrectas (61 %);
# la variante con prueba de heterogeneidad entre mitades no discriminó (2 % frente a 2 %).
# Detalle en docs/DESVIACIONES.md.
# REV7-3: con el diagnóstico LPCMCI LOCAL (series con p > max_vars_full), ``no_descartado`` se
# marca como ``posible_confusor_local`` y solo informa: en el caso realista p=32 cayó en 15/39
# correctas frente a 11/23 incorrectas (no discrimina, mismo criterio que VALF-2).
INFO_FLAGS = ("retroalimentacion_o_confusor", "agregacion_temporal_posible", "icp_rechaza_todo",
              "desacuerdo_mitades", "posible_confusor_local")
MIN_OBS_PER_PARAM = 10


# ── Nivel de evidencia (R42–R43) ─────────────────────────

def evidence_level(*, stable: bool, replicated: bool, shift_ok: bool, lead_fail: bool,
                   invariance_status: str, icp_parent=np.nan, flags: Sequence[str] = (),
                   reasons: Sequence[str] = ()) -> tuple[int, str]:
    """Nivel ordinal 0–4 y razones (algoritmo determinista de R42).

    1) base = mayor k cuyos requisitos de PRUEBAS se cumplen; 2) topes de R43;
    3) se resta 1 por cada penalización. Las penalizaciones no bloquean además el nivel 3
    (se aplican una sola vez, como resta).
    """
    why = list(reasons)
    base = 0
    if stable:
        base = 1
        if replicated and shift_ok:
            base = 2
            if not lead_fail:
                base = 3
                icp_ok = not (isinstance(icp_parent, (bool, np.bool_)) and not icp_parent)
                if invariance_status == "invariante" and icp_ok:
                    base = 4
                else:
                    why.append(f"max3:invarianza={invariance_status}"
                               + ("" if icp_ok else ";icp_parent=False"))
    why.append(f"base={base}")
    level = base
    for f in flags:
        if f in CAPS and level > CAPS[f]:
            level = CAPS[f]
            why.append(f"tope_{f}={CAPS[f]}")
    pen = [f for f in flags if f in PENALTIES]
    if pen and level > 0:
        new = max(0, level - len(pen))
        why.append(f"penalizacion({'+'.join(pen)})={level}->{new}")
        level = new
    return level, ";".join(why)


# ── Utilidades estadísticas ──────────────────────────────

def _resid(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return v - Q @ (Q.T @ v)


def _basis(Z: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(Z)), Z]) if Z.size else np.ones((len(Z), 1))
    Q, _ = np.linalg.qr(A)
    return Q


def parcorr_test(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> tuple[float, float, int]:
    """Correlación parcial de y con x dado Z, Fisher-z con gl = n − |Z| − 3. Devuelve (r, p, gl)."""
    Q = _basis(Z)
    ry, rx = _resid(y, Q), _resid(x, Q)
    den = math.sqrt(float(ry @ ry) * float(rx @ rx))
    r = float(ry @ rx) / den if den > 0 else 0.0
    dof = len(y) - Z.shape[1] - 3
    if dof < 1:
        return r, float("nan"), dof
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)) * math.sqrt(dof)
    return r, float(2 * stats.norm.sf(abs(z))), dof


def _std_coef(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> float:
    M = np.column_stack([x, Z]) if Z.size else x[:, None]
    sd = M.std(axis=0)
    if y.std() == 0 or np.any(sd == 0):
        return float("nan")
    Ms = (M - M.mean(0)) / sd
    ys = (y - y.mean()) / y.std()
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(ys)), Ms]), ys, rcond=None)
    return float(beta[1])


# ── Diseño por arista ────────────────────────────────────

Spec = tuple[int, int]  # (índice de variable, rezago); rezago < 0 = adelanto


@dataclass
class EdgeDesign:
    """Columnas de una prueba: y = target(t), x = spec_x, Z = specs_z."""

    target: int
    x: Spec
    z: list[Spec]

    def build(self, X: np.ndarray, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray,
                                                                           np.ndarray, np.ndarray]:
        lags = [self.x[1]] + [l for _, l in self.z] + [0]
        lo, hi = max(lags), min(lags)  # hi ≤ 0 si hay adelantos
        T = X.shape[0]
        t = np.arange(lo, T + min(hi, 0))
        if rows is not None:
            t = t[np.isin(t, rows)]
        y = X[t, self.target]
        x = X[t - self.x[1], self.x[0]]
        Z = np.column_stack([X[t - l, v] for v, l in self.z]) if self.z else np.zeros((len(t), 0))
        return y, x, Z, t


def confirm_design(s: int, t: int, lag: int, parents: dict[int, set[Spec]], mode: str,
                   tau_max: int) -> EdgeDesign:
    """Conjunto de ajuste Z de R37 (elegido con el grafo de D, nunca mirando C)."""
    if mode == "tabular":
        z = sorted({(v, 0) for v, _ in parents.get(t, set()) if v != s})
        return EdgeDesign(t, (s, 0), z)
    z: set[Spec] = {(t, k) for k in range(1, tau_max + 1)}
    z |= {pv for pv in parents.get(t, set()) if pv != (s, lag) and not (pv[0] == t and pv[1] == 0)}
    z |= {(v, l + lag) for v, l in parents.get(s, set()) if (v, l + lag) != (t, 0)}
    z.discard((s, lag))
    return EdgeDesign(t, (s, lag), sorted(z))


def lead_design(base: EdgeDesign, h: int, tau_max: int) -> EdgeDesign:
    """Placebo de adelanto tipo Sims: x = s(t+h), Z ∪ {s(t−k): k = 0..ℓ+tau_max} (obligatorio)."""
    s, lag = base.x
    z = set(base.z) | {(s, k) for k in range(0, lag + tau_max + 1)}
    return EdgeDesign(base.target, (s, -h), sorted(z))


# ── Entornos e invarianza (R39, R41) ─────────────────────

def env_informative_p(x: np.ndarray, env: np.ndarray) -> float:
    """ANOVA de una vía + Levene sobre la fuente entre entornos, combinados por Bonferroni."""
    groups = [x[env == e] for e in np.unique(env)]
    groups = [g for g in groups if len(g) > 2]
    if len(groups) < 2:
        return float("nan")
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        pa = stats.f_oneway(*groups).pvalue
        pl = stats.levene(*groups).pvalue
    return float(min(1.0, 2 * min(pa, pl)))


def prewhiten(x: np.ndarray, k: int) -> np.ndarray:
    """Residuo AR(k) de x (misma longitud; los k primeros quedan como x − media).

    En series, ANOVA/Levene sobre bloques de una serie autocorrelacionada rechazan de más
    (las medias de bloque varían por la persistencia); se prueba sobre las innovaciones.
    """
    k = max(1, int(k))
    out = x - x.mean()
    if len(x) <= 3 * k:
        return out
    Y = x[k:]
    L = np.column_stack([np.ones(len(Y))] + [x[k - j:len(x) - j] for j in range(1, k + 1)])
    beta, *_ = np.linalg.lstsq(L, Y, rcond=None)
    out[k:] = Y - L @ beta
    return out


def invariance_test(y: np.ndarray, x: np.ndarray, Z: np.ndarray, env: np.ndarray) -> float:
    """Prueba local de invarianza (aprox. del «método II» de ICP): Chow con interacciones
    entorno × regresor (F) y Levene sobre los residuos agrupados, combinadas por Bonferroni."""
    M = np.column_stack([np.ones(len(y)), x, Z]) if Z.size else np.column_stack([np.ones(len(y)), x])
    labs = np.unique(env)
    beta, *_ = np.linalg.lstsq(M, y, rcond=None)
    res_p = y - M @ beta
    rss_p = float(res_p @ res_p)
    blocks = [M * (env == e)[:, None] for e in labs]
    F_full = np.column_stack(blocks)
    bf, *_ = np.linalg.lstsq(F_full, y, rcond=None)
    res_f = y - F_full @ bf
    rss_f = float(res_f @ res_f)
    k_p, k_f = M.shape[1], F_full.shape[1]
    dof = len(y) - k_f
    if dof < 1 or rss_f <= 0:
        return float("nan")
    Fst = ((rss_p - rss_f) / (k_f - k_p)) / (rss_f / dof)
    p_chow = float(stats.f.sf(Fst, k_f - k_p, dof))
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        p_lev = float(stats.levene(*[res_p[env == e] for e in labs]).pvalue)
    return float(min(1.0, 2 * min(p_chow, p_lev)))


def icp_parent_check(y: np.ndarray, candidates: np.ndarray, env: np.ndarray, s_col: int,
                     alpha: float = 0.05) -> tuple[Any, str]:
    """ICP completo con ``causalicp`` (opcional). Devuelve (s ∈ estimate | NaN, nota)."""
    try:
        import causalicp
    except ImportError:
        return np.nan, "icp_no_instalado"
    data = [np.column_stack([candidates[env == e], y[env == e]]) for e in np.unique(env)]
    target = candidates.shape[1]
    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            res = causalicp.fit(data, target, alpha=alpha, verbose=False, color=False)
    except Exception as exc:  # anotado
        return np.nan, f"icp_error:{type(exc).__name__}"
    if res.estimate is None:
        return np.nan, "icp_rechaza_todo"
    return bool(s_col in res.estimate), "icp_ok"


# ── Resultado ────────────────────────────────────────────

@dataclass
class HypothesisResult:
    """Hipótesis rankeadas (esquema ``hyp-1.0``) y metadatos del procedimiento."""

    hypotheses: pd.DataFrame
    self_loops: pd.DataFrame
    discovery: Any
    split: dict
    environments: dict
    warnings: list[str]
    config: dict
    timings: dict[str, float] = field(default_factory=dict)

    def to_csv(self, path) -> None:
        self.hypotheses.to_csv(path, index=False)

    def to_json(self, path) -> None:
        payload = {"schema_version": HYP_SCHEMA_VERSION,
                   "hypotheses": json.loads(self.hypotheses.to_json(orient="records")),
                   "self_loops": json.loads(self.self_loops.to_json(orient="records")),
                   "split": self.split, "environments": self.environments,
                   "warnings": self.warnings, "config": self.config, "timings": self.timings,
                   "discovery_warnings": self.discovery.warnings,
                   "discovery_failures": self.discovery.failures}
        Path(path).write_text(json.dumps(payload, indent=2, default=_api._json_default,
                                         ensure_ascii=False))

    def summary(self, top: int = 20) -> str:
        """Texto en español: una línea por hipótesis (evidencia y, si existe, novedad aparte)."""
        h = self.hypotheses.head(top)
        lines = ["Hipótesis por nivel de evidencia (escala ordinal de supervivencia a pruebas; "
                 "NO es probabilidad de causalidad)"]
        has_nov = self.hypotheses["novelty"].notna().any()
        for r in h.itertuples(index=False):
            lag = f"(t−{r.lag})" if self.config.get("mode") == "timeseries" else ""
            nov = f" | novedad={r.novelty:.2f} (rank {int(r.rank_novelty)})" if has_nov and \
                pd.notna(r.novelty) else ""
            lines.append(f"{int(r.rank_evidence):>3}. {r.source}{lag} {r.edge_type} {r.target} | "
                         f"nivel {int(r.evidence_level)} ({r.evidence_label}) | q={r.confirm_q:.3g}"
                         f"{nov}")
        return "\n".join(lines)


# ── Preparación ──────────────────────────────────────────

def _env_labels(data: pd.DataFrame, environments, prior: PriorKnowledge | None,
                mode: str) -> tuple[pd.DataFrame, np.ndarray | None, str, list[str]]:
    """Separa la etiqueta de entorno y valida su exogeneidad (R39)."""
    warns: list[str] = []
    tier0 = set(prior.tiers[0]) if prior is not None and prior.tiers else set()
    if isinstance(environments, pd.Series):
        name = environments.name
        if name is not None and str(name) in map(str, data.columns) and str(name) not in tier0:
            raise ValueError(f"El entorno se deriva de la variable analizada {name!r}: no es exógeno "
                             "(declárela en el tier 0 del prior si lo es)")
        if len(environments) != len(data):
            raise ValueError("environments debe tener una etiqueta por fila")
        return data, np.asarray(environments.astype(str)), "usuario", warns
    if isinstance(environments, str) and environments not in ("auto", "none", "detect"):
        if environments not in data.columns:
            raise ValueError(f"Columna de entorno inexistente: {environments!r}")
        col = data[environments]
        if environments in tier0:
            return data, np.asarray(col.astype(str)), "usuario(tier0)", warns
        if pd.api.types.is_numeric_dtype(col) and col.nunique() > 20:
            raise ValueError(f"La columna de entorno {environments!r} parece una variable analizada "
                             "(numérica continua): defina los entornos de forma exógena o declárela "
                             "en el tier 0")
        return data.drop(columns=[environments]), np.asarray(col.astype(str)), "usuario", warns
    if environments == "detect":
        raise ValueError("environments='detect' (ruptures) no está implementado en esta iteración")
    return data, None, str(environments), warns


def _parents_from_consensus(edges: pd.DataFrame, idx: dict[str, int]) -> dict[int, set[Spec]]:
    par: dict[int, set[Spec]] = {}
    for r in edges[edges.in_consensus & (edges.edge_type == "-->")].itertuples(index=False):
        par.setdefault(idx[r.target], set()).add((idx[r.source], int(r.lag)))
    return par


def _prepare_confirm(C: pd.DataFrame, res, mode: str) -> pd.DataFrame:
    """Aplica a C la MISMA transformación que discover aplicó a D (sin mirar C para decidirla)."""
    cfg = res.config
    Cd = C[res.variables].astype(float).copy()
    if mode == "timeseries":
        tr = cfg.get("transform", "none")
        if tr == "diff":
            Cd = Cd.diff().iloc[1:]
        elif tr == "auto":
            ur = [c for c in res.diagnostics.get("stationarity", {}).get("unit_root", [])
                  if c in Cd.columns]
            for c in ur:
                Cd[c] = Cd[c].diff()
            Cd = Cd.iloc[1:] if ur else Cd
        seas = res.diagnostics.get("seasonality") or {}
        if cfg.get("deseasonalize") and seas.get("period"):
            Cd = checks.deseasonalize(Cd, int(seas["period"]))
    sd = Cd.std(ddof=0).replace(0, 1.0)
    return (Cd - Cd.mean()) / sd


# ── API principal ────────────────────────────────────────

def generate_hypotheses(
    data: pd.DataFrame,
    mode: Literal["auto", "tabular", "timeseries"] = "auto",
    environments="auto",
    confirm_frac: float = 0.5,
    confirm_method: Literal["parcorr", "dml"] = "parcorr",
    q_level: float = 0.05,
    n_placebo: int = 99,
    lead_horizons: Sequence[int] | None = None,
    seed: int = 0,
    **discover_kwargs,
) -> HypothesisResult:
    """Genera hipótesis causales rankeadas por nivel de evidencia (0–4).

    El nivel es una escala ORDINAL de supervivencia a pruebas (estabilidad, replicación fuera
    de muestra con BY, placebos, invarianza), no una probabilidad de causalidad. Sin entornos
    informativos el máximo es 3. La confusión oculta estacionaria (sobre todo con rezago) puede
    sobrevivir a la replicación y a los placebos.
    ``aggregated=True`` (opcional) declara datos agregados en el tiempo (solo advierte).
    """
    t_all = time.perf_counter()
    if not 0.2 <= confirm_frac <= 0.7:
        raise ValueError(f"confirm_frac debe estar en [0.2, 0.7] (recibido {confirm_frac})")
    if confirm_method not in ("parcorr", "dml"):
        raise ValueError(f"confirm_method desconocido: {confirm_method}")
    if not 0 < q_level < 1:
        raise ValueError("q_level debe estar en (0, 1)")
    if n_placebo < 1:
        raise ValueError("n_placebo debe ser ≥ 1")
    aggregated = bool(discover_kwargs.pop("aggregated", False))
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    mode = _api._detect_mode(data, mode)
    if confirm_method == "dml" and mode == "timeseries":
        raise ValueError("confirm_method='dml' no está disponible en series: el cross-fitting i.i.d. "
                         "no es válido con dependencia temporal")
    prior = discover_kwargs.get("prior")
    data, env_all, env_kind, warns = _env_labels(data, environments, prior, mode)
    if env_all is not None and len(np.unique(env_all)) > max(2, len(data) // 20):
        raise ValueError(f"Demasiados entornos ({len(np.unique(env_all))}) para n={len(data)}: "
                         "use una etiqueta categórica con pocos niveles")
    rng = np.random.default_rng(seed)
    n = len(data)
    budget = discover_kwargs.get("budget") or _api.Budget()

    # ── R36: división ───────────────────────────────────
    if mode == "tabular":
        if env_all is not None:
            c_idx = []
            for e in np.unique(env_all):
                rows = np.flatnonzero(env_all == e)
                perm = rng.permutation(rows)
                c_idx.extend(perm[: int(math.ceil(confirm_frac * len(rows)))])
            c_pos = np.sort(np.asarray(c_idx))
        else:
            c_pos = np.sort(rng.permutation(n)[: int(math.ceil(confirm_frac * n))])
        d_pos = np.setdiff1d(np.arange(n), c_pos)
        if n * confirm_frac < 100:
            warns.append(f"Confirmación con pocas observaciones (n·confirm_frac={n * confirm_frac:.0f} "
                         "< 100): baja potencia")
    else:
        n_d = int(math.floor((1 - confirm_frac) * n))
        d_pos = np.arange(n_d)
        c_pos = None  # se fija tras discover (el hueco depende de tau_max y block_length)
        if n * confirm_frac < 120:
            warns.append(f"Confirmación con pocas observaciones (T·confirm_frac={n * confirm_frac:.0f} "
                         "< 120): baja potencia")
    D = data.iloc[d_pos]

    t0 = time.perf_counter()
    if mode == "timeseries":
        # F13: la regla de rezagos usa el T total, no el de D; si no, confirm_frac=0.5 bastaba
        # para bajar tau_max (a 1 con p=32, T=360) y volver imposibles los rezagos ≥ 2.
        discover_kwargs.setdefault("lag_budget_T", n)
    res = _api.discover(D, mode=mode, seed=seed, **discover_kwargs)
    t_disc = time.perf_counter() - t0
    t1 = time.perf_counter()

    tau_max = int(res.config.get("tau_max") or 0)
    tau_req = int(res.config.get("tau_max_requested") or 0)
    if mode == "timeseries" and tau_max < tau_req:
        warns.append(f"tau_max aplicado = {tau_max} < pedido = {tau_req} (presupuesto de rezagos): "
                     f"ninguna hipótesis puede tener rezago > {tau_max}")
    if mode == "timeseries":
        gap = tau_max + int(res.config.get("block_length") or 0)
        c_pos = np.arange(len(d_pos) + gap, n)
        split = {"D": [int(d_pos[0]), int(d_pos[-1])], "gap": gap,
                 "C": [int(c_pos[0]), int(c_pos[-1])] if len(c_pos) else None,
                 "n_D": int(len(d_pos)), "n_C": int(len(c_pos))}
    else:
        split = {"D_index": data.index[d_pos].tolist(), "C_index": data.index[c_pos].tolist(),
                 "n_D": int(len(d_pos)), "n_C": int(len(c_pos)), "stratified": env_all is not None}
    if len(c_pos) < 20:
        raise ValueError(f"La parte de confirmación tiene solo {len(c_pos)} observaciones")
    C = data.iloc[c_pos]
    Cz = _prepare_confirm(C, res, mode)
    Xc = Cz.to_numpy(dtype=float)
    names = list(res.variables)
    idx = {v: i for i, v in enumerate(names)}
    T_C = Xc.shape[0]
    offset = len(C) - T_C  # filas perdidas al diferenciar C

    # ── R39: entornos dentro de C ───────────────────────
    if env_all is not None:
        env_c = env_all[c_pos][offset:]
        env_info = {"kind": env_kind, "labels": sorted(map(str, np.unique(env_c)))}
    elif mode == "timeseries" and env_kind == "auto":
        K = 3 if T_C >= 300 else 2
        env_c = np.concatenate([np.full(len(b), k) for k, b in
                                enumerate(np.array_split(np.arange(T_C), K))]).astype(str)
        env_info = {"kind": "auto_bloques", "K": K}
    else:
        env_c = None
        env_info = {"kind": "sin_entornos"}
        warns.append("Sin entornos: la invarianza no se evalúa y el nivel máximo es 3"
                     + (" (en tabular no se crean entornos automáticos: el orden de las filas no "
                        "tiene significado)" if mode == "tabular" else ""))
    if env_c is not None:
        env_info["sizes"] = {str(k): int(v) for k, v in zip(*np.unique(env_c, return_counts=True))}

    # ── Candidatas ──────────────────────────────────────
    E = res.edges
    cons = E[E.in_consensus]
    self_loops = cons[cons.source == cons.target].reset_index(drop=True)
    cand = cons[cons.source != cons.target].reset_index(drop=True)
    parents = _parents_from_consensus(E, idx)
    period = None
    latent_local = (res.diagnostics.get("latent_check") or {}).get("method") == "lpcmci_local"
    seas = res.diagnostics.get("seasonality") or {}
    if seas.get("period"):
        period = int(seas["period"])
    elif mode == "timeseries":
        period = checks.season_period_from_index(data.index)
    seasonal_vars = set((seas.get("series") or {}).keys())
    leads = list(lead_horizons) if lead_horizons is not None else \
        [1, 2, 3] + ([period] if period and period not in (1, 2, 3) else [])
    agg_possible = aggregated or (mode == "timeseries" and isinstance(data.index, pd.PeriodIndex)
                                  and data.index.freqstr[:1].upper() in ("Q", "A", "Y"))

    rows = []
    for r in cand.itertuples(index=False):
        s, t, lag = idx[r.source], idx[r.target], int(r.lag)
        des = confirm_design(s, t, lag, parents, mode, tau_max)
        y, x, Z, tt = des.build(Xc)
        flags: list[str] = []
        row = {"source": r.source, "target": r.target, "lag": lag, "edge_type": r.edge_type,
               "adjacency_freq": r.adjacency_freq, "directed_stability": r.directed_stability,
               "half_agreement": r.half_agreement, "pag_mark": r.pag_mark,
               "confusor_check": r.confusor_check,
               "novelty": r.novelty, "llm_prior": r.llm_prior, "strength_D": r.strength,
               "prior_status": r.prior_status, "D_flags": r.flags,
               "effect_ci_low": np.nan, "effect_ci_high": np.nan}
        n_eff = len(y)
        row["confirm_n"] = n_eff
        need = MIN_OBS_PER_PARAM * (Z.shape[1] + 2)
        insufficient = n_eff < need
        if insufficient:
            flags.append("confirmacion_insuficiente")
            row.update(confirm_stat=np.nan, confirm_p=np.nan, effect_confirm=np.nan,
                       placebo_shift_p=np.nan, placebo_lead_p=np.nan)
        else:
            rr, pp, _ = parcorr_test(y, x, Z)
            row.update(confirm_stat=rr, confirm_p=pp, effect_confirm=_std_coef(y, x, Z))
            if confirm_method == "dml":
                row.update(_dml_confirm(y, x, Z, seed))
            # R40a: nula que conserva la autocorrelación / permutación
            row["placebo_shift_p"] = _placebo_shift(Xc, des, rr, mode, n_placebo, rng, env_c, tt,
                                                    period if mode == "timeseries" else None)
            # R40b: adelanto tipo Sims (series)
            if mode == "timeseries":
                lp = []
                for h in leads:
                    ld = lead_design(des, h, tau_max)
                    yl, xl, Zl, _ = ld.build(Xc)
                    if len(yl) >= MIN_OBS_PER_PARAM * (Zl.shape[1] + 2):
                        lp.append(parcorr_test(yl, xl, Zl)[1])
                row["placebo_lead_p"] = min(1.0, min(lp) * len(lp)) if lp else np.nan
            else:
                row["placebo_lead_p"] = np.nan
        row["placebo_lead_fail"] = bool(pd.notna(row["placebo_lead_p"]) and row["placebo_lead_p"] < 0.05)
        sD = r.strength
        row["confirm_sign_agree"] = bool(pd.notna(sD) and pd.notna(row["effect_confirm"])
                                         and np.sign(sD) == np.sign(row["effect_confirm"]))
        # R41: invarianza local
        status, inv_p, inf_p, icp = "sin_entornos", np.nan, np.nan, np.nan
        if env_c is not None and not insufficient:
            ev = env_c[tt]
            labs, counts = np.unique(ev, return_counts=True)
            if len(labs) < 2 or counts.min() < MIN_OBS_PER_PARAM * (Z.shape[1] + 2):
                status = "insuficiente"
            else:
                inf_p = env_informative_p(prewhiten(x, tau_max) if mode == "timeseries" else x, ev)
                inv_p = invariance_test(y, x, Z, ev)
                if pd.notna(inv_p) and inv_p < 0.05:
                    status = "no_invariante"
                elif pd.notna(inf_p) and inf_p < 0.05:
                    status = "invariante"
                else:
                    status = "no_informativo"
                if mode == "tabular" and Z.shape[1] + 1 <= 8:
                    icp, note = icp_parent_check(y, np.column_stack([x, Z]), ev, 0)
                    if note == "icp_rechaza_todo":
                        flags.append("icp_rechaza_todo")
                    row["icp_note"] = note
        row.update(invariance_status=status, invariance_p=inv_p, env_informative_p=inf_p,
                   icp_parent=icp)
        # R43: banderas
        if "deterministic" in str(r.flags):
            flags.append("deterministic")
        if r.prior_status in ("forbidden", "tier_violation"):
            flags.append("prior_violation")
        if r.confusor_check == "indicado":
            flags.append("bidireccional_pag")
        if status == "no_invariante":
            flags.append("no_invariante")
        if r.confusor_check == "no_descartado":
            flags.append("posible_confusor_local" if latent_local else "posible_confusor")
        if pd.notna(r.half_agreement) and r.half_agreement < 0.5:
            flags.append("desacuerdo_mitades")  # VALF-2: solo información (INFO_FLAGS)
        if r.source in seasonal_vars and r.target in seasonal_vars and \
                not res.config.get("deseasonalize"):
            flags.append("estacionalidad_comun")
        if row["placebo_lead_fail"]:
            flags.append("retroalimentacion_o_confusor")
        if agg_possible:
            flags.append("agregacion_temporal_posible")
        row["flags"] = ";".join(flags)
        row["_insufficient"] = insufficient
        rows.append(row)

    H = pd.DataFrame(rows)
    if len(H):
        H = _finalize(H, q_level, mode, res)
    else:
        H = pd.DataFrame(columns=HYP_COLUMNS)
    H.attrs["schema_version"] = HYP_SCHEMA_VERSION
    t_post = time.perf_counter() - t1
    timings = {"discover": t_disc, "post": t_post, "total": time.perf_counter() - t_all}
    cfg = {"mode": mode, "confirm_frac": confirm_frac, "confirm_method": confirm_method,
           "q_level": q_level, "n_placebo": n_placebo, "lead_horizons": leads, "seed": seed,
           "season_period": period, "tau_max": tau_max, "tau_max_requested": tau_req,
           "lag_budget_T": res.config.get("lag_budget_T"), "aggregated": agg_possible,
           "min_stability": res.config.get("min_stability"), "environments": env_info["kind"],
           "placebo_null": ("permutacion" if mode == "tabular" else
                            "ciclos" if period and period > 1 and T_C // period >= 5 else "desfase")}
    if mode == "timeseries" and (res.config.get("min_stability") or 0.5) < 0.8:
        warns.append("En series se recomienda min_stability=0.8 para el nivel 1 (validación: la franja "
                     "0.5–0.6 acierta < 50 %)")
    nonflat = H[H.invariance_status == "no_invariante"] if len(H) else H
    if len(H) and len(nonflat) / len(H) >= 0.5 and env_c is not None:
        warns.append(f"{len(nonflat)} de {len(H)} hipótesis con mecanismo inestable entre entornos: "
                     "posible cambio de régimen")
    return HypothesisResult(hypotheses=H, self_loops=self_loops, discovery=res, split=split,
                            environments=env_info, warnings=warns + list(res.warnings),
                            config=cfg, timings=timings)


def shift_choices(T: int, period: int | None) -> np.ndarray:
    """Desfases admisibles para la nula circular: [T/5, 4T/5]; si se conoce el periodo
    estacional, solo múltiplos del periodo (así la nula conserva la estacionalidad común)."""
    ks = np.arange(T // 5, 4 * T // 5 + 1)
    if period and period > 1:
        ks_p = ks[ks % period == 0]
        if len(ks_p) >= 3:
            return ks_p
    return ks


def _placebo_shift(Xc: np.ndarray, des: EdgeDesign, r_obs: float, mode: str, K: int,
                   rng: np.random.Generator, env_c, tt: np.ndarray, period: int | None = None) -> float:
    """R40a. Series: desfase circular de la fuente en C (múltiplos del periodo estacional si se
    conoce). Tabular: permutación (dentro del entorno) del residuo de la fuente sobre Z."""
    s = des.x[0]
    if mode == "tabular":
        y, x, Z, _ = des.build(Xc)
        Q = _basis(Z)
        ry, rx = _resid(y, Q), _resid(x, Q)
        nrm = math.sqrt(float(ry @ ry))
        ge = np.asarray(env_c)[tt] if env_c is not None else None
        cnt = 0
        for _ in range(K):
            if ge is None:
                px = rng.permutation(rx)
            else:
                px = rx.copy()
                for e in np.unique(ge):
                    m = ge == e
                    px[m] = rng.permutation(rx[m])
            den = nrm * math.sqrt(float(px @ px))
            cnt += abs(float(ry @ px) / den if den > 0 else 0.0) >= abs(r_obs)
        return (1 + cnt) / (K + 1)
    T = Xc.shape[0]
    ks = shift_choices(T, period)
    cycles = bool(period and period > 1 and T // period >= 5)
    if cycles:
        # Nula estacional: se permutan CICLOS completos de la fuente (bloques de longitud
        # «period», alineados en fase). Conserva la estacionalidad común y la autocorrelación
        # dentro del ciclo; con pocos múltiplos del periodo, el desfase circular daría una nula
        # demasiado gruesa (p mínimo alcanzable alto). Se recorta C a un múltiplo del periodo.
        T = (T // period) * period
        Xc = Xc[:T]
        y0, x0, Z0, _ = des.build(Xc)
        r_obs = parcorr_test(y0, x0, Z0)[0]
        n_cyc = T // period
    uses_s = any(v == s for v, _ in des.z)
    if not uses_s:
        y, _, Z, _ = des.build(Xc)
        Q = _basis(Z)
        ry = _resid(y, Q)
        nrm = math.sqrt(float(ry @ ry))
    cnt = 0
    Xs = Xc.copy()
    for _ in range(K):
        if cycles:
            order = rng.permutation(n_cyc)
            Xs[:, s] = Xc[:, s].reshape(n_cyc, period)[order].ravel()
        else:
            Xs[:, s] = np.roll(Xc[:, s], int(rng.choice(ks)))
        if uses_s:
            yk, xk, Zk, _ = des.build(Xs)
            rk = parcorr_test(yk, xk, Zk)[0]
        else:
            _, xk, _, _ = des.build(Xs)
            rx = _resid(xk, Q)
            den = nrm * math.sqrt(float(rx @ rx))
            rk = float(ry @ rx) / den if den > 0 else 0.0
        cnt += abs(rk) >= abs(r_obs)
    return (1 + cnt) / (K + 1)


def _dml_confirm(y: np.ndarray, x: np.ndarray, Z: np.ndarray, seed: int) -> dict:
    """R46: DoubleML PLR (LassoCV, 5 folds) en C; efecto en unidades estandarizadas."""
    import doubleml as dml
    from sklearn.linear_model import LassoCV

    ys = (y - y.mean()) / y.std()
    xs = (x - x.mean()) / x.std()
    Zs = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1) if Z.size else np.ones((len(y), 1))
    obj = dml.DoubleMLData.from_arrays(Zs, ys, xs)
    m = dml.DoubleMLPLR(obj, LassoCV(cv=3), LassoCV(cv=3), n_folds=5)
    np.random.seed(seed)
    m.fit()
    ci = m.confint(level=0.95).to_numpy()[0]
    return {"confirm_p": float(m.pval[0]), "effect_confirm": float(m.coef[0]),
            "effect_ci_low": float(ci[0]), "effect_ci_high": float(ci[1])}


def _text(r, mode: str) -> str:
    """R45: texto de la hipótesis en español."""
    lag = f"(t−{int(r['lag'])})" if mode == "timeseries" else ""
    eff = r["effect_confirm"]
    eff_s = f"{eff:+.2f}" if pd.notna(eff) else "NaN"
    reasons = str(r["evidence_reasons"]).replace(";", ", ")
    adv = ["nivel ≠ probabilidad de causalidad"]
    fl = str(r["flags"])
    if "no_invariante" in fl:
        adv.append("mecanismo inestable entre entornos (no implica que sea falsa)")
    if "agregacion_temporal_posible" in fl:
        adv.append("posible agregación temporal: el rezago no es fiable")
    if "retroalimentacion_o_confusor" in fl:
        adv.append("el adelanto de la fuente también predice: retroalimentación o confusor lento")
    if "posible_confusor_local" in fl:
        adv.append("el diagnóstico local de LPCMCI no descarta un confusor (informativo, no resta "
                   "nivel; con muchas series no discrimina)")
    if "desacuerdo_mitades" in fl:
        adv.append("las dos mitades de D discrepan (posible cambio de régimen o poca potencia; "
                   "informativo, no resta nivel)")
    return (f"{r['source']}{lag} → {r['target']}: +1 d.t. en {r['source']} se asocia a {eff_s} d.t. "
            f"en {r['target']} en datos no usados para descubrirla. Nivel {int(r['evidence_level'])} "
            f"({r['evidence_label']}): {reasons}. Advertencias: {'; '.join(adv)}.")


def by_qvalues(p: np.ndarray) -> np.ndarray:
    """R38: q-valores de Benjamini–Yekutieli sobre TODAS las aristas candidatas (NaN se respeta)."""
    from statsmodels.stats.multitest import multipletests

    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_by")[1]
    return q


def replicated_mask(q: np.ndarray, sign_agree: np.ndarray, insufficient: np.ndarray,
                    q_level: float) -> np.ndarray:
    """Replicada ⇔ q_BY ≤ q_level ∧ mismo signo ∧ sin confirmación insuficiente."""
    q = np.asarray(q, dtype=float)
    return (~np.isnan(q)) & (np.nan_to_num(q, nan=2.0) <= q_level) & \
        np.asarray(sign_agree, dtype=bool) & ~np.asarray(insufficient, dtype=bool)


def _finalize(H: pd.DataFrame, q_level: float, mode: str, res) -> pd.DataFrame:
    """R38 (BY), R42 (niveles), R44 (rankings), R45 (texto)."""

    H["confirm_q"] = by_qvalues(H.confirm_p.to_numpy())
    rep = replicated_mask(H.confirm_q.to_numpy(), H.confirm_sign_agree.to_numpy(),
                          H["_insufficient"].to_numpy(), q_level)
    levels, labels, reasons = [], [], []
    for r, replicated in zip(H.to_dict("records"), rep):
        shift_ok = bool(pd.notna(r["placebo_shift_p"]) and r["placebo_shift_p"] <= 0.05)
        why = ["estable"]
        why.append(f"replicada(q={r['confirm_q']:.3g})" if replicated else
                   f"no_replicada(q={r['confirm_q']:.3g},signo={'ok' if r['confirm_sign_agree'] else 'distinto'})")
        why.append(f"placebo_desfase(p={r['placebo_shift_p']:.3g})" if shift_ok else
                   f"placebo_desfase_falla(p={r['placebo_shift_p']:.3g})")
        if mode == "timeseries":
            why.append("adelanto_falla" if r["placebo_lead_fail"] else "adelanto_ok")
        why.append(f"invarianza:{r['invariance_status']}")
        flags = [f for f in str(r["flags"]).split(";") if f]
        lvl, txt = evidence_level(stable=True, replicated=replicated, shift_ok=shift_ok,
                                  lead_fail=r["placebo_lead_fail"],
                                  invariance_status=r["invariance_status"],
                                  icp_parent=r["icp_parent"], flags=flags, reasons=why)
        levels.append(lvl); labels.append(LEVEL_LABELS[lvl]); reasons.append(txt)
    H["evidence_level"] = levels
    H["evidence_label"] = labels
    H["evidence_reasons"] = reasons
    H = H.assign(_abs=H.effect_confirm.abs().fillna(-1)).sort_values(
        ["evidence_level", "adjacency_freq", "_abs", "source", "target", "lag"],
        ascending=[False, False, False, True, True, True], kind="mergesort").reset_index(drop=True)
    H["rank_evidence"] = np.arange(1, len(H) + 1)
    H["rank_novelty"] = H["novelty"].rank(ascending=False, method="min") if H["novelty"].notna().any() \
        else np.nan
    H["hypothesis_text"] = [_text(r, mode) for r in H.to_dict("records")]
    for c in HYP_COLUMNS:
        if c not in H.columns:
            H[c] = np.nan
    return H[HYP_COLUMNS]

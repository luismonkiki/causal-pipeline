"""
API de alto nivel: ``discover(df) -> DiscoveryResult`` (R9–R20).

Las frecuencias de la tabla son ESTABILIDAD BAJO REMUESTREO (Meinshausen &
Bühlmann; Bagged-PCMCI+), no probabilidades de que la relación sea causal.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd

from .graph import CausalGraph
from .discovery import algorithms as algs_mod
from .discovery import diagnostics as diag
from .discovery.aggregate import (build_edge_table, compute_strength, consensus_graph,
                                  count_runs, sort_edges, SCHEMA_VERSION)
from .discovery.prior import PriorKnowledge
from .discovery.resampling import default_block_length, subsample_indices

logger = logging.getLogger("causal_pipeline.discovery")

__all__ = ["Budget", "discover", "DiscoveryResult", "DiscoveryError",
           "DEFAULT_TABULAR", "DEFAULT_TIMESERIES"]

DEFAULT_TABULAR = ("pc", "boss", "ges", "directlingam")
DEFAULT_TIMESERIES = ("pcmciplus", "varlingam")
LINGAM_ALGS = ("directlingam", "varlingam")
HEAVY_TABULAR = ("ges", "directlingam", "fci", "grasp")


class DiscoveryError(RuntimeError):
    """Todos los algoritmos fallaron, o ``strict=True`` y uno falló."""

    def __init__(self, msg: str, failures: dict[str, str] | None = None):
        super().__init__(msg)
        self.failures = dict(failures or {})


@dataclass
class Budget:
    """Presupuesto de complejidad (R18–R20)."""

    max_vars_full: int = 30
    pc_max_k: int | None = None
    tau_max_default: int = 3
    max_lag_param_ratio: float = 0.3
    varlingam_param_ratio: float = 0.3
    n_bootstrap_large: int = 20
    preselect_max_parents: int = 10
    time_limit_s: float | None = 600
    max_vars_discrete_permutation: int = 10  # extensión: BOSS/GRaSP con BDeu solo si p ≤ este valor


@dataclass
class DiscoveryResult:
    """Resultado de ``discover``. Ver el esquema de ``edges`` en la SPEC §1.3."""

    edges: pd.DataFrame
    consensus: CausalGraph
    per_algorithm: dict[str, CausalGraph]
    frequencies: dict[str, np.ndarray]
    diagnostics: dict[str, Any]
    warnings: list[str]
    failures: dict[str, str]
    config: dict[str, Any]
    timings: dict[str, float]
    mode: str
    variables: list[str]

    def score_matrix(self, kind: Literal["adjacency", "directed"] = "adjacency") -> np.ndarray:
        """Puntuaciones (p, p, L+1): estabilidad de adyacencia o estabilidad dirigida."""
        p, L = len(self.variables), self.consensus.max_lag + 1
        idx = {n: i for i, n in enumerate(self.variables)}
        S = np.zeros((p, p, L))
        for r in self.edges.itertuples(index=False):
            s, t, k = idx[r.source], idx[r.target], int(r.lag)
            if kind == "adjacency":
                S[s, t, k] = r.adjacency_freq
                if k == 0:
                    S[t, s, 0] = r.adjacency_freq
            elif kind == "directed":
                S[s, t, k] = r.directed_stability
                if k == 0:
                    S[t, s, 0] = r.adjacency_freq * (r.rev_freq if np.isfinite(r.rev_freq) else 0.0)
            else:
                raise ValueError(f"kind desconocido: {kind}")
        return S

    def to_csv(self, path) -> None:
        self.edges.to_csv(path, index=False)

    def to_json(self, path) -> None:
        payload = {
            "schema_version": self.edges.attrs.get("schema_version", SCHEMA_VERSION),
            "mode": self.mode, "variables": self.variables,
            "edges": json.loads(self.edges.to_json(orient="records")),
            "warnings": self.warnings, "failures": self.failures,
            "config": self.config, "diagnostics": self.diagnostics, "timings": self.timings,
        }
        Path(path).write_text(json.dumps(payload, indent=2, default=_json_default, ensure_ascii=False))


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


# ── Preparación de datos ────────────────────────────────

# Invariancia de escala PROBABILÍSTICA (no exacta): el z-score tiene error de coma flotante
# ~1e-15; redondear a 10 decimales hace que z(datos) y z(datos·c) coincidan salvo que algún
# valor caiga a <1e-15 de una frontera de la rejilla 1e-10 (0/200 configuraciones medidas).
STANDARDIZE_DECIMALS = 10


def _standardize(df: pd.DataFrame, decimals: int | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """z-score por columna redondeado a ``decimals`` (R11). Devuelve (datos, info)."""
    decimals = STANDARDIZE_DECIMALS if decimals is None else decimals
    X = df.astype(float)
    mu, sd = X.mean(), X.std(ddof=0)
    Z = ((X - mu) / sd).round(decimals)
    return Z, {"applied": True, "mean": mu.to_dict(), "std": sd.to_dict(), "round_decimals": decimals}


def _validate_params(n_bootstrap: int, alpha: float, min_stability: float,
                     report_min_freq: float, subsample_frac: float) -> None:
    """ValueError explícito para parámetros fuera de rango."""
    if int(n_bootstrap) != n_bootstrap or n_bootstrap < 0:
        raise ValueError(f"n_bootstrap debe ser un entero ≥ 0 (recibido {n_bootstrap})")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1) (recibido {alpha})")
    for name, v in (("min_stability", min_stability), ("report_min_freq", report_min_freq)):
        if not 0 <= v <= 1:
            raise ValueError(f"{name} debe estar en [0, 1] (recibido {v})")
    if not 0 < subsample_frac <= 1:
        raise ValueError(f"subsample_frac debe estar en (0, 1] (recibido {subsample_frac})")


def _drop_constant(df: pd.DataFrame, prior: PriorKnowledge, warns: list[str],
                   diagnostics: dict[str, Any], key: str, when: str
                   ) -> tuple[pd.DataFrame, PriorKnowledge]:
    """Elimina columnas constantes con aviso, ajusta el prior y exige p ≥ 2."""
    const = diag.constant_columns(df)
    diagnostics[key] = const
    if const:
        warns.append(f"Columnas constantes eliminadas{when}: {const}")
        df = df.drop(columns=const)
        prior = PriorKnowledge(
            forbidden=[e for e in prior.forbidden if not set(e) & set(const)],
            required=[e for e in prior.required if not set(e) & set(const)],
            tiers=[[v for v in t if v not in const] for t in prior.tiers],
            tiers_apply_to_lagged=prior.tiers_apply_to_lagged)
    if df.shape[1] < 2:
        raise ValueError(f"Se necesitan al menos 2 variables no constantes{when}")
    return df, prior

def _is_discrete(df: pd.DataFrame, max_levels: int = 10) -> bool:
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or s.dtype == bool \
                or pd.api.types.is_string_dtype(s):
            continue
        if pd.api.types.is_integer_dtype(s) and s.nunique() <= max_levels:
            continue
        return False
    return True


def _detect_mode(data: pd.DataFrame, mode: str) -> str:
    if mode == "auto":
        return "timeseries" if isinstance(data.index, (pd.DatetimeIndex, pd.PeriodIndex)) else "tabular"
    if mode not in ("tabular", "timeseries"):
        raise ValueError(f"mode desconocido: {mode}")
    return mode


def _preselect(X: np.ndarray, tau_max: int, max_parents: int) -> dict[int, set[tuple[int, int]]]:
    """R19: candidatos rezagados por variable con LassoLarsIC sobre el diseño rezagado."""
    from sklearn.linear_model import LassoLarsIC

    Y, L = diag.lagged_design(X, tau_max)
    p = X.shape[1]
    cands: dict[int, set[tuple[int, int]]] = {}
    for j in range(p):
        model = LassoLarsIC(criterion="bic").fit(L, Y[:, j])
        coef = np.abs(model.coef_)
        order = [c for c in np.argsort(-coef) if coef[c] > 0][:max_parents]
        cands[j] = {(int(c % p), -int(c // p + 1)) for c in order}
    return cands


# ── discover ─────────────────────────────────────────────

def discover(
    data: pd.DataFrame,
    mode: Literal["auto", "tabular", "timeseries"] = "auto",
    algorithms: Sequence[str] | None = None,
    prior: PriorKnowledge | None = None,
    standardize: bool = True,
    transform: Literal["none", "diff", "auto"] = "none",
    alpha: float = 0.01,
    tau_max: int | None = None,
    n_bootstrap: int = 50,
    subsample_frac: float = 0.5,
    block_length: int | None = None,
    min_stability: float = 0.5,
    report_min_freq: float = 0.05,
    lingam_threshold: float = 0.05,
    budget: Budget | None = None,
    edge_scorers: Sequence[Callable[[pd.DataFrame], pd.Series]] | None = None,
    seed: int = 0,
    n_jobs: int = 1,
    strict: bool = False,
    fdr: bool = False,
) -> DiscoveryResult:
    """
    Descubrimiento causal por ensamble con remuestreo.

    Devuelve la tabla de aristas con su estabilidad bajo remuestreo
    (``adjacency_freq``), el grafo de consenso, los grafos por algoritmo,
    diagnósticos, avisos y fallos. ``n_jobs`` se registra pero la ejecución
    es secuencial en esta versión.
    """
    t_start = time.perf_counter()
    budget = budget or Budget()
    prior = prior or PriorKnowledge()
    warns: list[str] = []
    failures: dict[str, str] = {}
    timings: dict[str, float] = {}
    diagnostics: dict[str, Any] = {}

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    mode = _detect_mode(data, mode)
    _validate_params(n_bootstrap, alpha, min_stability, report_min_freq, subsample_frac)
    df = data.copy()
    str_cols = [str(c) for c in df.columns]
    dup = sorted({c for c in str_cols if str_cols.count(c) > 1})
    if dup:
        raise ValueError(f"Nombres de columna duplicados tras convertir a texto: {dup}")
    df.columns = str_cols
    prior.validate(df.columns)

    # 1. Validación
    discrete = mode == "tabular" and _is_discrete(df)
    if discrete:
        df = df.apply(lambda s: pd.Series(pd.Categorical(s).codes, index=s.index).replace(-1, np.nan))
    else:
        bad = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        if bad:
            raise ValueError(f"Columnas no numéricas: {bad}")
    if not discrete:
        inf_cols = [c for c in df.columns if np.isinf(df[c].to_numpy(dtype=float)).any()]
        if inf_cols:
            warns.append(f"Valores infinitos en {inf_cols}: se tratan como NaN")
            df[inf_cols] = df[inf_cols].replace([np.inf, -np.inf], np.nan)
    n0 = len(df)
    df = df.dropna()
    if len(df) < n0:
        warns.append(f"Se eliminaron {n0 - len(df)} filas con NaN (dropna)")
    df, prior = _drop_constant(df, prior, warns, diagnostics, "constant", "")
    names = list(df.columns)
    p = len(names)

    # 2. Algoritmos solicitados
    requested = list(algorithms) if algorithms is not None else \
        list(DEFAULT_TABULAR if mode == "tabular" else DEFAULT_TIMESERIES)
    for a in requested:
        if a not in algs_mod.ALL_ALGORITHMS:
            raise ValueError(f"Algoritmo desconocido: {a!r}. Válidos: {algs_mod.ALL_ALGORITHMS}")
        allowed = algs_mod.TABULAR_ALGORITHMS if mode == "tabular" else algs_mod.TIMESERIES_ALGORITHMS
        if a not in allowed:
            raise ValueError(f"El algoritmo {a!r} no está disponible en modo {mode}")

    # 3. Series: estacionariedad, transformación y rezagos
    unit_root_left: list[str] = []
    eff_tau = 0
    if mode == "timeseries":
        st = diag.stationarity(df)
        diagnostics["stationarity"] = st
        for c, err in st["errors"].items():
            warns.append(f"ADF no computable para {c}: {err}")
        for c in st["unit_root"]:
            warns.append(f"Posible raíz unitaria en {c} (ADF p={st['adf_pvalues'][c]:.3f}); "
                         "considere transform='diff'")
        if transform == "diff":
            df = df.diff().dropna()
        elif transform == "auto" and st["unit_root"]:
            for c in st["unit_root"]:
                df[c] = df[c].diff()
            df = df.dropna()
        elif transform not in ("none", "diff", "auto"):
            raise ValueError(f"transform desconocido: {transform}")
        if transform == "none":
            unit_root_left = list(st["unit_root"])
        else:  # una serie puede quedar constante tras diferenciar (p. ej. tendencia lineal)
            df, prior = _drop_constant(df, prior, warns, diagnostics, "constant_after_transform",
                                       f" tras transform='{transform}'")
            names = list(df.columns)
            p = len(names)
        T = len(df)
        tau0 = eff_tau = budget.tau_max_default if tau_max is None else int(tau_max)
        if eff_tau < 1:
            raise ValueError("tau_max debe ser ≥ 1 en series")
        while p * eff_tau > budget.max_lag_param_ratio * T and eff_tau > 1:
            eff_tau -= 1
        if eff_tau < tau0:
            warns.append(f"tau_max reducido de {tau0} a {eff_tau} por presupuesto "
                         f"(regla p·tau_max ≤ {budget.max_lag_param_ratio}·T, p={p}, T={T})")
    elif transform != "none":
        warns.append("transform solo aplica a series; se ignora en modo tabular")

    # 4. Estandarización
    std_info: dict[str, Any] = {"applied": False}
    Xdf = df.astype(float)
    if standardize and not discrete:
        # Redondeo: evita que el ruido de coma flotante (~1e-15) haga que BOSS/GES rompan
        # empates de forma distinta tras reescalar (R11; invariancia probabilística).
        Xdf, std_info = _standardize(Xdf)
    X = Xdf.to_numpy(dtype=float) if not discrete else df.to_numpy(dtype=int)
    n = X.shape[0]

    # 5. Diagnósticos de fidelidad y gaussianidad
    deterministic: dict[str, float] = {}
    if not discrete:
        deterministic = diag.deterministic_variables(X, names)
        diagnostics["deterministic"] = deterministic
        if deterministic:
            warns.append("Dependencia determinista (R² > 0.999; viola fidelidad): " +
                         ", ".join(f"{v} (R²={r2:.5f})" for v, r2 in deterministic.items()))
        g_info = diag.gaussianity(X, names, tau_max=eff_tau)
        diagnostics["gaussianity"] = g_info
    else:
        g_info = {"is_gaussian": False}

    # 6. Presupuesto y compuertas
    eff_boot = int(n_bootstrap)
    pc_max_k = budget.pc_max_k
    candidates = None
    to_run: list[str] = []
    for a in requested:
        if a in LINGAM_ALGS and discrete:
            failures[a] = "omitido: datos discretos"
            continue
        if mode == "tabular" and p > budget.max_vars_full and a in HEAVY_TABULAR:
            failures[a] = f"omitido: presupuesto (p={p} > max_vars_full={budget.max_vars_full})"
            continue
        if discrete and a in ("boss", "grasp") and p > budget.max_vars_discrete_permutation:
            failures[a] = (f"omitido: presupuesto (BDeu en {a} con p={p} > "
                           f"max_vars_discrete_permutation={budget.max_vars_discrete_permutation})")
            continue
        if a == "varlingam" and p * (eff_tau + 1) > budget.varlingam_param_ratio * n:
            failures[a] = (f"omitido: presupuesto (p·lags > ratio·T): p·(lags+1)={p * (eff_tau + 1)} > "
                           f"{budget.varlingam_param_ratio}·T={budget.varlingam_param_ratio * n:.0f}")
            continue
        if a in LINGAM_ALGS and g_info.get("is_gaussian"):
            failures[a] = (f"omitido: residuos gaussianos (JB p>0.05 en "
                           f"{100 * g_info['frac_gaussian']:.0f}% de las variables)")
            continue
        to_run.append(a)
    if p > budget.max_vars_full:
        if pc_max_k is None:
            pc_max_k = 3
        if eff_boot > budget.n_bootstrap_large:
            warns.append(f"n_bootstrap reducido a {budget.n_bootstrap_large} por presupuesto (p={p})")
            eff_boot = budget.n_bootstrap_large
        if mode == "timeseries" and "pcmciplus" in to_run:
            candidates = _preselect(X, eff_tau, budget.preselect_max_parents)
            warns.append(f"Preselección LassoLarsIC de padres rezagados (máx. "
                         f"{budget.preselect_max_parents}) para PCMCI+ (p={p})")
    for a, msg in failures.items():
        logger.warning("%s: %s", a, msg)

    bl = block_length if block_length is not None else default_block_length(n, eff_tau)
    ctx = algs_mod.AlgoContext(alpha=alpha, tau_max=eff_tau, prior=prior, pc_max_k=pc_max_k,
                               lingam_threshold=lingam_threshold, seed=seed, discrete=discrete,
                               fdr=fdr, link_candidates=candidates)
    max_lag = eff_tau if mode == "timeseries" else 0

    # 7. Ejecución + remuestreo
    per_alg: dict[str, CausalGraph] = {}
    runs: dict[str, list[CausalGraph]] = {}
    n_boot_eff: dict[str, int] = {}
    subs = subsample_indices(n, eff_boot, subsample_frac, seed) if mode == "tabular" and eff_boot > 0 else []
    for a in to_run:
        t0 = time.perf_counter()
        try:
            full = algs_mod.get_runner(a)(X, names, ctx)
            t_full = time.perf_counter() - t0
            per_alg[a] = full
            nb = eff_boot
            lim = budget.time_limit_s
            if lim is not None and t_full > lim:
                per_alg.pop(a)
                raise TimeoutError(f"omitido: tope de tiempo (corrida completa {t_full:.3f}s > "
                                   f"time_limit_s={lim})")
            if lim is not None and nb > 0 and t_full * nb > lim:
                nb = min(nb, max(5, int(math.floor(lim / max(t_full, 1e-9)))))
                warns.append(f"{a}: réplicas reducidas a {nb} por tope de tiempo ({lim}s)")
            if nb == 0:
                graphs = [full]
            elif mode == "tabular":
                graphs = [algs_mod.get_runner(a)(X[idx], names, ctx) for idx in subs[:nb]]
            else:
                graphs = algs_mod.get_bootstrapper(a)(X, names, ctx, nb, bl)
            runs[a] = graphs
            n_boot_eff[a] = nb
        except Exception as exc:  # se anota SIEMPRE
            msg = str(exc) if isinstance(exc, TimeoutError) else f"{type(exc).__name__}: {exc}"
            failures[a] = msg
            per_alg.pop(a, None)
            logger.warning("Algoritmo %s falló: %s", a, msg)
            if strict:
                raise DiscoveryError(f"{a} falló: {msg}", failures) from exc
        timings[a] = time.perf_counter() - t0

    if not runs:
        raise DiscoveryError(f"Todos los algoritmos fallaron u omitidos: {failures}", failures)

    # 8. Agregación, prior, fuerza
    counts = {a: count_runs(g, names, max_lag) for a, g in runs.items()}
    edges, prior_warns = build_edge_table(counts, names, max_lag, prior, min_stability, report_min_freq)
    warns.extend(prior_warns)
    if not discrete:
        edges = compute_strength(edges, X, names, max_lag)
    if "pcmciplus" in per_alg and len(edges):
        pm = per_alg["pcmciplus"].meta.get("p_matrix")
        idx = {v: i for i, v in enumerate(names)}
        pv = []
        for r in edges.itertuples(index=False):
            ok = getattr(r, "freq_pcmciplus", 0) > 0 and pm is not None
            pv.append(float(pm[idx[r.source], idx[r.target], int(r.lag)]) if ok else np.nan)
        edges["p_value"] = pv
    flags = []
    for r in edges.itertuples(index=False):
        f = [x for x in str(r.flags).split(";") if x]
        if r.source in deterministic or r.target in deterministic:
            f.append("deterministic")
        if r.source in unit_root_left:
            f.append("unit_root_source")
        flags.append(";".join(f))
    edges["flags"] = flags
    for scorer in edge_scorers or []:
        s = scorer(edges)
        if not isinstance(s, pd.Series) or s.name is None:
            raise ValueError("Cada edge_scorer debe devolver una pd.Series con nombre")
        edges[s.name] = s.reindex(edges.index)
    edges = sort_edges(edges)
    edges.attrs["schema_version"] = SCHEMA_VERSION
    consensus = consensus_graph(edges, names, max_lag)

    freqs = {a: c.freq for a, c in counts.items()}
    timings["total"] = time.perf_counter() - t_start
    config = {
        "mode": mode, "discrete": discrete, "algorithms": requested, "algorithms_run": list(runs),
        "alpha": alpha, "tau_max": eff_tau if mode == "timeseries" else 0,
        "n_bootstrap": eff_boot, "n_bootstrap_effective": n_boot_eff,
        "subsample_frac": subsample_frac, "block_length": bl if mode == "timeseries" else None,
        "min_stability": min_stability, "report_min_freq": report_min_freq,
        "lingam_threshold": lingam_threshold, "standardize": std_info, "transform": transform,
        "pc_max_k": pc_max_k, "pc_uc_rule": algs_mod.PC_UC_RULE, "fdr": fdr,
        "preselection": candidates is not None, "seed": seed, "n_jobs": n_jobs,
        "strict": strict, "prior": prior.to_dict(), "budget": asdict(budget), "n_obs": n,
    }
    return DiscoveryResult(edges=edges, consensus=consensus, per_algorithm=per_alg,
                           frequencies=freqs, diagnostics=diagnostics, warnings=warns,
                           failures=failures, config=config, timings=timings, mode=mode,
                           variables=names)

"""
Nivel B del banco: datasets embebidos que cargan sin red externa (R32).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .. import discover
from ..discovery.algorithms import AlgoContext, run_directlingam, run_pc
from ..evaluation import baselines as bl
from ..evaluation.metrics import auprc, evaluate
from . import datasets
from .level_a import CaseResult

logger = logging.getLogger("causal_pipeline.benchmarks")


def _cr(case, metric, value, thr, comp, **kw) -> CaseResult:
    ops = {">=": np.greater_equal, "<=": np.less_equal, "==": np.equal, ">": np.greater}
    passed = bool(ops[comp](value, thr)) if np.isfinite(value) else False
    return CaseResult("B", case, metric, float(value), float(thr), comp, passed, **kw)


def _expected_random_f1(k_est: int, m_true: int, n_pairs: int) -> float:
    """F1 esperado de un esqueleto aleatorio con k_est aristas (TP esperado = k·m/N)."""
    if k_est + m_true == 0:
        return float("nan")
    return 2 * (k_est * m_true / n_pairs) / (k_est + m_true)


N_SACHS_OBS = 853


def case_B1(n_seeds=1):
    X, truth17, truth18 = datasets.load_sachs()
    r = discover(X, n_bootstrap=20, seed=0)
    m = evaluate(r, truth17)
    m18 = evaluate(r, truth18)
    tp = m["skeleton_recall"] * m["n_true_edges"]
    shd_skel = (m["n_est_edges"] - tp) + (m["n_true_edges"] - tp)
    p = X.shape[1]
    rnd = _expected_random_f1(m["n_est_edges"], m["n_true_edges"], p * (p - 1) // 2)
    per_alg = {a: len(g) for a, g in r.per_algorithm.items()}
    e = r.edges
    t_pairs = {frozenset((x.source, x.target)) for x in truth17.edges()}
    diag = []
    for thr in (0.7, 0.8):
        est = {frozenset((a, b)) for a, b, f in zip(e.source, e.target, e.adjacency_freq) if f >= thr}
        diag.append(f"min_stability={thr}: {len(est)} aristas, SHD esqueleto={len(est ^ t_pairs)}")
    note = (f"F1 vs cdt(18)={m18['skeleton_f1']:.2f}; aristas consenso={m['n_est_edges']} "
            f"(precisión {m['skeleton_precision']:.2f}, recall {m['skeleton_recall']:.2f}); "
            f"aristas por algoritmo (datos completos)={per_alg}; diagnóstico (no cambia el estado): "
            f"{'; '.join(diag)}; n=7466 agrupa condiciones intervencionales (mezcla no iid), con n "
            f"grande todos los métodos dan grafos densos; orientación no exigida; fallos={r.failures}")
    # Protocolo comparable con el SHD publicado (11–26): 853 filas observacionales (REV1-5).
    # Se asume, como en lit/03 §1.2, que las primeras 853 filas son la condición CD3/CD28.
    r853 = discover(X.iloc[:N_SACHS_OBS], n_bootstrap=20, seed=0)
    m853 = evaluate(r853, truth17)
    tp853 = m853["skeleton_recall"] * m853["n_true_edges"]
    shd853 = (m853["n_est_edges"] - tp853) + (m853["n_true_edges"] - tp853)
    note853 = (f"853 filas observacionales, discover por defecto (n_bootstrap=20): "
               f"{m853['n_est_edges']} aristas, F1={m853['skeleton_f1']:.2f}; fallos={r853.failures}")
    recal = ("criterio recalibrado (REV1-5): en los datos agrupados el SHD ≤ 20 es informativo; "
             "el SHD P0 se mide sobre las 853 filas observacionales; no se cambió ningún valor por defecto")
    return [_cr("B1", "skeleton_f1_vs_bnlearn17", m["skeleton_f1"], 0.45, ">=", notes=note),
            _cr("B1", "obs853_skeleton_shd", shd853, 20, "<=", notes=note853),
            _cr("B1", "pooled7466_skeleton_shd", shd_skel, 20, "<=", p0=False,
                notes=recal + "; " + note),
            _cr("B1", "skeleton_f1_minus_random", m["skeleton_f1"] - rnd, 0.0, ">",
                rojo=not (m["skeleton_f1"] > rnd), baseline_best="aleatorio igual densidad",
                baseline_value=rnd, notes=note)]


def case_B2(n_seeds=1):
    pairs = datasets.load_tuebingen()
    rng = np.random.default_rng(0)
    correct, always_ab, n = 0, 0, 0
    for sid, A, B, lab in pairs:
        swap = rng.random() < 0.5
        first, second = (B, A) if swap else (A, B)
        truth_first_causes = (lab == 1) != swap  # ¿la 1.ª columna es la causa?
        Z = np.c_[first, second]
        sd = Z.std(0)
        if np.any(sd == 0):
            continue
        Z = (Z - Z.mean(0)) / sd
        try:
            g = run_directlingam(Z, ["a", "b"], AlgoContext(seed=0))
        except Exception as exc:  # anotado, no silencioso
            logger.warning("Tübingen %s: DirectLiNGAM falló: %s", sid, exc)
            continue
        pred_first_causes = g.meta["causal_order"][0] == "a"
        correct += pred_first_causes == truth_first_causes
        always_ab += truth_first_causes
        n += 1
    acc, base = correct / n, always_ab / n
    note = f"pares evaluados={n}; exactitud no ponderada (sin pesos de pairmeta); meta P2 ≥0.58"
    return [_cr("B2", "accuracy_directlingam", acc, 0.5, ">=", notes=note,
                baseline_best="siempre A→B (orden barajado)", baseline_value=base),
            _cr("B2", "abs(always_AtoB - 0.5)", abs(base - 0.5), 0.1, "<=", notes="verifica el barajado"),
            _cr("B2", "accuracy_minus_always_AtoB", acc - base, 0.0, ">", p0=False,
                rojo=not (acc > base), baseline_best="siempre A→B (orden barajado)", baseline_value=base,
                notes="fila informativa: ROJO si la regla trivial iguala o supera a DirectLiNGAM")]


def _pc_alone_f1(df: pd.DataFrame, truth, discrete: bool) -> float:
    from ..api import _is_discrete
    X = df.apply(lambda s: pd.Categorical(s).codes).to_numpy() if discrete else \
        ((df - df.mean()) / df.std(ddof=0)).to_numpy()
    g = run_pc(X, list(df.columns), AlgoContext(alpha=0.01, discrete=discrete,
                                                pc_max_k=3 if df.shape[1] > 30 else None))
    return evaluate(g, truth)["skeleton_f1"]


def _bn_case(case, name, n, discrete, p0):
    df, truth = datasets.load_bnlearn(name, n, seed=0)
    r = discover(df, n_bootstrap=10, seed=0)
    m = evaluate(r, truth)
    pc_f1 = _pc_alone_f1(df, truth, discrete)
    note = (f"{name} n={n}; F1 PC solo={pc_f1:.3f}; consenso: precisión {m['skeleton_precision']:.2f}, "
            f"recall {m['skeleton_recall']:.2f}, {m['n_est_edges']} aristas vs {m['n_true_edges']} verdaderas; "
            f"n_bootstrap efectivo={r.config['n_bootstrap_effective']}; fallos={r.failures}")
    if m["skeleton_f1"] < pc_f1 - 0.05:
        full = {a: (len(g), round(evaluate(g, truth)["skeleton_recall"], 2)) for a, g in r.per_algorithm.items()}
        stable = {a: int((r.edges[f"freq_{a}"] >= 0.5).sum()) for a in r.per_algorithm}
        note += (f"; DIAGNÓSTICO: (aristas, recall) por algoritmo con datos completos={full}; aristas con "
                 f"f_a≥0.5 en submuestras={stable}. El consenso promedia f_a entre algoritmos: si uno "
                 "recupera pocas aristas (p. ej. BOSS-BIC) la media cae bajo min_stability, y el "
                 "submuestreo al 50 % reduce además la potencia de PC con efectos débiles (pérdida de "
                 "recall; la precisión se mantiene)")
    rows = [_cr(case, f"{name}_n{n}_skeleton_f1_minus_pc", m["skeleton_f1"] - (pc_f1 - 0.05), 0.0, ">=",
                p0=p0, notes=note + f"; F1 consenso={m['skeleton_f1']:.3f}")]
    if not discrete:
        Xs = df.to_numpy()
        b = auprc(bl.baseline_r2_sort(Xs), truth, "adjacency")
        vs, r2s = bl.var_sortability(Xs, truth), bl.r2_sortability(Xs, truth)
        rows.append(_cr(case, f"{name}_n{n}_auprc_adjacency", m["auprc_adjacency"], b, ">", p0=p0,
                        rojo=not (m["auprc_adjacency"] > b), baseline_best="r2_sort_regress",
                        baseline_value=b, notes=f"var_sort={vs:.2f}; r2_sort={r2s:.2f}"))
    return rows


def case_B3(n_seeds=1):
    rows = []
    for name in ("asia", "child", "alarm"):
        try:
            rows += _bn_case("B3", name, 5000, True, p0=(name == "asia"))
        except Exception as exc:
            rows.append(CaseResult("B", "B3", f"{name}_error", float("nan"), float("nan"), "", False,
                                   p0=(name == "asia"), notes=f"ERROR {type(exc).__name__}: {exc}"))
    return rows


def case_B4(n_seeds=1):
    rows = []
    for name in ("ecoli70", "magic-niab"):
        for n in (500, 1000):
            try:
                rows += _bn_case("B4", name, n, False, p0=False)
            except Exception as exc:
                rows.append(CaseResult("B", "B4", f"{name}_n{n}_error", float("nan"), float("nan"), "",
                                       False, p0=False, notes=f"ERROR {type(exc).__name__}: {exc}"))
    return rows


def case_B5(n_seeds=1):
    df = datasets.load_macrodata_identity()
    r = discover(df, mode="timeseries", n_bootstrap=20, seed=0)
    named = any("determin" in w.lower() and ("infl" in w or "cpi_infl" in w) for w in r.warnings)
    c = r.edges[r.edges.in_consensus & (r.edges.lag == 0)]
    adj = any({s, t} == {"infl", "cpi_infl"} for s, t in zip(c.source, c.target))
    note = f"tau_max={r.config['tau_max']}; fallos={r.failures}"
    return [_cr("B5", "deterministic_warning_names_infl", float(named), 1, "==", notes=note),
            _cr("B5", "infl_cpi_infl_adjacent_in_consensus", float(adj), 1, "==", notes=note)]


CASES = {f"B{k}": globals()[f"case_B{k}"] for k in range(1, 6)}
DEFAULT_SEEDS: dict[str, int] = {}

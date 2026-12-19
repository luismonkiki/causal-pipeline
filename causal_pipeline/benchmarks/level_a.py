"""
Nivel A del banco: casos sintéticos con verdad exacta (R31).

Cada ``case_A<k>(n_seeds)`` devuelve una lista de ``CaseResult``. Condiciones
comunes: ``n_bootstrap=10``, datos estandarizados por ``discover``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .. import discover
from ..discovery import adapters
from ..discovery.prior import PriorKnowledge
from ..evaluation import baselines as bl
from ..evaluation.metrics import auprc, evaluate
from ..graph import CausalGraph, Edge

N_BOOT = 10


@dataclass
class CaseResult:
    """Una fila de criterio del banco."""

    level: str
    case: str
    metric: str
    value: float
    threshold: float
    comparator: str            # ">=", "<=", "==", ">"
    passed: bool
    seeds: int = 1
    rojo: bool = False         # una línea base trivial supera al pipeline
    baseline_best: str = ""
    baseline_value: float = float("nan")
    notes: str = ""
    p0: bool = True
    runtime_s: float = 0.0
    skip: bool = False
    extra: dict = field(default_factory=dict)
    status_override: str = ""   # p. ej. «NO_EVALUABLE» (H10′): bloquea --strict si es P0

    @property
    def status(self) -> str:
        if self.status_override:
            return self.status_override
        if self.skip:
            return "SKIP"
        if self.rojo:
            return "ROJO"
        return "PASS" if self.passed else "FAIL"


def _cr(case, metric, value, thr, comp, seeds, **kw) -> CaseResult:
    ops = {">=": np.greater_equal, "<=": np.less_equal, "==": np.equal, ">": np.greater}
    passed = bool(ops[comp](value, thr)) if np.isfinite(value) else False
    return CaseResult("A", case, metric, float(value), float(thr), comp, passed, seeds, **kw)


def _cons(r) -> pd.DataFrame:
    return r.edges[r.edges.in_consensus]


def _pairs(df: pd.DataFrame) -> set[frozenset]:
    return {frozenset((s, t)) for s, t, k in zip(df.source, df.target, df.lag) if k == 0}


def _quiet(fn: Callable, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# ── Generadores ─────────────────────────────────────────

def _chain(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n); y = 0.8 * x + rng.standard_normal(n); z = 0.8 * y + rng.standard_normal(n)
    return pd.DataFrame({"X": x, "Y": y, "Z": z})


def _er_linear(p, n, seed, w_low=0.5, w_high=2.0, noise="gaussian"):
    """ER con 1 arista/nodo esperada, pesos ±U(w_low, w_high). Verdad canónica."""
    from ..simulation.dgp import _random_dag_adjacency, _topological_order
    rng = np.random.default_rng(seed)
    A = _random_dag_adjacency(p, 2.0, rng)  # fila = hijo
    W = A * rng.uniform(w_low, w_high, A.shape) * rng.choice([-1, 1], A.shape)
    X = np.zeros((n, p))
    E = rng.standard_normal((n, p)) if noise == "gaussian" else \
        rng.laplace(scale=1 / np.sqrt(2), size=(n, p))
    for node in _topological_order(A):
        X[:, node] = X @ W[node] + E[:, node]
    names = [f"X{i}" for i in range(p)]
    return pd.DataFrame(X, columns=names), CausalGraph.from_amat(A, names, convention="row_is_child")


def _var2(T, seed):
    """VAR(2) p=5 con autocorrelación 0.7 y 3 aristas cruzadas rezagadas (tigramite)."""
    from tigramite.toymodels import structural_causal_processes as toys
    lin = lambda x: x  # noqa: E731
    links = {0: [((0, -1), 0.7, lin)],
             1: [((1, -1), 0.7, lin), ((0, -1), 0.4, lin)],
             2: [((2, -1), 0.7, lin), ((1, -2), 0.4, lin)],
             3: [((3, -1), 0.7, lin)],
             4: [((4, -1), 0.7, lin), ((3, -1), -0.4, lin)]}
    data, _ = toys.structural_causal_process(links, T=T, seed=seed)
    names = [f"V{i}" for i in range(5)]
    truth = adapters.from_tigramite(toys.links_to_graph(links, tau_max=2), names)
    return pd.DataFrame(data, columns=names), truth


# ── Casos ───────────────────────────────────────────────

def case_A1(n_seeds=5):
    ok = 0
    for s in range(n_seeds):
        r = discover(_chain(2000, s), n_bootstrap=N_BOOT, seed=s)
        ok += _pairs(_cons(r)) == {frozenset("XY"), frozenset("YZ")}
    return [_cr("A1", "seeds_skeleton_exact", ok, int(np.ceil(0.8 * n_seeds)), ">=", n_seeds)]


def case_A2(n_seeds=5):
    ok = 0
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        x, y = rng.standard_normal((2, 2000)); z = 0.8 * x + 0.8 * y + rng.standard_normal(2000)
        e = discover(pd.DataFrame({"X": x, "Y": y, "Z": z}), n_bootstrap=N_BOOT, seed=s).edges
        good = all(((e.source == a) & (e.target == "Z") & (e.edge_type == "-->") & (e.dir_freq >= 0.5)).any()
                   for a in ("X", "Y"))
        ok += good
    return [_cr("A2", "seeds_collider_oriented", ok, int(np.ceil(0.8 * n_seeds)), ">=", n_seeds)]


def case_A3(n_seeds=5):
    fci_bidir = 0; bad = 0
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        n = 3000
        w1, w2, L = rng.standard_normal((3, n))
        x = 0.8 * w1 + 0.8 * L + rng.standard_normal(n)
        y = 0.8 * w2 + 0.8 * L + rng.standard_normal(n)
        df = pd.DataFrame({"W1": w1, "W2": w2, "X": x, "Y": y})
        r = discover(df, algorithms=["pc", "boss", "ges", "directlingam", "fci"], n_bootstrap=N_BOOT, seed=s)
        e = r.per_algorithm.get("fci")
        fci_bidir += bool(e is not None and e.edge("X", "Y") is not None and e.edge("X", "Y").edge_type == "<->")
        c = _cons(r)
        xy = ((c.source == "X") & (c.target == "Y")) | ((c.source == "Y") & (c.target == "X"))
        bad += bool((xy & (c.edge_type == "-->") & (c.directed_stability >= 0.8)).any())
    thr = int(np.ceil(0.8 * n_seeds))
    return [_cr("A3", "seeds_fci_bidirected", fci_bidir, thr, ">=", n_seeds),
            _cr("A3", "seeds_false_directed_XY", bad, 0, "==", n_seeds)]


def case_A4(n_seeds=10):
    lap_ok = 0; gate = 0
    for s in range(n_seeds):
        rng = np.random.default_rng(100 + s)
        for noise in ("laplace", "gaussian"):
            f = (lambda m: rng.laplace(scale=1 / np.sqrt(2), size=m)) if noise == "laplace" else rng.standard_normal
            x = f(1000); y = 0.8 * x + f(1000)
            cols = ["X", "Y"] if rng.random() < 0.5 else ["Y", "X"]  # orden de columnas aleatorio
            df = pd.DataFrame({"X": x, "Y": y})[cols]
            r = discover(df, algorithms=["pc", "directlingam"], n_bootstrap=0, seed=s)
            if noise == "laplace":
                g = r.per_algorithm.get("directlingam")
                lap_ok += bool(g is not None and g.edge("X", "Y") is not None and g.edge("X", "Y").source == "X")
            else:
                gate += "directlingam" in r.failures and "gaussian" in r.failures["directlingam"]
    return [_cr("A4", "laplace_direction_correct", lap_ok, int(np.ceil(0.9 * n_seeds)), ">=", n_seeds),
            _cr("A4", "gaussian_lingam_gated", gate, int(np.ceil(0.8 * n_seeds)), ">=", n_seeds)]


_A5_CACHE: dict[int, tuple] = {}


def _a5_run(s):
    if s not in _A5_CACHE:
        df, truth = _er_linear(10, 1000, s)
        r = discover(df, n_bootstrap=N_BOOT, seed=s)
        _A5_CACHE[s] = (df, truth, r)
    return _A5_CACHE[s]


def case_A5(n_seeds=5):
    f1s, wins = [], 0
    vs, r2s, base_vals = [], [], []
    for s in range(n_seeds):
        df, truth, r = _a5_run(s)
        m = evaluate(r, truth)
        f1s.append(m["skeleton_f1"])
        b = auprc(bl.baseline_r2_sort(df.to_numpy()), truth, "adjacency")
        base_vals.append(b)
        wins += m["auprc_adjacency"] > b
        vs.append(bl.var_sortability(df.to_numpy(), truth)); r2s.append(bl.r2_sortability(df.to_numpy(), truth))
    note = f"var_sortability={np.mean(vs):.2f}; r2_sortability={np.mean(r2s):.2f}"
    thr = int(np.ceil(0.8 * n_seeds))
    return [_cr("A5", "skeleton_f1_mean", np.mean(f1s), 0.85, ">=", n_seeds, notes=note),
            _cr("A5", "skeleton_f1_min", np.min(f1s), 0.75, ">=", n_seeds, notes=note),
            _cr("A5", "seeds_auprc_beats_r2sort", wins, thr, ">=", n_seeds, rojo=wins < thr,
                baseline_best="r2_sort_regress", baseline_value=float(np.mean(base_vals)), notes=note)]


def case_A6(n_seeds=5):
    same = 0
    for s in range(n_seeds):
        df, truth, r = _a5_run(s)
        rng = np.random.default_rng(1000 + s)
        scaled = df * (10 ** rng.uniform(-2, 2, df.shape[1]))
        r2 = discover(scaled, n_bootstrap=N_BOOT, seed=s)
        a = r.edges.drop(columns=["strength", "p_value"]).reset_index(drop=True)
        b = r2.edges.drop(columns=["strength", "p_value"]).reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(a, b)
            same += 1
        except AssertionError:
            pass
    return [_cr("A6", "seeds_edges_identical", same, n_seeds, "==", n_seeds)]


def case_A6b(n_seeds=5):
    """A6 con ruido Laplace: corren también DirectLiNGAM y BOSS (REV1-1/REV1-10)."""
    same, lingam_ran = 0, 0
    for s in range(n_seeds):
        df, _ = _er_linear(10, 1000, s, noise="laplace")
        rng = np.random.default_rng(1000 + s)
        scaled = df * (10 ** rng.uniform(-2, 2, df.shape[1]))
        r = discover(df, n_bootstrap=N_BOOT, seed=s)
        r2 = discover(scaled, n_bootstrap=N_BOOT, seed=s)
        lingam_ran += "directlingam" in r.config["algorithms_run"]
        a = r.edges.drop(columns=["strength", "p_value"]).reset_index(drop=True)
        b = r2.edges.drop(columns=["strength", "p_value"]).reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(a, b)
            same += 1
        except AssertionError:
            pass
    return [_cr("A6b", "seeds_edges_identical_laplace", same, n_seeds, "==", n_seeds,
                notes=f"DirectLiNGAM corrió en {lingam_ran}/{n_seeds} semillas")]


def case_A7(n_seeds=5):
    max_cons, mean_freqs = 0, []
    for s in range(n_seeds):
        df, _ = _er_linear(10, 1000, 50 + s)
        rng = np.random.default_rng(s)
        perm = pd.DataFrame({c: rng.permutation(df[c].to_numpy()) for c in df.columns})
        r = discover(perm, n_bootstrap=N_BOOT, seed=s)
        max_cons = max(max_cons, int(r.edges.in_consensus.sum()))
        F = np.mean([f[:, :, 0] for f in r.frequencies.values()], axis=0)
        mean_freqs.append(F[np.triu_indices(F.shape[0], 1)].mean())
    return [_cr("A7", "max_consensus_edges", max_cons, 2, "<=", n_seeds),
            _cr("A7", "mean_adjacency_freq", float(np.mean(mean_freqs)), 0.1, "<=", n_seeds)]


def _lagged_reversed(est: CausalGraph, truth: CausalGraph) -> int:
    n = 0
    for e in est.edges():
        if e.lag and e.source != e.target and truth.edge(e.source, e.target, e.lag) is None \
                and truth.edge(e.target, e.source, e.lag) is not None:
            n += 1
    return n


def case_A8(n_seeds=5):
    lf, la, rev = [], [], 0
    for s in range(n_seeds):
        df, truth = _var2(500, s)
        r = discover(df, mode="timeseries", n_bootstrap=N_BOOT, tau_max=2, seed=s)
        m = evaluate(r.consensus, truth)
        lf.append(m["lagged_f1"]); la.append(m["lag_accuracy"])
        rev += _lagged_reversed(r.consensus, truth)
    return [_cr("A8", "lagged_f1_mean", np.mean(lf), 0.8, ">=", n_seeds),
            _cr("A8", "lag_accuracy_mean", np.nanmean(la), 0.8, ">=", n_seeds),
            _cr("A8", "reversed_lagged_edges", rev, 0, "==", n_seeds)]


def case_A9(n_seeds=5):
    warned, clean = 0, 0
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        df = pd.DataFrame(np.cumsum(rng.standard_normal((500, 2)), axis=0), columns=["a", "b"])
        r = discover(df, mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=N_BOOT, seed=s)
        warned += any("raíz unitaria" in w for w in r.warnings)
        r2 = discover(df, mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=N_BOOT,
                      transform="diff", seed=s)
        c = _cons(r2)
        clean += int((c.source != c.target).sum()) == 0
    return [_cr("A9", "seeds_unit_root_warning", warned, n_seeds, "==", n_seeds),
            _cr("A9", "seeds_no_cross_edges_after_diff", clean, int(np.ceil(0.8 * n_seeds)), ">=", n_seeds)]


def case_A10(n_seeds=5):
    worst = 0
    for s in range(n_seeds):
        df, _ = _var2(500, s)
        shifted = pd.DataFrame({c: np.roll(df[c].to_numpy(), 50 + 37 * i) for i, c in enumerate(df.columns)})
        r = discover(shifted, mode="timeseries", n_bootstrap=N_BOOT, tau_max=2, seed=s)
        c = _cons(r)
        worst = max(worst, int((c.source != c.target).sum()))
    return [_cr("A10", "max_cross_edges_after_shift", worst, 2, "<=", n_seeds)]


def case_A11(n_seeds=5):
    ok = 0
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        x, y, w = rng.standard_normal((3, 1000))
        r = discover(pd.DataFrame({"X": x, "Y": y, "Z": x + y, "W": w}), n_bootstrap=N_BOOT, seed=s)
        ok += any("Z" in m and "determin" in m.lower() for m in r.warnings)
    return [_cr("A11", "seeds_deterministic_warning_Z", ok, n_seeds, "==", n_seeds)]


def case_A12(n_seeds=5):
    from ..estimation.causal_estimators import estimate_over_compatible_dags
    errs, total_ok = [], 0
    names = ["C", "T", "M", "Y"]
    idx = {v: i for i, v in enumerate(names)}
    W = np.zeros((4, 4))  # fila = hijo
    for (a, b), w in {("C", "T"): 0.8, ("C", "Y"): 0.5, ("T", "M"): 0.7, ("M", "Y"): 0.6, ("T", "Y"): 1.2}.items():
        W[idx[b], idx[a]] = w
    truth = CausalGraph.from_amat(W != 0, names, convention="row_is_child")
    true_ate = float(np.linalg.inv(np.eye(4) - W)[idx["Y"], idx["T"]])
    total_ok = abs(true_ate - (1.2 + 0.7 * 0.6)) < 1e-12
    cfg = {"dml": {"n_folds": 2, "n_rep": 1, "learners": {"ml_l": ["elastic_net"], "ml_m": ["elastic_net"]}}}
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        n = 5000
        E = rng.standard_normal((n, 4))
        X = np.zeros((n, 4))
        for v in ["C", "T", "M", "Y"]:
            X[:, idx[v]] = X @ W[idx[v]] + E[:, idx[v]]
        df = pd.DataFrame(X, columns=names)
        res = _quiet(estimate_over_compatible_dags, df, "T", "Y", [truth], names, cfg)
        est = res.get("effect_mean", np.nan)
        errs.append(abs(est - true_ate) / abs(true_ate))
    return [_cr("A12", "true_ate_is_total_effect", float(total_ok), 1, "==", n_seeds,
                notes=f"true_ate={true_ate:.3f} (directo 1.2 + indirecto 0.42)"),
            _cr("A12", "max_rel_error_true_dag", float(np.max(errs)), 0.10, "<=", n_seeds)]


def case_A13(n_seeds=1):
    from ..simulation.dgp import generate_static_dgp
    G = generate_static_dgp(p=8, seed=0).truth_graph
    m = evaluate(G, G, compare_to="dag")
    perfect = m["shd"] == 0 and m["skeleton_f1"] == 1 and m["orient_f1"] == 1
    R = CausalGraph(G.nodes, [Edge(e.target, e.source) for e in G.edges()])
    rev_ok = evaluate(R, G, compare_to="dag")["orient_f1"] == 0
    rt = (adapters.from_causallearn(adapters.to_causallearn(G), G.nodes) == G
          and adapters.from_lingam(adapters.to_lingam(G), G.nodes) == G
          and adapters.from_varlingam(adapters.to_varlingam(G), G.nodes) == G
          and adapters.from_tigramite(adapters.to_tigramite(G), G.nodes) == G)
    n_ok = int(perfect) + int(rev_ok) + int(rt)
    return [_cr("A13", "conventions_checks_passed", n_ok, 3, "==", 1,
                notes=f"evaluate(G,G)={perfect}; reversed orient_f1==0: {rev_ok}; roundtrip adaptadores: {rt}")]


def case_A14(n_seeds=5):
    prior = PriorKnowledge(forbidden=[("X", "Y")], tiers=[["X", "Y"], ["Z"]])
    viol = 0
    for s in range(n_seeds):
        r = discover(_chain(2000, s), prior=prior, n_bootstrap=N_BOOT, seed=s)
        c = _cons(r)
        viol += sum(1 for a, b, k, t in zip(c.source, c.target, c.lag, c.edge_type)
                    if t == "-->" and prior.violates(a, b, k))
    return [_cr("A14", "prior_violations_in_consensus", viol, 0, "==", n_seeds)]


CASES: dict[str, Callable[..., list[CaseResult]]] = {
    f"A{k}": globals()[f"case_A{k}"] for k in range(1, 15)
}
CASES = {**{k: v for k, v in CASES.items() if k in ("A1", "A2", "A3", "A4", "A5", "A6")},
         "A6b": case_A6b, **{k: v for k, v in CASES.items() if k not in ("A1", "A2", "A3", "A4", "A5", "A6")}}
DEFAULT_SEEDS = {"A4": 10, "A13": 1}

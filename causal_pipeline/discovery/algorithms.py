"""
Ejecutores por algoritmo (R13). Cada ``run_<alg>(X, names, ctx)`` devuelve un
``CausalGraph`` canónico; los de series exponen además ``bootstrap_<alg>`` con su
remuestreo nativo (R12). Las funciones se buscan por nombre en tiempo de
ejecución (``get_runner``) para poder sustituirlas en tests.
"""
from __future__ import annotations

import contextlib
import io
import sys
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..graph import CausalGraph
from . import adapters
from .prior import PriorKnowledge

__all__ = ["AlgoContext", "TABULAR_ALGORITHMS", "TIMESERIES_ALGORITHMS", "ALL_ALGORITHMS",
           "FAMILIES", "FAMILY_OF", "get_runner", "get_bootstrapper"]

TABULAR_ALGORITHMS = ("pc", "fci", "ges", "boss", "grasp", "directlingam")
TIMESERIES_ALGORITHMS = ("pcmciplus", "varlingam")
ALL_ALGORITHMS = TABULAR_ALGORITHMS + TIMESERIES_ALGORITHMS

FAMILIES: dict[str, tuple[str, ...]] = {
    "constraint": ("pc", "fci"),
    "score": ("ges", "boss", "grasp"),
    "functional": ("directlingam",),
    "ts_constraint": ("pcmciplus",),
    "ts_functional": ("varlingam",),
}
FAMILY_OF = {a: f for f, members in FAMILIES.items() for a in members}

# PC: uc_rule=1 = regla maxP de causal-learn (Ramsey 2016): un triple no protegido
# X–Z–Y se orienta como colisor si el conjunto separador de p-valor máximo no contiene Z.
# (causal-learn no ofrece la regla «conservadora» en pc(); 0 = sepset, 2 = definiteMaxP.)
PC_UC_RULE = 1


@dataclass
class AlgoContext:
    """Parámetros efectivos compartidos por los ejecutores."""

    alpha: float = 0.01
    tau_max: int = 1
    prior: PriorKnowledge = field(default_factory=PriorKnowledge)
    pc_max_k: int | None = None
    lingam_threshold: float = 0.05
    seed: int = 0
    discrete: bool = False
    fdr: bool = False
    link_candidates: dict[int, set[tuple[int, int]]] | None = None


@contextlib.contextmanager
def _quiet():
    """Silencia la salida estándar de causal-learn (barras y prints)."""
    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old


@contextlib.contextmanager
def _seeded_python_random(seed: int):
    """BOSS/GRaSP usan el módulo global ``random``: se fija la semilla y se restaura el estado."""
    import random

    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


@contextlib.contextmanager
def _seeded_numpy_global(seed: int):
    """lingam remuestrea con ``sklearn.utils.resample`` sin ``random_state`` (usa el
    ``np.random`` global): se fija la semilla y se restaura el estado (R12)."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def _bk(ctx: AlgoContext, names):
    return None if ctx.prior.is_empty() else ctx.prior.to_background_knowledge(names)


# ── Tabulares ────────────────────────────────────────────

GCM_TEST = "gcm_white"


def _register_gcm() -> None:
    """IT10-3b: registra en causal-learn el test GCM (Shah y Peters 2020) con OLS.

    Residuos r_x, r_y de X e Y sobre [1, Z]; R = r_x·r_y; T = √n·mean(R)/sd(R) ~ N(0, 1).
    La varianza de R es empírica (tipo White), así que el tamaño se sostiene con
    heterocedasticidad (N32: 0.038 frente a 0.459 de Fisher z). Supone E[X|Z], E[Y|Z] lineales."""
    from causallearn.utils import cit

    if GCM_TEST in getattr(cit, "_custom_ci_tests", {}):
        return

    class GCMWhite(cit.CIT_Base):
        def __init__(self, data, **kwargs):
            super().__init__(data, **kwargs)
            self.check_cache_method_consistent(GCM_TEST, cit.NO_SPECIFIED_PARAMETERS_MSG)
            self.assert_input_data_is_valid()

        def __call__(self, X, Y, condition_set=None):
            Xs, Ys, cs, key = self.get_formatted_XYZ_and_cachekey(X, Y, condition_set)
            if key in self.pvalue_cache:
                return self.pvalue_cache[key]
            D = self.data
            M = np.column_stack([np.ones(len(D))] + [D[:, j] for j in cs])
            rx = D[:, Xs[0]] - M @ np.linalg.lstsq(M, D[:, Xs[0]], rcond=None)[0]
            ry = D[:, Ys[0]] - M @ np.linalg.lstsq(M, D[:, Ys[0]], rcond=None)[0]
            R = rx * ry
            sd = float(R.std(ddof=1))
            if not np.isfinite(sd) or sd <= 0:
                p = 1.0
            else:
                from scipy import stats as _st
                p = float(2 * _st.norm.sf(abs(np.sqrt(len(R)) * float(R.mean()) / sd)))
            self.pvalue_cache[key] = p
            return p

    cit.register_ci_test(GCM_TEST, GCMWhite)


def run_pc(X: np.ndarray, names: list[str], ctx: AlgoContext,
           indep_test: str | None = None) -> CausalGraph:
    """PC (causal-learn). ``indep_test`` solo para el PC robusto de IT10-3b (``gcm_white``)."""
    from causallearn.search.ConstraintBased.PC import pc

    test = indep_test or ("gsq" if ctx.discrete else "fisherz")
    if test == GCM_TEST:
        _register_gcm()
    with _quiet():
        cg = pc(X, alpha=ctx.alpha, indep_test=test, stable=True, uc_rule=PC_UC_RULE,
                background_knowledge=_bk(ctx, names), show_progress=False,
                node_names=list(names), max_k=ctx.pc_max_k)
    return adapters.from_causallearn(cg.G, names)


def run_fci(X: np.ndarray, names: list[str], ctx: AlgoContext) -> CausalGraph:
    from causallearn.search.ConstraintBased.FCI import fci

    test = "gsq" if ctx.discrete else "fisherz"
    depth = -1 if ctx.pc_max_k is None else ctx.pc_max_k
    with _quiet():
        G, _ = fci(X, independence_test_method=test, alpha=ctx.alpha, depth=depth,
                   background_knowledge=_bk(ctx, names), show_progress=False,
                   node_names=list(names), verbose=False)
    return adapters.from_causallearn(G, names)


def run_ges(X: np.ndarray, names: list[str], ctx: AlgoContext) -> CausalGraph:
    from causallearn.search.ScoreBased.GES import ges

    score = "local_score_BDeu" if ctx.discrete else "local_score_BIC_from_cov"
    with _quiet():
        rec = ges(X, score_func=score, node_names=list(names))
    return adapters.from_causallearn(rec["G"], names)


def run_boss(X: np.ndarray, names: list[str], ctx: AlgoContext) -> CausalGraph:
    from causallearn.search.PermutationBased.BOSS import boss

    score = "local_score_BDeu" if ctx.discrete else "local_score_BIC_from_cov"
    with _quiet(), _seeded_python_random(ctx.seed):
        G = boss(X, score_func=score, verbose=False, node_names=list(names))
    return adapters.from_causallearn(G, names)


def run_grasp(X: np.ndarray, names: list[str], ctx: AlgoContext) -> CausalGraph:
    from causallearn.search.PermutationBased.GRaSP import grasp

    score = "local_score_BDeu" if ctx.discrete else "local_score_BIC_from_cov"
    with _quiet(), _seeded_python_random(ctx.seed):
        G = grasp(X, score_func=score, verbose=False, node_names=list(names))
    return adapters.from_causallearn(G, names)


def run_directlingam(X: np.ndarray, names: list[str], ctx: AlgoContext) -> CausalGraph:
    import lingam

    pk = None if ctx.prior.is_empty() else ctx.prior.to_lingam_matrix(names)
    model = lingam.DirectLiNGAM(random_state=ctx.seed, prior_knowledge=pk)
    with _seeded_numpy_global(ctx.seed):
        model.fit(X)
    g = adapters.from_lingam(model.adjacency_matrix_, names, ctx.lingam_threshold)
    g.meta["causal_order"] = [names[i] for i in list(model.causal_order_)]
    return g


# ── Series de tiempo ─────────────────────────────────────

def _pcmci(X: np.ndarray, names: list[str]):
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    return PCMCI(dataframe=pp.DataFrame(X, var_names=list(names)),
                 cond_ind_test=ParCorr(significance="analytic"), verbosity=0)


def _pcmci_args(names: list[str], ctx: AlgoContext) -> dict:
    args: dict = {"tau_max": ctx.tau_max, "pc_alpha": ctx.alpha}
    if not ctx.prior.is_empty() or ctx.link_candidates is not None:
        args["link_assumptions"] = ctx.prior.to_link_assumptions(names, ctx.tau_max,
                                                                 ctx.link_candidates)
    return args  # la FDR (si ctx.fdr) se aplica después con bh_qvalues sobre todos los enlaces


def bh_qvalues(p_matrix: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """q-valores de Benjamini-Hochberg sobre TODOS los enlaces probados, incluidos los
    contemporáneos (cada par contemporáneo cuenta una vez).

    tigramite (``fdr_method="fdr_bh"``) excluye por defecto los enlaces contemporáneos de la
    corrección y no re-umbraliza el grafo; por eso se calcula aquí.
    ``mask[i, j, τ]`` = enlace probado (por defecto, todos salvo la diagonal en lag 0).
    """
    P = np.asarray(p_matrix, dtype=float)
    N, _, L = P.shape
    if mask is None:
        mask = np.ones_like(P, dtype=bool)
    mask = mask.copy()
    mask[np.arange(N), np.arange(N), 0] = False
    m0 = mask[:, :, 0] | mask[:, :, 0].T
    mask[:, :, 0] = np.triu(m0, 1)  # un solo representante por par contemporáneo
    vals = P[mask]
    q = np.ones_like(P)
    if vals.size:
        order = np.argsort(vals)
        ranked = vals[order] * vals.size / np.arange(1, vals.size + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        qv = np.empty_like(vals)
        qv[order] = np.minimum(ranked, 1.0)
        q[mask] = qv
    q[:, :, 0] = np.minimum(q[:, :, 0], q[:, :, 0].T)  # simetrizar lag 0
    return q


def _tested_mask(link_assumptions, N: int, L: int) -> np.ndarray | None:
    if link_assumptions is None:
        return None
    mask = np.zeros((N, N, L), dtype=bool)
    for j, links in link_assumptions.items():
        for (i, lag) in links:
            mask[i, j, abs(lag)] = True
    return mask


def fdr_prune_graph(graph: np.ndarray, q_matrix: np.ndarray, alpha: float) -> np.ndarray:
    """Elimina del grafo de tigramite las celdas con q > alpha (conserva las marcas del resto).

    En lag 0 el par se elimina en ambos sentidos si cualquiera de las dos celdas supera alpha.
    """
    g = np.array(graph, copy=True)
    drop = np.asarray(q_matrix, dtype=float) > alpha
    drop[:, :, 0] = drop[:, :, 0] | drop[:, :, 0].T
    g[drop] = ""
    return g


def _apply_fdr(graph, p_matrix, ctx: AlgoContext, args: dict):
    P = np.asarray(p_matrix, dtype=float)
    q = bh_qvalues(P, _tested_mask(args.get("link_assumptions"), P.shape[0], P.shape[2]))
    return fdr_prune_graph(graph, q, ctx.alpha), q


def run_pcmciplus(X: np.ndarray, names: list[str], ctx: AlgoContext) -> CausalGraph:
    args = _pcmci_args(names, ctx)
    res = _pcmci(X, names).run_pcmciplus(**args)
    graph, pm = res["graph"], np.asarray(res["p_matrix"])
    qm = None
    if ctx.fdr:
        graph, qm = _apply_fdr(graph, pm, ctx, args)
    g = adapters.from_tigramite(graph, names)
    g.max_lag = ctx.tau_max
    g.meta["p_matrix"] = pm          # p-valores nativos de PCMCI+
    g.meta["q_matrix"] = qm          # q-valores BH (solo si ctx.fdr)
    g.meta["val_matrix"] = np.asarray(res["val_matrix"])
    return g


def bootstrap_pcmciplus(X: np.ndarray, names: list[str], ctx: AlgoContext,
                        n_bootstrap: int, block_length: int) -> list[CausalGraph]:
    """Bagged-PCMCI+ (Debeire et al. 2024): bootstrap por bloques nativo de tigramite."""
    args = _pcmci_args(names, ctx)
    out = _pcmci(X, names).run_bootstrap_of(
        method="run_pcmciplus", method_args=args,
        boot_samples=n_bootstrap, boot_blocklength=block_length, seed=ctx.seed)
    graphs = []
    boot = out["boot_results"]
    for b, gb in enumerate(np.asarray(boot["graph"])):
        if ctx.fdr:
            gb, _ = _apply_fdr(gb, np.asarray(boot["p_matrix"])[b], ctx, args)
        g = adapters.from_tigramite(gb, names)
        g.max_lag = ctx.tau_max
        graphs.append(g)
    return graphs


def _varlingam(ctx: AlgoContext):
    import lingam

    return lingam.VARLiNGAM(lags=ctx.tau_max, criterion=None, random_state=ctx.seed)


def run_varlingam(X: np.ndarray, names: list[str], ctx: AlgoContext) -> CausalGraph:
    model = _varlingam(ctx)
    with _seeded_numpy_global(ctx.seed):
        model.fit(X)
    g = adapters.from_varlingam(model.adjacency_matrices_, names, ctx.lingam_threshold)
    g.max_lag = ctx.tau_max
    return g


def bootstrap_varlingam(X: np.ndarray, names: list[str], ctx: AlgoContext,
                        n_bootstrap: int, block_length: int) -> list[CausalGraph]:
    """Bootstrap nativo de VARLiNGAM (remuestreo de residuos)."""
    with _seeded_numpy_global(ctx.seed):
        res = _varlingam(ctx).bootstrap(X, n_bootstrap)
    graphs = []
    for M in np.asarray(res.adjacency_matrices_):
        g = adapters.from_varlingam(M, names, ctx.lingam_threshold)
        g.max_lag = ctx.tau_max
        graphs.append(g)
    return graphs


def get_runner(name: str) -> Callable[[np.ndarray, list[str], AlgoContext], CausalGraph]:
    """Ejecutor de la corrida completa (resuelto en tiempo de llamada)."""
    if name not in ALL_ALGORITHMS:
        raise ValueError(f"Algoritmo desconocido: {name!r}. Válidos: {ALL_ALGORITHMS}")
    return getattr(sys.modules[__name__], f"run_{name}")


def get_bootstrapper(name: str):
    """Bootstrap nativo (solo series) o None."""
    return getattr(sys.modules[__name__], f"bootstrap_{name}", None)

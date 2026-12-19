"""R7: consenso correcto (se cuentan pares, no celdas)."""
import numpy as np

from causal_pipeline import discover
from causal_pipeline.discovery import adapters
from causal_pipeline.discovery.aggregate import build_edge_table, count_runs
from causal_pipeline.graph import CausalGraph, Edge, Mark

NAMES = ["X0", "X1", "X2"]


def _table(graphs_by_alg, names=NAMES, max_lag=0):
    counts = {a: count_runs(gs, names, max_lag) for a, gs in graphs_by_alg.items()}
    return build_edge_table(counts, names, max_lag)[0]


def test_t01_regression(t01_data):
    r = discover(t01_data, algorithms=["pc"], n_bootstrap=1)
    e = r.edges
    row = e[(e.source == "X0") & (e.target == "X3")]
    assert len(row) == 1 and row.iloc[0].dir_freq == 1.0
    assert int(e.in_consensus.sum()) == 4  # adyacencias del CPDAG verdadero
    pairs = [frozenset((s, t)) for s, t, l in zip(e.source, e.target, e.lag) if l == 0]
    assert len(pairs) == len(set(pairs))


def test_agreement_pc_varlingam_same_direction():
    G = np.full((3, 3, 1), "", dtype="<U3")
    G[0, 2, 0], G[2, 0, 0] = "-->", "<--"
    g_tig = adapters.from_tigramite(G, NAMES)
    B = np.zeros((3, 3)); B[2, 0] = 0.7
    g_lin = adapters.from_lingam(B, NAMES)
    t = _table({"pcmciplus": [g_tig], "varlingam": [g_lin]})
    row = t[(t.source == "X0") & (t.target == "X2")].iloc[0]
    assert row.dir_freq == 1.0 and row.edge_type == "-->" and row.adjacency_freq == 1.0


def test_abstention_not_counted_against():
    a = CausalGraph(NAMES[:2], [Edge("X0", "X1", 0, Mark.TAIL, Mark.TAIL)])
    b = CausalGraph(NAMES[:2], [Edge("X0", "X1")])
    t = _table({"pc": [a], "ges": [b]}, NAMES[:2])
    row = t.iloc[0]
    assert row.dir_freq == 0.5 and row.nondir_freq == 0.5 and row.rev_freq == 0
    assert row.edge_type == "-->"

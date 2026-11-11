"""R21: métricas para DAG, CPDAG y series."""
import math

import numpy as np
import pytest

from causal_pipeline import evaluate
from causal_pipeline.evaluation.metrics import auprc
from causal_pipeline.graph import CausalGraph, Edge, Mark


def t01_dag():
    A = np.zeros((5, 5))
    for a, b in [(0, 1), (1, 2), (0, 3), (4, 3)]:
        A[a, b] = 1
    return CausalGraph.from_amat(A)


def test_cpdag_perfect():
    G = t01_dag()
    m = evaluate(G.to_cpdag(), G, compare_to="cpdag")
    assert m["shd"] == 0 and m["skeleton_f1"] == 1 and m["orient_f1"] == 1


def test_reversed():
    G = t01_dag()
    R = CausalGraph(G.nodes, [Edge(e.target, e.source) for e in G.edges()])
    m = evaluate(R, G, compare_to="dag")
    assert m["skeleton_f1"] == 1 and m["orient_f1"] == 0 and m["shd"] == len(G.edges())


def test_undirected_not_fp():
    G = t01_dag()
    U = CausalGraph(G.nodes, [Edge(e.source, e.target, 0, Mark.TAIL, Mark.TAIL) for e in G.edges()])
    m = evaluate(U, G, compare_to="dag")
    assert (math.isnan(m["orient_precision"]) or m["orient_precision"] == 0)
    assert m["n_unoriented"] == len(G.edges()) and m["skeleton_f1"] == 1


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate(CausalGraph(["a", "b", "c"]), CausalGraph(["a", "b"]))
    with pytest.raises(ValueError):
        auprc(np.zeros((3, 3)), CausalGraph(["a", "b"]))


def test_gadjid_matches_known():
    G = t01_dag()
    m = evaluate(G, G, compare_to="dag")
    assert m["parent_aid"] == 0 and m["ancestor_aid"] == 0


def test_auprc_perfect():
    G = t01_dag()
    assert auprc(G.to_amat(0, "skeleton").astype(float), G, "adjacency") == 1.0
    assert auprc(G.to_amat(0, "directed").astype(float), G, "directed") == 1.0
    assert evaluate(G, G, compare_to="dag")["auprc_adjacency"] == 1.0


def test_ts_metrics():
    names = ["a", "b", "c"]
    T = CausalGraph(names, [Edge("a", "b", 1), Edge("b", "c", 2), Edge("a", "c", 0)], max_lag=3)
    m = evaluate(T, T)
    assert m["lagged_f1"] == 1 and m["contemp_f1"] == 1 and m["summary_f1"] == 1 and m["lag_accuracy"] == 1
    S = CausalGraph(names, [Edge("a", "b", 2), Edge("b", "c", 3), Edge("a", "c", 0)], max_lag=3)
    m2 = evaluate(S, T)
    assert m2["lag_accuracy"] == 0 and m2["lagged_f1"] == 0 and m2["summary_f1"] == 1


def test_evaluate_discovery_result(t01_data):
    from causal_pipeline import discover
    r = discover(t01_data, algorithms=["pc"], n_bootstrap=3)
    m = evaluate(r, t01_dag().__class__.from_amat(t01_dag().to_amat(), list(t01_data.columns)))
    assert 0 <= m["auprc_adjacency"] <= 1 and m["skeleton_f1"] > 0.8


def test_legacy_metrics_redirect():
    from causal_pipeline.simulation import metrics as legacy
    A = np.zeros((3, 3)); A[1, 0] = A[2, 1] = 1  # fila = hijo: 0→1→2
    assert legacy.structural_hamming_distance(A, A) == 0
    assert legacy.skeleton_f1(A, A.T)["f1"] == 1 and legacy.orientation_f1(A, A.T)["f1"] == 0
    with pytest.raises(ValueError):
        legacy.skeleton_f1(A, np.zeros((4, 4)))

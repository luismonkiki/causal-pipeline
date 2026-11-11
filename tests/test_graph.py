"""R3: CausalGraph y convención §0.6."""
import numpy as np
import pytest

from causal_pipeline.graph import CausalGraph, Edge, Mark


def test_from_amat_roundtrip():
    rng = np.random.default_rng(0)
    A = np.triu((rng.random((6, 6)) < 0.4).astype(int), 1)
    A = A[np.ix_(rng.permutation(6), rng.permutation(6))]
    A = np.triu(A, 1)
    g = CausalGraph.from_amat(A)
    assert np.array_equal(g.to_amat(), A)
    g2 = CausalGraph.from_amat(A, convention="row_is_child")
    assert np.array_equal(g2.to_amat(), A.T)


def test_lagged_must_be_directed():
    g = CausalGraph(["a", "b"], max_lag=2)
    with pytest.raises(ValueError):
        g.add_edge(Edge("a", "b", lag=2, mark_source=Mark.TAIL, mark_target=Mark.TAIL))


def test_symmetric_canonical():
    g = CausalGraph(["a", "b"])
    g.add_edge(Edge("b", "a", 0, Mark.TAIL, Mark.TAIL))
    e = g.edge("a", "b")
    assert e is not None and e.source == "a" and e.edge_type == "---"
    assert len(g.edges()) == 1
    with pytest.raises(ValueError):
        g.add_edge(Edge("a", "b"))


def test_is_dag_iterative():
    n = 3000
    g = CausalGraph.from_amat(np.eye(n, k=1))
    assert g.is_dag()
    cyc = CausalGraph(["a", "b", "c"], [Edge("a", "b"), Edge("b", "c"), Edge("c", "a")])
    assert not cyc.is_dag()


def _types(g):
    return {(e.source, e.target): e.edge_type for e in g.edges()}


def test_to_cpdag():
    chain = CausalGraph.from_amat(np.eye(3, k=1)).to_cpdag()
    assert _types(chain) == {("X0", "X1"): "---", ("X1", "X2"): "---"}
    col = np.zeros((3, 3)); col[0, 2] = col[1, 2] = 1
    assert _types(CausalGraph.from_amat(col).to_cpdag()) == {("X0", "X2"): "-->", ("X1", "X2"): "-->"}
    A = np.zeros((5, 5))
    for a, b in [(0, 1), (1, 2), (0, 3), (4, 3)]:
        A[a, b] = 1
    t = _types(CausalGraph.from_amat(A).to_cpdag())
    assert t[("X0", "X3")] == "-->" and t[("X4", "X3")] == "-->"
    assert t[("X0", "X1")] == "---" and t[("X1", "X2")] == "---"


def test_edge_types_and_summary():
    g = CausalGraph(["a", "b", "c"], max_lag=1)
    g.add_edge(Edge("a", "b", 1))
    g.add_edge(Edge("b", "c", 0, Mark.ARROW, Mark.TAIL))  # b<--c ⇒ c-->b
    assert g.edge("b", "c").source == "c"
    s = g.summary()
    assert s.edge("a", "b").edge_type == "-->" and s.max_lag == 0
    assert "digraph" in g.to_dot()

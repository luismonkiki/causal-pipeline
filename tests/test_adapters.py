"""R4–R6: adaptadores causal-learn, lingam y tigramite."""
import numpy as np
import pytest

from causal_pipeline.discovery import adapters
from causal_pipeline.graph import CausalGraph, Edge
from conftest import make_t05

N2 = ["0", "1"]


@pytest.mark.parametrize("M,exp", [
    ([[0, -1], [1, 0]], "-->"),
    ([[0, -1], [-1, 0]], "---"),
    ([[0, 1], [1, 0]], "<->"),
    ([[0, 2], [1, 0]], "o->"),
    ([[0, 2], [2, 0]], "o-o"),
])
def test_causallearn_codes(M, exp):
    g = adapters.from_causallearn(np.array(M), N2)
    (e,) = g.edges()
    assert (e.source, e.target, e.edge_type) == ("0", "1", exp)
    assert np.array_equal(adapters.to_causallearn(g), np.array(M))


def test_pc_collider_real():
    from causal_pipeline.discovery.algorithms import AlgoContext, run_pc
    rng = np.random.default_rng(0)
    n = 2000
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    z = 0.8 * x + 0.8 * y + rng.standard_normal(n)
    g = run_pc(np.c_[x, y, z], ["X", "Y", "Z"], AlgoContext(alpha=0.01))
    es = g.edges()
    assert len(es) == 2
    assert all(e.edge_type == "-->" and e.target == "Z" for e in es)


def test_lingam_convention():
    g = adapters.from_lingam(np.array([[0, 0], [0.8, 0]]), N2)
    assert [(e.source, e.target, e.edge_type) for e in g.edges()] == [("0", "1", "-->")]
    assert np.array_equal(adapters.to_lingam(g), np.array([[0, 0], [1.0, 0]]))


def test_varlingam_lag():
    M = np.zeros((2, 2, 2)); M[1, 0, 1] = 0.5
    g = adapters.from_varlingam(M, N2)
    assert [(e.source, e.target, e.lag) for e in g.edges()] == [("1", "0", 1)]
    assert np.array_equal(adapters.to_varlingam(g) != 0, M != 0)


def test_directlingam_runs():
    from causal_pipeline.discovery.algorithms import AlgoContext, run_directlingam
    rng = np.random.default_rng(0)
    x = rng.laplace(size=1000); y = 0.8 * x + rng.laplace(size=1000)
    X = np.c_[x, y]; X = (X - X.mean(0)) / X.std(0)
    g = run_directlingam(X, ["x", "y"], AlgoContext())
    assert isinstance(g, CausalGraph)
    assert g.edge("x", "y").source == "x"


def _pcmci_t05():
    from causal_pipeline.discovery.algorithms import AlgoContext, run_pcmciplus
    return run_pcmciplus(make_t05(), ["X0", "X1", "X2"], AlgoContext(alpha=0.01, tau_max=2))


def test_tigramite_lagged_kept():
    g = _pcmci_t05()
    e = g.edge("X1", "X0", 1)
    assert e is not None and e.lag == 1 and e.edge_type == "-->"


def test_tigramite_contemp():
    g = _pcmci_t05()
    e = g.edge("X0", "X2", 0)
    assert e is not None and e.edge_type == "-->" and e.source == "X0"


def test_tigramite_roundtrip_marks():
    G = np.full((3, 3, 2), "", dtype="<U3")
    G[0, 1, 0], G[1, 0, 0] = "-->", "<--"
    G[1, 2, 0], G[2, 1, 0] = "x-x", "x-x"
    G[2, 0, 1] = "-->"
    g = adapters.from_tigramite(G, ["a", "b", "c"])
    assert g.edge("b", "c").edge_type == "x-x"
    assert np.array_equal(adapters.to_tigramite(g), G)

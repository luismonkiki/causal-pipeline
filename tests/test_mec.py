"""R8: enumeración real de la clase de equivalencia."""
import numpy as np
import pytest

from causal_pipeline.graph import CausalGraph, Edge, Mark, enumerate_mec, mec_size


def _cpdag(A):
    return CausalGraph.from_amat(np.asarray(A)).to_cpdag()


def _star(k):
    A = np.zeros((k + 1, k + 1)); A[0, 1:] = 1
    return A


@pytest.mark.parametrize("A,size", [
    (np.eye(3, k=1), 3),
    (_star(4), 5),
    (np.triu(np.ones((3, 3)), 1), 6),
    (np.eye(12, k=1), 12),
])
def test_sizes(A, size):
    cp = _cpdag(A)
    dags = enumerate_mec(cp, max_dags=1000)
    assert len(dags) == size == mec_size(cp)
    for d in dags:
        assert d.is_dag()
        assert d.to_cpdag() == cp


def test_pag_raises():
    g = CausalGraph(["a", "b"], [Edge("a", "b", 0, Mark.CIRCLE, Mark.CIRCLE)])
    with pytest.raises(NotImplementedError, match="PAG"):
        enumerate_mec(g)


def test_max_dags_root():
    from causal_pipeline.discovery.ensemble import enumerate_compatible_dags, max_dags_from_config
    cfg = {"graph_uncertainty": {"max_dags": 5}, "discovery": {}}
    assert max_dags_from_config(cfg) == 5
    cp = _cpdag(np.eye(12, k=1))
    assert len(enumerate_compatible_dags(cp, max_dags_from_config(cfg))) <= 5

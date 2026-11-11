"""R22: líneas base triviales y sortabilidad."""
import numpy as np

from causal_pipeline.evaluation import baselines as bl
from causal_pipeline.graph import CausalGraph


def _chain(seed, p=10, n=2000):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, p))
    X[:, 0] = rng.standard_normal(n)
    for i in range(1, p):
        X[:, i] = rng.uniform(0.5, 2) * rng.choice([-1, 1]) * X[:, i - 1] + rng.standard_normal(n)
    return X


def test_varsort_high_on_raw():
    # Media sobre 10 semillas (ver docs/DESVIACIONES.md: con |w|<1 una sola cadena puede bajar de 0.9)
    truth = CausalGraph.from_amat(np.eye(10, k=1))
    vals = [bl.var_sortability(_chain(s), truth) for s in range(10)]
    assert np.mean(vals) > 0.9
    Z = _chain(0); Z = (Z - Z.mean(0)) / Z.std(0)
    assert bl.var_sortability(Z, truth) < np.mean(vals)  # estandarizar destruye la señal


def test_baselines_shapes():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5))
    for S in (bl.baseline_var_sort(X), bl.baseline_r2_sort(X), bl.baseline_random(5, 4, 0),
              bl.baseline_empty(5)):
        assert S.shape == (5, 5)
    assert bl.baseline_random(5, 4, 0).sum() == 4
    assert bl.baseline_lagged_corr(X, 2).shape == (5, 5, 3)

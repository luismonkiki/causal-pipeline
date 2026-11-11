"""R29 (P2): correcciones menores con test por bug."""
import numpy as np


def test_aud15_cate_binding():
    from causal_pipeline.simulation.dgp import generate_static_dgp
    r = generate_static_dgp(seed=1, heterogeneous=True)
    # La CATE usa el efecto base (no el ATE ya promediado) y se liga en la creación
    x0 = 0.0
    W = r.weights
    base = np.linalg.inv(np.eye(W.shape[0]) - W)[r.outcome_idx, r.treatment_idx]
    assert abs(r.true_cate_fn(x0) - base) < 1e-12


def test_aud17_versions():
    from causal_pipeline.config import RunMetadata
    m = RunMetadata()
    m.capture_versions()
    for pkg in ("scikit-learn", "causal-learn", "tigramite"):
        assert m.package_versions[pkg] not in ("not installed", "?")


def test_aud24_fci_node_names_and_quiet(capsys):
    from causal_pipeline.discovery.algorithms import AlgoContext, run_fci
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 3)); X[:, 2] += X[:, 0] + X[:, 1]
    g = run_fci(X, ["a", "b", "c"], AlgoContext())
    assert g.nodes == ["a", "b", "c"]
    assert capsys.readouterr().out == ""

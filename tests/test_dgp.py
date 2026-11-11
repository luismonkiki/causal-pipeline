"""R23–R24: verdad del DGP (efecto total, IRF analítica, estabilidad)."""
import numpy as np
import pytest

from causal_pipeline.simulation.dgp import (analytic_irf, generate_static_dgp,
                                            generate_timeseries_dgp, interventional_ate,
                                            simulate_svar)


def test_true_ate_total():
    for seed in (2, 17):
        r = generate_static_dgp(seed=seed)
        assert abs(r.true_ate - interventional_ate(r)) < 1e-6
    for seed in range(20):
        r = generate_static_dgp(seed=seed)
        W = r.weights
        expected = np.linalg.inv(np.eye(W.shape[0]) - W)[r.outcome_idx, r.treatment_idx]
        assert r.true_ate == pytest.approx(expected, abs=1e-12)
    r = generate_static_dgp(seed=2)
    assert r.truth_graph.edge("T", "Y") is not None and r.truth_graph.is_dag()


def test_true_ate_nonlinear_uses_intervention():
    r = generate_static_dgp(seed=3, nonlinear_frac=0.5)
    assert r.nonlinear_edges
    assert r.true_ate == pytest.approx(interventional_ate(r))


def test_true_irf_semilla42():
    r = generate_timeseries_dgp(seed=42)
    assert r.true_irf[1] == pytest.approx(0.550, abs=1e-3)


def test_irf_equals_simulated_difference():
    r = generate_timeseries_dgp(seed=42, n_variables=5, max_lag=3)
    B0, lagged = r.contemporaneous_dag, r.lagged_coefficients
    p, H, m = B0.shape[0], 20, 3
    rng = np.random.default_rng(0)
    E = rng.standard_normal((m + H, p))
    init = rng.standard_normal((m, p))
    base = simulate_svar(B0, lagged, E, init)
    E2 = E.copy(); E2[m, 0] += 1.0
    shocked = simulate_svar(B0, lagged, E2, init)
    diff = shocked[m:, p - 1] - base[m:, p - 1]
    np.testing.assert_allclose(diff, analytic_irf(B0, lagged, H, 0, p - 1), atol=1e-8)


def test_ts_dgp_stable():
    for seed in range(10):
        for ns in ("none", "structural_break", "regime_switching"):
            r = generate_timeseries_dgp(n_variables=20, max_lag=12, autocorrelation="strong",
                                        nonstationarity=ns, seed=seed)
            X = r.data.to_numpy()
            assert np.isfinite(X).all() and np.abs(X).max() < 1e3
            assert r.meta["spectral_radius"] < 1

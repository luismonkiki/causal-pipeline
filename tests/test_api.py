"""R9–R14, R17, R18, R20, R27: API ``discover``."""
import json
import time

import numpy as np
import pandas as pd
import pytest

from causal_pipeline import Budget, DiscoveryError, DiscoveryResult, discover
from causal_pipeline.discovery.aggregate import FIXED_COLUMNS_HEAD, FIXED_COLUMNS_TAIL
from causal_pipeline.simulation.dgp import generate_static_dgp


def var2_data(p=4, T=400, seed=1):
    from tigramite.toymodels import structural_causal_processes as toys
    lin = lambda x: x  # noqa: E731
    links = {0: [((0, -1), 0.6, lin)],
             1: [((1, -1), 0.5, lin), ((0, -2), 0.5, lin)],
             2: [((2, -1), 0.5, lin), ((1, 0), 0.5, lin)],
             3: [((3, -2), 0.4, lin), ((2, -1), -0.5, lin)]}
    data, _ = toys.structural_causal_process(links, T=T, seed=seed)
    return pd.DataFrame(data, columns=[f"V{i}" for i in range(p)])


def test_discover_tabular_schema(tmp_path):
    d = generate_static_dgp(n=1000, p=8, seed=0)
    t0 = time.perf_counter()
    r = discover(d.data, n_bootstrap=5)
    assert time.perf_counter() - t0 < 60
    assert isinstance(r, DiscoveryResult)
    A = r.config["algorithms_run"]
    assert list(r.edges.columns) == FIXED_COLUMNS_HEAD + [f"freq_{a}" for a in A] + FIXED_COLUMNS_TAIL
    assert r.edges.attrs["schema_version"] == "1.2"  # §1.3 + q_value, pag_mark, confusor_check, half_agreement
    r.to_csv(tmp_path / "e.csv"); r.to_json(tmp_path / "r.json")
    assert len(pd.read_csv(tmp_path / "e.csv")) == len(r.edges)
    js = json.load(open(tmp_path / "r.json", encoding="utf-8"))
    assert {"edges", "warnings", "failures", "config", "diagnostics"} <= set(js)


def test_discover_timeseries_lags():
    r = discover(var2_data(), mode="timeseries", n_bootstrap=5)
    e = r.edges
    assert (e.lag >= 1).any()
    assert (e[e.lag >= 1].edge_type == "-->").all()
    assert r.consensus.max_lag == r.config["tau_max"]


def test_mode_auto_datetime():
    df = var2_data(T=200)
    df.index = pd.date_range("2000-01-01", periods=len(df), freq="MS")
    r = discover(df, n_bootstrap=0, tau_max=1)
    assert r.mode == "timeseries"


def _reviewer_counterexample():
    """Contraejemplo de review_02 (falla sin redondeo): Laplace, semilla 1."""
    d = generate_static_dgp(n=1000, p=8, seed=1, noise="laplace").data
    return d, d * (10 ** np.random.default_rng(1).uniform(-2, 2, 8))


def test_scale_invariance_reviewer_counterexample():
    d, sc = _reviewer_counterexample()
    drop = ["strength", "p_value"]
    a = discover(d, n_bootstrap=5, seed=0).edges.drop(columns=drop)
    b = discover(sc, n_bootstrap=5, seed=0).edges.drop(columns=drop)
    pd.testing.assert_frame_equal(a, b)


def _scale_configs(n_data=40, n_scales=5):
    for s in range(n_data):
        d = generate_static_dgp(n=1000, p=8, seed=s, noise="laplace").data
        for k in range(n_scales):
            yield d, d * (10 ** np.random.default_rng(1000 * s + k).uniform(-2, 2, d.shape[1]))


def test_standardize_rounding_input_identical():
    """200 configuraciones (40 datos × 5 escalas): la entrada a los algoritmos es idéntica."""
    from causal_pipeline.api import _standardize
    bad = 0
    for d, sc in _scale_configs():
        za, _ = _standardize(d)
        zb, _ = _standardize(sc)
        bad += not np.array_equal(za.to_numpy(), zb.to_numpy())
    assert bad == 0, f"{bad}/200 configuraciones con entrada distinta"


def test_discover_leaves_global_rng_intact():
    import random
    d = generate_static_dgp(n=500, p=5, seed=0, noise="laplace").data
    np.random.seed(5); random.seed(5)
    ns, ps = np.random.get_state(), random.getstate()
    discover(d, n_bootstrap=3, seed=0)
    ns2 = np.random.get_state()
    assert ps == random.getstate()
    assert ns[0] == ns2[0] and np.array_equal(ns[1], ns2[1]) and ns[2:] == ns2[2:]


@pytest.mark.parametrize("noise", ["gaussian", "laplace"])
@pytest.mark.parametrize("seed", [1, 3])
def test_scale_invariance_standardized(noise, seed):
    d = generate_static_dgp(n=1000, p=8, seed=seed, noise=noise)
    rng = np.random.default_rng(7 + seed)
    scaled = d.data * (10 ** rng.uniform(-2, 2, d.data.shape[1]))
    drop = ["strength", "p_value"]
    ra = discover(d.data, n_bootstrap=5, seed=1)
    rb = discover(scaled, n_bootstrap=5, seed=1)
    if noise == "laplace":  # todos los algoritmos por defecto corren, incluidos DirectLiNGAM y BOSS
        assert set(ra.config["algorithms_run"]) == {"pc", "boss", "ges", "directlingam"}
    pd.testing.assert_frame_equal(ra.edges.drop(columns=drop), rb.edges.drop(columns=drop))


def test_standardize_recorded():
    d = generate_static_dgp(n=500, p=5, seed=0)
    r = discover(d.data, algorithms=["pc"], n_bootstrap=0)
    st = r.config["standardize"]
    assert st["applied"] and set(st["mean"]) == set(d.data.columns) and set(st["std"]) == set(d.data.columns)


def test_pcmci_bootstrap_freqs():
    r = discover(var2_data(), mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=5, tau_max=2)
    F = r.frequencies["pcmciplus"]
    assert F.shape == (4, 4, 3)
    assert F.min() >= 0 and F.max() <= 1


def test_reproducible():
    d = generate_static_dgp(n=600, p=6, seed=4)
    a = discover(d.data, n_bootstrap=4, seed=3).edges
    b = discover(d.data, n_bootstrap=4, seed=3).edges
    pd.testing.assert_frame_equal(a, b)


def _laplace_var(T=400, seed=2):
    rng = np.random.default_rng(seed)
    X = np.zeros((T, 3))
    for t in range(1, T):
        X[t] = 0.5 * X[t - 1] + rng.laplace(size=3)
        X[t, 1] += 0.5 * X[t - 1, 0]
    return pd.DataFrame(X, columns=["a", "b", "c"])


def test_reproducible_timeseries():
    df = _laplace_var()
    np.random.seed(1)
    a = discover(df, mode="timeseries", n_bootstrap=5, seed=4)
    np.random.seed(99)
    state = np.random.get_state()
    b = discover(df, mode="timeseries", n_bootstrap=5, seed=4)
    after = np.random.get_state()
    assert "varlingam" in a.config["algorithms_run"]
    pd.testing.assert_frame_equal(a.edges, b.edges)
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]


@pytest.mark.parametrize("kw,msg", [
    ({"n_bootstrap": -2}, "n_bootstrap"),
    ({"min_stability": 1.5}, "min_stability"),
    ({"report_min_freq": -0.1}, "report_min_freq"),
    ({"alpha": 0.0}, "alpha"),
    ({"subsample_frac": 1.5}, "subsample_frac"),
])
def test_invalid_params_raise(kw, msg):
    d = generate_static_dgp(n=200, p=4, seed=0)
    with pytest.raises(ValueError, match=msg):
        discover(d.data, algorithms=["pc"], **kw)


def test_duplicate_names_raise():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((100, 3)), columns=[1, "1", 2])
    with pytest.raises(ValueError, match="duplicados"):
        discover(df, algorithms=["pc"], n_bootstrap=0)


def test_inf_values_warned():
    d = generate_static_dgp(n=300, p=4, seed=0).data
    d.iloc[3, 0] = np.inf
    r = discover(d, algorithms=["pc"], n_bootstrap=0)
    assert any("infinitos" in w and d.columns[0] in w for w in r.warnings)
    assert d.columns[0] in r.variables
    assert not any("constantes" in w for w in r.warnings)


def test_constant_after_diff():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": np.arange(500.0), "b": np.cumsum(rng.standard_normal(500)),
                       "c": rng.standard_normal(500)})
    r = discover(df, mode="timeseries", transform="diff", algorithms=["pcmciplus"], n_bootstrap=0)
    assert "a" not in r.variables
    assert any("constantes" in w and "a" in w and "diff" in w for w in r.warnings)


def test_default_algorithms():
    d = generate_static_dgp(n=1000, p=8, seed=0)
    r = discover(d.data, n_bootstrap=0)
    assert {"pc", "boss", "ges", "directlingam"} <= set(r.config["algorithms"])
    d40 = generate_static_dgp(n=500, p=40, seed=0)
    r40 = discover(d40.data, n_bootstrap=0)
    for a in ("ges", "directlingam"):
        assert r40.failures[a].startswith("omitido: presupuesto")
    assert r40.config["pc_max_k"] == 3
    with pytest.raises(ValueError):
        discover(d.data, algorithms=["notears"])


def test_pcmci_pvalues_present():
    r = discover(var2_data(), mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=3, tau_max=2)
    rows = r.edges[r.edges.freq_pcmciplus > 0]
    assert len(rows) and rows.p_value.notna().all()
    assert rows.p_value.between(0, 1).all()
    r2 = discover(var2_data(), mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=0,
                  tau_max=2, fdr=True)
    assert r2.config["fdr"] and r2.edges.p_value.between(0, 1).all()


@pytest.mark.parametrize("coef", [0.8, -0.8])
def test_strength_sign_and_size(coef):
    rng = np.random.default_rng(0)
    n = 5000
    x = rng.laplace(scale=1 / np.sqrt(2), size=n)
    y = coef * x + rng.laplace(scale=1 / np.sqrt(2), size=n)
    r = discover(pd.DataFrame({"X": x, "Y": y}), algorithms=["directlingam"], n_bootstrap=3)
    row = r.edges[(r.edges.source == "X") & (r.edges.target == "Y")].iloc[0]
    assert row.edge_type == "-->" and row.strength_method == "ols_std"
    assert abs(row.strength - coef / np.sqrt(1 + coef ** 2)) < 0.05


def test_budget_rules():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.laplace(size=(500, 100)), columns=[f"v{i}" for i in range(100)])
    r = discover(X, mode="timeseries", n_bootstrap=0)
    assert r.config["tau_max"] <= 1
    assert r.failures["varlingam"].startswith("omitido: presupuesto (p·lags > ratio·T)")
    assert r.config["preselection"]


def test_time_limit():
    d = generate_static_dgp(n=300, p=5, seed=0)
    with pytest.raises(DiscoveryError) as ei:
        discover(d.data, n_bootstrap=3, budget=Budget(time_limit_s=0.001))
    fails = ei.value.failures
    assert set(fails) >= {"pc", "boss", "ges", "directlingam"}
    assert all(v.startswith("omitido") for v in fails.values())


def test_time_limit_reduces_replicas():
    d = generate_static_dgp(n=300, p=5, seed=0)
    r = discover(d.data, algorithms=["pc"], n_bootstrap=1000, budget=Budget(time_limit_s=0.2))
    assert 5 <= r.config["n_bootstrap_effective"]["pc"] < 1000
    assert any("tope de tiempo" in w for w in r.warnings)


def test_edge_scorer_hook():
    d = generate_static_dgp(n=500, p=5, seed=0)
    r = discover(d.data, algorithms=["pc"], n_bootstrap=0,
                 edge_scorers=[lambda e: pd.Series(0.3, index=e.index, name="novelty")])
    assert (r.edges.novelty == 0.3).all() and r.edges.llm_prior.isna().all()


def test_score_matrix_shape():
    r = discover(var2_data(), mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=0, tau_max=2)
    assert r.score_matrix("adjacency").shape == (4, 4, 3)
    assert r.score_matrix("directed").shape == (4, 4, 3)


def test_default_budget_has_no_time_limit_it99():
    """IT9-9: por defecto el resultado no depende del tiempo de reloj (determinismo)."""
    from causal_pipeline.api import Budget
    from causal_pipeline.benchmarks import level_h
    assert Budget().time_limit_s is None
    assert level_h.bench_budget(max_lag_param_ratio=0.5).time_limit_s is None

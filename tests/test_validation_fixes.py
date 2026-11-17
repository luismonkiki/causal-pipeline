"""Cambios VAL-n (informe de validación independiente): FDR, determinismo, modos y avisos."""
import numpy as np
import pandas as pd
import pytest

from causal_pipeline import discover
from causal_pipeline.discovery.algorithms import fdr_prune_graph


def _ar_indep(p=20, T=500, seed=1):
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.3, 0.9, p)
    X = np.zeros((T + 200, p)); E = rng.standard_normal((T + 200, p))
    for t in range(1, T + 200):
        X[t] = phi * X[t - 1] + E[t]
    return pd.DataFrame(X[200:], columns=[f"v{i}" for i in range(p)])


# ── VAL-1: FDR poda el grafo ─────────────────────────────

def test_fdr_prune_graph_unit():
    G = np.full((2, 2, 2), "", dtype="<U3")
    G[0, 1, 0], G[1, 0, 0] = "-->", "<--"
    G[0, 1, 1] = "-->"
    P = np.zeros((2, 2, 2)); P[1, 0, 0] = 0.5; P[0, 1, 1] = 0.02
    out = fdr_prune_graph(G, P, 0.01)
    assert out[0, 1, 0] == "" and out[1, 0, 0] == "" and out[0, 1, 1] == ""
    assert (G[0, 1, 0] == "-->")  # no modifica la entrada


def test_bh_qvalues_include_contemporaneous():
    from causal_pipeline.discovery.algorithms import bh_qvalues
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(0)
    N, L = 6, 3
    P = rng.uniform(size=(N, N, L))
    P[:, :, 0] = np.triu(P[:, :, 0], 1) + np.triu(P[:, :, 0], 1).T
    q = bh_qvalues(P)
    iu = np.triu_indices(N, 1)
    lag_mask = np.ones((N, N, L), bool); lag_mask[:, :, 0] = False
    vals = np.r_[P[:, :, 0][iu], P[lag_mask]]
    ref = multipletests(vals, method="fdr_bh")[1]
    got = np.r_[q[:, :, 0][iu], q[lag_mask]]
    np.testing.assert_allclose(got, ref)
    assert np.allclose(q[:, :, 0], q[:, :, 0].T)


def test_fdr_true_prunes_pcmci_edges():
    df = _ar_indep()
    kw = dict(mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=0, seed=0, tau_max=3,
              latent_check=False, split_halves=False)
    r0 = discover(df, **kw)
    r1 = discover(df, fdr=True, **kw)
    cross = lambda r: [e for e in r.per_algorithm["pcmciplus"].edges() if e.source != e.target]  # noqa: E731
    assert len(cross(r1)) < len(cross(r0))           # todas las cruzadas son falsas
    pm = r1.per_algorithm["pcmciplus"].meta["q_matrix"]
    idx = {v: i for i, v in enumerate(r1.variables)}
    for e in r1.per_algorithm["pcmciplus"].edges():  # todo lo que queda tiene q ≤ alpha
        assert pm[idx[e.source], idx[e.target], e.lag] <= 0.01
    # contemporáneas: tigramite no las corrige; aquí sí (criterio de 08_repro, p=60)
    assert not [e for e in cross(r1) if e.lag == 0]
    raw = r1.per_algorithm["pcmciplus"].meta["p_matrix"]
    off = ~np.eye(raw.shape[0], dtype=bool)
    assert (pm[:, :, 0][off] >= raw[:, :, 0][off] - 1e-12).all()
    assert (pm[:, :, 0][off] > raw[:, :, 0][off] + 1e-9).any()  # q > p también en lag 0


def test_fdr_true_prunes_bootstrap_replicas():
    df = _ar_indep()
    kw = dict(mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=3, seed=0, tau_max=3,
              latent_check=False, split_halves=False)
    f0 = discover(df, **kw).frequencies["pcmciplus"]
    f1 = discover(df, fdr=True, **kw).frequencies["pcmciplus"]
    off = ~np.eye(f0.shape[0], dtype=bool)[:, :, None].repeat(f0.shape[2], axis=2)
    assert f1[off].sum() < f0[off].sum()


def test_fdr_tabular_warns():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((300, 4)), columns=list("abcd"))
    r = discover(df, algorithms=["pc"], n_bootstrap=0, fdr=True)
    assert any("fdr=True solo afecta" in w for w in r.warnings)


# ── VAL-2: determinismo ──────────────────────────────────

def test_determinism_not_triggered_when_p_ge_n():
    df = pd.DataFrame(np.random.default_rng(0).standard_normal((50, 60)))
    r = discover(df, algorithms=["pc"], n_bootstrap=0, latent_check=False)
    assert not any("Dependencia determinista" in w for w in r.warnings)
    assert any("p ≥ n" in w for w in r.warnings)


def test_deterministic_variables_guard():
    from causal_pipeline.discovery.diagnostics import deterministic_variables
    X = np.random.default_rng(0).standard_normal((50, 60))
    assert deterministic_variables(X, [f"v{i}" for i in range(60)]) == {}
    Y = np.random.default_rng(1).standard_normal((300, 3)); Y = np.c_[Y, Y.sum(1)]
    assert set(deterministic_variables(Y, list("abcd"))) == set("abcd")


def test_determinism_skipped_with_few_dof():
    df = pd.DataFrame(np.random.default_rng(0).standard_normal((25, 20)))
    r = discover(df, algorithms=["pc"], n_bootstrap=0, latent_check=False)
    assert not any("Dependencia determinista" in w for w in r.warnings)
    assert any("Diagnóstico de determinismo omitido" in w for w in r.warnings)


def test_identity_names_aggregate_and_components():
    rng = np.random.default_rng(0)
    n = 400
    C, I, G, NX = rng.standard_normal((4, n)) + np.array([[5], [2], [3], [0]])
    df = pd.DataFrame({"C": C, "I": I, "G": G, "NX": NX, "Y": C + I + G + NX})
    r = discover(df, algorithms=["ges"], n_bootstrap=0, latent_check=False)
    w = [x for x in r.warnings if "Dependencia determinista" in x]
    assert w and "Y parece el agregado" in w[0] and "componentes: C, I, G, NX" in w[0]


# ── VAL-3: cambios de modo explícitos ────────────────────

def test_auto_timeseries_mode_warns():
    df = _ar_indep(p=3, T=200)
    df.index = pd.date_range("2000-01-01", periods=len(df), freq="D")
    r = discover(df, algorithms=["pcmciplus"], n_bootstrap=0, tau_max=1,
                 latent_check=False, split_halves=False)
    assert r.mode == "timeseries" and "automáticamente" in r.config["mode_reason"]
    assert any("modo series elegido automáticamente" in w for w in r.warnings)


def test_discrete_mode_warns():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.integers(1, 6, size=(300, 3)), columns=["a", "b", "c"])
    r = discover(df, algorithms=["pc"], n_bootstrap=0, latent_check=False)
    assert r.config["discrete"] and "DISCRETOS" in r.config["mode_reason"]
    assert any("Modo discreto activado automáticamente" in w for w in r.warnings)


# ── VAL-4: confusores ocultos señalados ──────────────────

def test_latent_confounder_flagged():
    rng = np.random.default_rng(0)
    n = 3000
    w1, w2, L = rng.standard_normal((3, n))
    df = pd.DataFrame({"W1": w1, "W2": w2,
                       "X": 0.8 * w1 + 0.8 * L + rng.standard_normal(n),
                       "Y": 0.8 * w2 + 0.8 * L + rng.standard_normal(n)})
    r = discover(df, n_bootstrap=5, seed=0)
    row = r.edges[r.edges.source.isin(["X", "Y"]) & r.edges.target.isin(["X", "Y"])].iloc[0]
    assert row.in_consensus and row.pag_mark == "<->" and row.confusor_check == "indicado"
    assert any("NO descarta confusores" in w for w in r.warnings)
    # REV4-1: sin evaluación nunca se sugiere «sin confusor»
    assert (r.edges.loc[r.edges.pag_mark.isin(["", "n/a"]), "confusor_check"] == "no_evaluado").all()
    off = discover(df, n_bootstrap=5, seed=0, latent_check=False)
    assert (off.edges.pag_mark == "n/a").all() and (off.edges.confusor_check == "no_evaluado").all()
    assert any("no se ejecutó" in w for w in off.warnings)


# ── VAL-5: quiebre de régimen y estacionalidad ───────────

def _var_flip(T=600, flip=True, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((T, 3))
    for t in range(1, T):
        s = -1.0 if (flip and t >= T // 2) else 1.0
        X[t, 0] = 0.5 * X[t - 1, 0] + rng.standard_normal()
        X[t, 1] = 0.5 * X[t - 1, 1] + s * 0.7 * X[t - 1, 0] + rng.standard_normal()
        X[t, 2] = 0.5 * X[t - 1, 2] + s * 0.7 * X[t - 1, 1] + rng.standard_normal()
    return pd.DataFrame(X, columns=["a", "b", "c"])


def test_split_halves_warns_on_regime_break():
    kw = dict(mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=5, tau_max=2, seed=0,
              latent_check=False)
    r = discover(_var_flip(flip=True), **kw)
    assert any("cambio de régimen" in w for w in r.warnings)
    assert r.edges.half_agreement.notna().all()
    r0 = discover(_var_flip(flip=False), **kw)
    assert not any("cambio de régimen" in w for w in r0.warnings)


def _seasonal(T=300, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    cols = {}
    for i in range(3):
        e = rng.standard_normal(T); x = np.zeros(T)
        for k in range(1, T):
            x[k] = 0.3 * x[k - 1] + e[k]
        cols[f"S{i}"] = 2.0 * np.sin(2 * np.pi * t / 12 + 0.2 * i) + x
    return pd.DataFrame(cols, index=pd.period_range("1995-01", periods=T, freq="M"))


def test_seasonality_warning_and_deseasonalize():
    kw = dict(algorithms=["pcmciplus"], n_bootstrap=5, seed=0, latent_check=False, split_halves=False)
    r = discover(_seasonal(), **kw)
    assert any("Posible estacionalidad (periodo 12)" in w for w in r.warnings)
    c = r.edges[r.edges.in_consensus & (r.edges.source != r.edges.target)]
    assert len(c) > 0                                      # sin tratar: aristas espurias
    r2 = discover(_seasonal(), deseasonalize=True, **kw)
    c2 = r2.edges[r2.edges.in_consensus & (r2.edges.source != r2.edges.target)]
    assert len(c2) == 0
    with pytest.raises(ValueError, match="deseasonalize"):
        discover(_seasonal().reset_index(drop=True), mode="timeseries", deseasonalize=True, **kw)


# ── VAL-6 (C): datos multiplicativos ─────────────────────

def test_multiplicative_warning():
    rng = np.random.default_rng(0)
    K, L = rng.lognormal(0, 1, (2, 800))
    df = pd.DataFrame({"K": K, "L": L, "Q": K ** 0.4 * L ** 0.6 * rng.lognormal(0, 0.2, 800)})
    r = discover(df, algorithms=["pc"], n_bootstrap=0, latent_check=False)
    assert any("logaritmos" in w for w in r.warnings)
    r2 = discover(np.log(df), algorithms=["pc"], n_bootstrap=0, latent_check=False)
    assert not any("logaritmos" in w for w in r2.warnings)


def test_empty_edge_table_keeps_columns():
    rng = np.random.default_rng(4)
    df = pd.DataFrame(np.cumsum(rng.standard_normal((500, 2)), axis=0), columns=["a", "b"])
    r = discover(df, mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=10, transform="diff",
                 seed=4, fdr=True)
    assert len(r.edges) == 0 and r.edges["in_consensus"].dtype == bool
    c = r.edges[r.edges.in_consensus]
    assert "source" in c.columns


# ── REV4 ─────────────────────────────────────────────────

@pytest.mark.parametrize("mark,state", [("-->", "descartado"), ("<--", "descartado"),
                                        ("<->", "indicado"), ("o->", "no_descartado"),
                                        ("<-o", "no_descartado"), ("o-o", "no_descartado"),
                                        ("x-x", "no_descartado"), ("", "no_evaluado"),
                                        ("n/a", "no_evaluado")])
def test_confusor_check_mapping(mark, state):
    from causal_pipeline.discovery.checks import confusor_check
    assert confusor_check(mark) == state


def test_p_and_q_values_labelled():
    df = _ar_indep(p=6)
    kw = dict(mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=0, seed=0, tau_max=2,
              latent_check=False, split_halves=False)
    r0 = discover(df, **kw)
    r1 = discover(df, fdr=True, **kw)
    assert r0.config["p_value_kind"] == "p" and r0.config["q_value_kind"] is None
    assert r0.edges.q_value.isna().all()
    assert r1.config["q_value_kind"] == "q_bh"
    rows = r1.edges[r1.edges.freq_pcmciplus > 0]
    assert rows.q_value.notna().all() and (rows.q_value >= rows.p_value - 1e-12).all()
    pd.testing.assert_series_equal(r0.edges.set_index(["source", "target", "lag"]).p_value.sort_index()
                                   .loc[rows.set_index(["source", "target", "lag"]).index],
                                   rows.set_index(["source", "target", "lag"]).p_value, check_names=False)


@pytest.mark.parametrize("freq,period", [("min", None), ("h", None), ("D", None), ("W", None),
                                         ("MS", 12), ("ME", 12), ("QS", 4), ("QE", 4)])
def test_season_period_by_offset(freq, period):
    from causal_pipeline.discovery.checks import season_period_from_index
    assert season_period_from_index(pd.date_range("2000", periods=50, freq=freq)) == period


def test_identity_ambiguous_aggregate():
    from causal_pipeline.discovery.diagnostics import describe_identities
    rng = np.random.default_rng(0)
    C, I = rng.standard_normal((2, 300)) + 3
    msg = describe_identities(pd.DataFrame({"C": C, "I": I, "D": 2 * C - I}), ["C", "I", "D"])[0]
    assert "posible agregado" in msg and "otras formas" in msg and "parece el agregado" not in msg


def test_halves_failure_warned(monkeypatch):
    from causal_pipeline.discovery import algorithms
    real = algorithms.run_pcmciplus
    calls = {"n": 0}

    def flaky(X, names, ctx):
        calls["n"] += 1
        if calls["n"] == 3:  # 1 = completa, 2 = mitad 1, 3 = mitad 2
            raise RuntimeError("falla mitad")
        return real(X, names, ctx)
    monkeypatch.setattr(algorithms, "run_pcmciplus", flaky)
    r = discover(_var_flip(), mode="timeseries", algorithms=["pcmciplus"], n_bootstrap=0, tau_max=2,
                 latent_check=False, split_halves=True)
    assert any("pcmciplus@mitad2 falló" in w and "falla mitad" in w for w in r.warnings)

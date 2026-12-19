"""Rediseño, iteración 8a: R51, R57, R53, R54, R65 y R52′ (nombres fijos de REDISENO §5.1).

Los DGP de factores siguen §2.1 (p = 30, T = 1000, ruido t5): ``hgen.factor_var`` (latente en
k series) y ``hgen.hub_var`` (hub observado X0 → X1..X9, sin latente). Los tests rápidos usan
pocas réplicas; las versiones largas llevan ``@pytest.mark.slow``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import causal_pipeline.api as api
from causal_pipeline import factors as F
from causal_pipeline import generate_hypotheses
from causal_pipeline import hypotheses as hyp
from causal_pipeline import sensitivity as sens
from causal_pipeline.benchmarks import hgen

TAU = 2
FAST = dict(n_bootstrap=3, algorithms=["pc", "ges"], latent_check=False)


# ── Utilidades: D falso (consenso fijado a mano) ─────────

EDGE_COLS = ["source", "target", "lag", "edge_type", "adjacency_freq", "directed_stability",
             "half_agreement", "pag_mark", "confusor_check", "novelty", "llm_prior", "strength",
             "prior_status", "flags", "algorithms", "in_consensus"]


def _edges(rows):
    out = []
    for r in rows:
        s, t, lag, et = r[:4]
        algs = r[4] if len(r) > 4 else "pcmciplus"
        out.append(dict(source=s, target=t, lag=int(lag), edge_type=et, adjacency_freq=0.9,
                        directed_stability=0.9, half_agreement=np.nan, pag_mark="n/a",
                        confusor_check="no_evaluado", novelty=np.nan, llm_prior=np.nan,
                        strength=np.nan, prior_status="", flags="", algorithms=algs,
                        in_consensus=True))
    return pd.DataFrame(out, columns=EDGE_COLS)


def _fake_discover(monkeypatch, rows, tau_max=TAU, mode="timeseries"):
    """Sustituye ``discover`` por un D con el consenso indicado (sin correr algoritmos)."""
    calls = []

    def fake(data, **kw):
        calls.append(len(data))
        cfg = {"tau_max": tau_max, "tau_max_requested": tau_max, "block_length": 0,
               "transform": "none", "min_stability": 0.8}
        return api.DiscoveryResult(edges=_edges(rows), consensus=None, per_algorithm={},
                                   frequencies={}, diagnostics={}, warnings=[], failures={},
                                   config=cfg, timings={}, mode=mode,
                                   variables=[str(c) for c in data.columns])
    monkeypatch.setattr(api, "discover", fake)
    return calls


# ── R51 ──────────────────────────────────────────────────

@pytest.mark.parametrize("et,lag,prior,flags,algs,expected", [
    ("-->", 1, "", "", "pcmciplus", "tiempo"),
    ("-->", 0, "", "", "pc;ges", "cpdag"),
    ("-->", 0, "", "", "directlingam", "lingam"),
    ("-->", 0, "", "", "varlingam", "lingam"),
    ("-->", 0, "required", "", "pc", "prior"),
    ("-->", 0, "", "oriented_by_prior", "pc", "prior"),
    ("---", 0, "", "", "pc", "ninguna"),
    ("o-o", 0, "", "", "pc", "ninguna"),
    ("x-x", 0, "", "", "pc", "ninguna"),
    ("<->", 0, "", "", "pc", "ninguna"),
    ("o->", 0, "", "", "pc", "ninguna"),
])
def test_direction_basis_rules(et, lag, prior, flags, algs, expected):
    assert hyp.direction_basis(et, lag, prior, flags, algs) == expected


def test_direction_basis_lingam_needs_same_orientation():
    """L6: ``lingam`` solo si algún LiNGAM orienta la arista como la tabla agregada."""
    from causal_pipeline.graph import CausalGraph, Edge
    g_same = CausalGraph(["a", "b"], [Edge("a", "b")])
    g_rev = CausalGraph(["a", "b"], [Edge("b", "a")])
    assert hyp.lingam_orientation_agrees({"directlingam": g_same}, "a", "b") is True
    assert hyp.lingam_orientation_agrees({"directlingam": g_rev, "pc": g_same}, "a", "b") is False
    assert hyp.lingam_orientation_agrees({"pc": g_same}, "a", "b") is None
    assert hyp.direction_basis("-->", 0, algorithms="pc;directlingam", lingam_agrees=False) == "cpdag"
    assert hyp.direction_basis("-->", 0, algorithms="pc;directlingam", lingam_agrees=True) == "lingam"
    assert hyp.direction_basis("-->", 0, algorithms="pc", lingam_agrees=True) == "cpdag"


def _s01_chain(seed, n=2000):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=n)
    B = 0.8 * A + rng.normal(size=n)
    C = 0.7 * B + rng.normal(size=n)
    D = 0.6 * C + rng.normal(size=n)
    return pd.DataFrame(dict(D=D, C=C, B=B, A=A))  # orden de columnas opuesto al causal


def test_undirected_no_arrow():
    """R51 (DGP de s01): cadena gaussiana con columnas invertidas; toda fila no ``-->`` tiene
    texto sin flecha y base ``ninguna``; la cadena gaussiana no tiene v-estructuras, así que
    ninguna fila llega a la clase 1 o 3 con flecha sin base identificadora."""
    n_undirected = 0
    for seed in range(2):
        h = generate_hypotheses(_s01_chain(seed), mode="tabular", seed=seed, n_bootstrap=10,
                                latent_check=False).hypotheses
        assert len(h)
        nd = h[h.edge_type != "-->"]
        n_undirected += len(nd)
        assert (nd.direction_basis == "ninguna").all()
        assert not nd.hypothesis_text.str.contains("→").any()
        assert nd.hypothesis_text.str.contains("dirección no identificada").all()
        assert (nd.eje_B == "ninguna").all() and nd.clase.isin([2, 4, 5]).all()
        d = h[h.edge_type == "-->"]
        assert (d.direction_basis != "ninguna").all()
    assert n_undirected > 0  # el DGP produce aristas no dirigidas: el test no es vacuo


# ── R57 ──────────────────────────────────────────────────

def _collider(seed, n=2000):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    t = rng.normal(size=n)
    c = 0.8 * s + 0.8 * t + rng.normal(size=n)
    return pd.DataFrame(dict(s=s, t=t, c=c))


def test_collider_misoriented(monkeypatch):
    """Verdad s → c ← t; D forzado a c → t y s — t. Sin R57 (solo pa_D(t)) el p es ~0.

    Con R57, p_conf es el p de s ⟂ t (nula verdadera): P(p_conf ≥ 0.05) = 0.95 por semilla, de
    modo que «≥ 9/10» falla por azar con probabilidad 0.09. Se usan 20 semillas y ≥ 17/20
    (P(fallo) ≈ 0.016 si la lógica es correcta).
    """
    _fake_discover(monkeypatch, [("c", "t", 0, "-->", "pc"), ("s", "t", 0, "---", "pc")],
                   mode="tabular")
    ok, old, rep = 0, 0, 0
    for seed in range(20):
        h = generate_hypotheses(_collider(seed), mode="tabular", seed=seed).hypotheses
        row = h[(h.source == "s") & (h.target == "t")].iloc[0]
        old += row.confirm_p < 1e-6   # diseño único de R37 (condiciona en el colisor)
        ok += row.dep_p >= 0.05
        rep += row.eje_A == "replicada"
    assert old == 20 and ok >= 17 and rep <= 3


def test_iu_designs_series_contemporaneous_parents():
    par = {1: {(2, 0), (0, 1)}, 0: set()}
    ds = hyp.iu_designs(0, 1, 1, par, "timeseries", 2)
    assert len(ds) == 2 and (2, 0) in ds[0].z and (2, 0) not in ds[1].z
    assert set(ds[0].z) - {(2, 0)} == set(ds[1].z)
    assert len(hyp.iu_designs(0, 1, 1, {1: {(0, 1)}}, "timeseries", 2)) == 1


# ── R53 ──────────────────────────────────────────────────

def _retro(seed, T=1000):
    """DGP ``retro`` de s04: Xa(t−1)→Xb (0.3) y Xb(t−1)→Xa (0.3), ruido Laplace."""
    rng = np.random.default_rng(seed)
    N = T + 300
    e = rng.laplace(size=(N, 3)) / np.sqrt(2)
    X = np.zeros((N, 3))
    for t in range(1, N):
        X[t, 0] = 0.5 * X[t - 1, 0] + 0.3 * X[t - 1, 1] + e[t, 0]
        X[t, 1] = 0.5 * X[t - 1, 1] + 0.3 * X[t - 1, 0] + e[t, 1]
        X[t, 2] = 0.5 * X[t - 1, 2] + e[t, 2]
    return hgen.ts_frame(X[300:]).rename(columns={"X0": "Xa", "X1": "Xb", "X2": "W"})


RETRO_D = [("Xa", "Xb", 1, "-->"), ("Xb", "Xa", 1, "-->"), ("Xa", "Xa", 1, "-->"),
           ("Xb", "Xb", 1, "-->"), ("W", "W", 1, "-->")]


def test_feedback_not_penalized(monkeypatch):
    """R53: con retroalimentación verdadera (T_C = 500, 10 semillas) la clase y los ejes de
    s→t son idénticos con el adelanto activo o apagado; ``retroalimentacion`` en ≥ 9/10."""
    _fake_discover(monkeypatch, RETRO_D, tau_max=3)
    flagged = 0
    for seed in range(10):
        df = _retro(seed)
        kw = dict(mode="timeseries", seed=seed, n_placebo=19)
        on = generate_hypotheses(df, **kw).hypotheses
        off = generate_hypotheses(df, lead_horizons=(), **kw).hypotheses
        a = on[(on.source == "Xa") & (on.target == "Xb")].iloc[0]
        b = off[(off.source == "Xa") & (off.target == "Xb")].iloc[0]
        assert (a.clase, a.eje_A, a.eje_B, a.eje_C) == (b.clase, b.eje_A, b.eje_B, b.eje_C)
        assert a.clase == 3 and np.isnan(b.reverse_granger_p)
        assert a.reverse_granger_p == a.placebo_lead_p
        flagged += "retroalimentacion" in a["flags"]
        if "retroalimentacion" in a["flags"]:
            assert "retroalimentación" in a.hypothesis_text  # informativo, en el texto
    assert flagged >= 9


def test_symmetric_signature_demotes_one_place():
    H = pd.DataFrame(dict(clase=[3, 3, 3], effect_adj_k1=[0.9, 0.5, 0.1],
                          effect_confirm=[1, 1, 1], adjacency_freq=[1, 1, 1],
                          source=["a", "b", "c"], target=["x", "y", "z"], lag=[1, 1, 1],
                          flags=["firma_simetrica", "", ""]))
    out = hyp._rank(H)
    assert list(out.source) == ["b", "a", "c"] and set(out.clase) == {3}


# ── R54 ──────────────────────────────────────────────────

def test_sensitivity_golden():
    """Valores de PySensemakr 0.0.8 (INFORME_TEORICO, R54), ± 1e-4."""
    assert sens.robustness_value(4, 500, q=1, alpha=0.05) == pytest.approx(0.086892, abs=1e-4)
    assert sens.robustness_value(10, 240, alpha=0.05) == pytest.approx(0.400972, abs=1e-4)
    assert sens.robustness_value(2, 240, alpha=0.05) == pytest.approx(0.001673, abs=1e-4)
    assert sens.robustness_value(4, 500) == pytest.approx(0.163600, abs=1e-4)
    r2dz, r2yz = sens.partial_r2_bounds(0.1, 0.2, 1, 1)
    assert r2dz == pytest.approx(0.111111, abs=1e-4) and r2yz == pytest.approx(0.3125, abs=1e-4)
    assert sens.adjusted_estimate(0.30, 0.05, 400, 0.111111, 0.3125) == pytest.approx(0.102358, abs=1e-4)
    assert sens.adjusted_se(0.05, 400, 0.111111, 0.3125) == pytest.approx(0.044028, abs=1e-4)


def test_rv_alpha_branch_by_hand():
    """Rama f_q > 1/f_c de RV_{q,α} (no la cubren los valores de referencia): t = 60, gl = 100."""
    fq = 60 / np.sqrt(100)
    fc = abs(stats.t.ppf(0.025, 99)) / np.sqrt(99)
    assert fq > 1 / fc
    assert sens.robustness_value(60, 100, alpha=0.05) == pytest.approx((fq ** 2 - fc ** 2) / (1 + fq ** 2),
                                                                     abs=1e-9)
    fqa = fq - fc  # la otra fórmula da un valor distinto en el 5.º decimal
    assert abs(sens.robustness_value(60, 100, alpha=0.05)
               - 0.5 * (np.sqrt(fqa ** 4 + 4 * fqa ** 2) - fqa ** 2)) > 1e-5


def test_sensitivity_benchmark_by_hand():
    """Caso calculado a mano con statsmodels: la referencia es la covariable con mayor R²
    parcial con s; efecto y t ajustados por las fórmulas cerradas."""
    import statsmodels.api as sm
    rng = np.random.default_rng(5)
    n = 800
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    x = 0.6 * z1 + 0.2 * z2 + rng.normal(size=n)
    y = 0.3 * x + 0.4 * z1 + 0.3 * z2 + rng.normal(size=n)
    Z = np.column_stack([z1, z2])
    out = sens.edge_sensitivity(y, x, Z, [0, 1], ["z1", "z2"])
    ys, xs = (y - y.mean()) / y.std(), (x - x.mean()) / x.std()
    fy = sm.OLS(ys, sm.add_constant(np.column_stack([xs, Z]))).fit()
    fx = sm.OLS(xs, sm.add_constant(Z)).fit()
    dof = int(fy.df_resid)
    r2dxj = fx.tvalues[1] ** 2 / (fx.tvalues[1] ** 2 + fx.df_resid)
    r2yxj = fy.tvalues[2] ** 2 / (fy.tvalues[2] ** 2 + dof)
    r2dz = r2dxj / (1 - r2dxj)
    r2zxj = r2dxj ** 2 / ((1 - r2dxj) ** 2)
    r2yz = ((1 + np.sqrt(r2zxj)) / np.sqrt(1 - r2zxj)) ** 2 * r2yxj / (1 - r2yxj)
    b, se = fy.params[1], fy.bse[1]
    bias = se * np.sqrt(dof * r2yz * r2dz / (1 - r2dz))
    se_adj = se * np.sqrt((1 - r2yz) / (1 - r2dz) * dof / (dof - 1))
    fq = abs(fy.tvalues[1]) / np.sqrt(dof)
    assert out["bench_var"] == "z1"
    assert out["rv"] == pytest.approx(0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2), rel=1e-9)
    assert out["effect_adj_k1"] == pytest.approx(b - bias, rel=1e-9)
    assert out["t_adj_k1"] == pytest.approx((b - bias) / se_adj, rel=1e-9)
    assert out["robust_k1"] == bool((b - bias) / se_adj > stats.t.ppf(0.975, dof - 1))


def test_text_reports_rv(monkeypatch):
    _fake_discover(monkeypatch, RETRO_D, tau_max=3)
    h = generate_hypotheses(_retro(0), mode="timeseries", n_placebo=19).hypotheses
    c3 = h[h.clase == 3]
    assert len(c3) and c3.hypothesis_text.str.contains("anularía").all()
    assert c3.rv.between(0, 1).all() and (c3.rv_a05 <= c3.rv).all()


# ── R65: factores pervasivos ─────────────────────────────

def _factor_classes(X, links, edges, *, use_factors=True, guard=True, tau=TAU):
    """Clase de cada arista con padres observados oráculo (MCI), D = 1.ª mitad, C = 2.ª."""
    nD = len(X) // 2
    D, C = X[:nD], X[nD + tau:]
    Xd, Xc = (D - D.mean(0)) / D.std(0), (C - C.mean(0)) / C.std(0)
    names = [f"X{i}" for i in range(X.shape[1])]
    fm = F.estimate_factors(Xd, names, tau, guard=guard) if use_factors else None
    par: dict[int, set] = {}
    for (i, j, lag) in links:
        par.setdefault(j, set()).add((i, lag))
    rows = []
    for (s, t, lag) in edges:
        o = hyp._axis_inputs(Xc, Xd, fm, names, s, t, lag, par, "timeseries", tau)
        o.update(flags="", direction_basis="tiempo", effect_confirm=np.nan)
        rows.append(o)
    H = hyp._axes(pd.DataFrame(rows), 0.05, fm)
    return H, fm


def _latent_rates(k, seeds, **kw):
    spur, true, cls2 = [], [], []
    for s in seeds:
        df, links, loaded = hgen.factor_var(s, k=k)
        sp = [(i, j, 1) for i in loaded for j in loaded if i != j]
        tr = [(21, 20, 1), (0, 22, 1)]
        H, _ = _factor_classes(df.to_numpy(), links, sp + tr, **kw)
        c = H.clase.to_numpy()
        spur.append(np.isin(c[:len(sp)], [1, 3]).mean())
        cls2.append((c[:len(sp)] == 2).mean())
        true.append(np.isin(c[len(sp):], [1, 3]).mean())
    return float(np.mean(spur)), float(np.mean(true)), float(np.mean(cls2))


def test_factor_removes_spurious():
    """k = 10: espurias entre series cargadas en las clases 1/3 ≤ 0.20; verdaderas ≥ 0.95
    (incluida X0 → X22, con la fuente cargada en el factor). Sin factores, las espurias pasan."""
    spur, true, cls2 = _latent_rates(10, range(3))
    assert spur <= 0.20 and true >= 0.95 and cls2 >= 0.70
    spur0, true0, _ = _latent_rates(10, range(2), use_factors=False)
    assert spur0 >= 0.6 and true0 >= 0.95   # el DGP sí genera espurias replicadas


def test_factor_k4():
    spur, true, _ = _latent_rates(4, range(3))
    assert spur <= 0.20 and true >= 0.95


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_factor_hub_guard(lag):
    """Hub observado X0 → X1..X9 (rezago 0, 1, 2), sin latente: la guardia no declara F1 y las
    aristas del hub quedan en la clase 3 (≥ 0.95). Sin la guardia aparece un «factor» falso y
    las aristas pasarían a «descartada[factores]» (clase 1 bajo un supuesto falso)."""
    rates, fake = [], 0
    for s in range(3):
        df, links = hgen.hub_var(s, lag=lag)
        hub = [(0, j, lag) for j in range(1, 10)]
        H, fm = _factor_classes(df.to_numpy(), links, hub)
        assert fm.k == 0, fm.reason
        if lag == 0:
            assert fm.dominant is not None and fm.dominant["series"] == "X0"
        rates.append(np.isin(H.clase, [1, 3]).mean())
        assert (H.clase[np.isin(H.clase, [1, 3])] == 3).all()
        _, fm_ng = _factor_classes(df.to_numpy(), links, hub[:1], guard=False)
        fake += fm_ng.k > 0
    assert np.mean(rates) >= 0.95 and fake == 3


def test_factor_guard_strong_latent_not_hub():
    """Un latente con cargas fuertes (|corr| con una serie > umbral de dominancia) NO se toma
    por hub: el resto de las innovaciones cargadas no es esférico (Bartlett)."""
    for s in range(2):
        df, _, _ = hgen.factor_var(s, k=4, lam=(1.5, 2.5))
        X = df.to_numpy()[:500]
        fm = F.estimate_factors((X - X.mean(0)) / X.std(0), [f"X{i}" for i in range(30)], TAU)
        assert fm.k >= 1 and fm.dominant is None, fm.reason


def test_factor_none_for_independent_and_small_p():
    X = hgen.ar1_independent(0, p=30, T=500).to_numpy()
    assert F.estimate_factors((X - X.mean(0)) / X.std(0), list(range(30)), TAU).k == 0
    df, _, _ = hgen.factor_var(0, k=4)
    X = df.to_numpy()[:, :8]
    fm = F.estimate_factors((X - X.mean(0)) / X.std(0), list(range(8)), TAU)
    assert fm.k == 0 and "p=8" in fm.reason


def test_factor_criteria():
    eig = np.array([6.0, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7])
    assert F.ahn_horenstein_k(eig, 8) == (1, pytest.approx(4.0))
    eig2 = np.r_[6.0, 5.0, np.ones(28)]
    assert F.ahn_horenstein_k(eig2, 8)[0] == 2
    assert F.bai_ng_k(eig2, 500, 8) == 2
    assert F.bai_ng_k(np.ones(30), 500, 8) == 0


def test_factor_scores_exclude_target():
    """F(t) no contiene al objetivo (ni a sus hijos contemporáneos de D): con k = 4, incluirlo
    atenúa la arista verdadera X25 → X3 (X3 cargada, X25 no) a ~0.65–0.72 del efecto sin
    factores (no confundido); excluyéndolo, ≥ 0.85."""
    assert hyp.factor_exclusion(3, {5: {(3, 0)}, 3: {(1, 1)}, 7: {(3, 1)}}) == (3, 5)
    # L4: cierre transitivo de los descendientes contemporáneos (3 → 5 → 6 → 8), no los rezagados
    assert hyp.factor_exclusion(3, {5: {(3, 0)}, 6: {(5, 0)}, 8: {(6, 0)}, 9: {(8, 1)}}) == (3, 5, 6, 8)
    for lag in (0, 1):
        ratios = []
        for seed in range(4):
            df, links, _ = hgen.factor_var(seed, k=4)
            X = df.to_numpy().copy()
            X[lag:, 3] += 0.4 * X[:len(X) - lag, 25]
            links = {**links, (25, 3, lag): 0.4}
            H, fm = _factor_classes(X, links, [(25, 3, lag)])
            assert fm.k >= 1 and H.clase.iloc[0] == 1
            C = X[len(X) // 2 + TAU:]
            Xc = (C - C.mean(0)) / C.std(0)
            par: dict[int, set] = {}
            for (i, j, lg) in links:
                par.setdefault(j, set()).add((i, lg))
            y, x, Z, _ = hyp.confirm_design(25, 3, lag, par, "timeseries", TAU).build(Xc)
            ratios.append(H.effect_factores.iloc[0] / hyp._std_coef(y, x, Z))
        assert np.mean(ratios) >= 0.85, ratios


def test_bench_var_is_observed_with_factors():
    """L3 (R54): con F1, la covariable de referencia es una serie OBSERVADA, nunca un puntaje
    de factor (que contiene a s); las columnas de factor se llaman F1*(t−ℓ)."""
    df, links, loaded = hgen.factor_var(0, k=10)
    H, fm = _factor_classes(df.to_numpy(), links, [(0, 22, 1), (21, 20, 1), (1, 2, 1)])
    assert fm.k >= 1
    assert not H.bench_var.astype(str).str.contains(r"\*|^F\d", regex=True).any(), H.bench_var.tolist()
    names = [f"X{i}" for i in range(30)]
    assert hyp._spec_name(30, 0, names, 1) == "F1*" and hyp._spec_name(31, 2, names, 1) == "F1*(t−2)"


def test_factor_pipeline_wiring(monkeypatch):
    """De punta a punta (D falso con las espurias en el consenso): con factores las espurias
    entre cargadas pasan a la clase 2 y X0 → X22 queda en la clase 1; con ``factors=False``
    las espurias quedan en la clase 3."""
    df, links, loaded = hgen.factor_var(1, k=10)
    rows = [(f"X{i}", f"X{j}", 1, "-->") for i in loaded[:5] for j in loaded[:5] if i != j]
    rows += [("X21", "X20", 1, "-->"), ("X0", "X22", 1, "-->")]
    rows += [(f"X{i}", f"X{i}", 1, "-->") for i in range(30)]
    _fake_discover(monkeypatch, rows)
    kw = dict(mode="timeseries", n_placebo=9)
    r = generate_hypotheses(df, **kw)
    h = r.hypotheses
    assert r.config["factors"]["k"] >= 1
    key = ["source", "target", "lag"]
    lo = [f"X{i}" for i in loaded]
    sp = h[h.source.isin(lo) & h.target.isin(lo)].sort_values(key).reset_index(drop=True)
    tr = h[(h.source == "X0") & (h.target == "X22")].iloc[0]
    rep = sp.eje_A == "replicada"
    assert rep.sum() >= 5                       # hay espurias replicadas sin ajustar
    assert (sp[rep].clase == 2).mean() >= 0.8 and not sp.clase.isin([1, 3]).mean() > 0.2
    assert tr.clase == 1 and tr.eje_C == "descartada[factores]"
    assert "pervasivo" in tr.hypothesis_text
    assert (sp[sp.clase == 2].eje_C == "indicada[factores]").all()
    h0 = generate_hypotheses(df, factors=False, **kw).hypotheses
    sp0 = h0[h0.source.isin(lo) & h0.target.isin(lo)].sort_values(key).reset_index(drop=True)
    # M1: con F1, el eje A usa p_A = min(1, 2·min(p_sin, p_con)); sin F1, p_A = dep_p
    pa = np.minimum(1, 2 * np.fmin(h.dep_p, h.dep_p_factores))
    assert np.allclose(h.dep_p_A, pa, equal_nan=True)
    assert np.allclose(h0.dep_p_A, h0.dep_p, equal_nan=True)
    rep0 = sp0.eje_A == "replicada"
    assert (sp0[rep0].clase == 3).all() and (h0.eje_C == "no_distinguible").all()
    # la columna deprecada sigue existiendo y no depende de los factores
    pd.testing.assert_series_equal(
        h.sort_values(["source", "target"]).evidence_level.reset_index(drop=True),
        h0.sort_values(["source", "target"]).evidence_level.reset_index(drop=True))


@pytest.mark.slow
def test_factor_rates_long():
    """Versión larga (20 réplicas) de los tres criterios de R65."""
    spur, true, _ = _latent_rates(10, range(20))
    assert spur <= 0.20 and true >= 0.95
    spur, true, _ = _latent_rates(4, range(20))
    assert spur <= 0.20 and true >= 0.95
    for lag in (0, 1, 2):
        r = []
        for s in range(20):
            df, links = hgen.hub_var(s, lag=lag)
            H, _ = _factor_classes(df.to_numpy(), links, [(0, j, lag) for j in range(1, 10)])
            r.append(np.isin(H.clase, [1, 3]).mean())
        assert np.mean(r) >= 0.95


# ── R52′: ejes y clases ──────────────────────────────────

def _one_sided_from_z(z, sigma, dof=400):
    r = np.tanh(z / np.sqrt(dof))
    return np.array([hyp.one_sided_p(ri, dof, si) for ri, si in zip(r, sigma)])


def test_one_sided_power():
    p_bil = 2 * stats.norm.sf(3.0)
    r = np.tanh(3.0 / np.sqrt(400))
    assert hyp.one_sided_p(r, 400, +1) == pytest.approx(p_bil / 2, rel=1e-9)
    assert hyp.one_sided_p(r, 400, -1) == pytest.approx(1 - p_bil / 2, rel=1e-9)
    assert hyp.one_sided_p(r, 400, np.nan) == 1.0


def test_fdr_axis_A():
    """500 réplicas, 30 nulas z ~ N(0,1) y 10 no nulas z ~ N(4,1): FDR del eje A ≤ 0.05 + 2 ES;
    con el signo de D invertido en el 60 % de las no nulas, se rechazan ≤ 5 % de ellas."""
    rng = np.random.default_rng(0)
    fdp, inv_rej, pow_ok = [], [], []
    for _ in range(500):
        z = np.r_[rng.normal(size=30), rng.normal(4, 1, size=10)]
        sig = np.r_[rng.choice([-1, 1], 30), np.ones(10)]
        lab, _ = hyp.axis_A(_one_sided_from_z(z, sig), [""] * 40, 0.05)
        rej = np.array([a == "replicada" for a in lab])
        fdp.append(rej[:30].sum() / max(rej.sum(), 1))
        pow_ok.append(rej[30:].mean())
        sig2 = sig.copy()
        flip = rng.choice(10, 6, replace=False)
        sig2[30 + flip] = -1
        lab2, _ = hyp.axis_A(_one_sided_from_z(z, sig2), [""] * 40, 0.05)
        inv_rej.extend([lab2[30 + i] == "replicada" for i in flip])
    fdr, se = np.mean(fdp), np.std(fdp) / np.sqrt(len(fdp))
    assert fdr <= 0.05 + 2 * se
    assert np.mean(inv_rej) <= 0.05
    assert np.mean(pow_ok) >= 0.7


def test_axis_A_artefacts_and_iu():
    p = np.array([1e-12, 1e-12, 1e-12, 0.5, np.nan])
    lab, q = hyp.axis_A(p, ["determinista", "", "prior+estacional", "", ""], 0.05)
    assert lab == ["artefacto[determinista]", "replicada", "artefacto[prior+estacional]",
                   "no_replicada", "no_replicada"]
    assert np.isnan(q[0]) and np.isnan(q[2]) and np.isnan(q[4])
    # BY solo sobre la familia no artefacto: 2 pruebas
    assert q[1] == pytest.approx(min(1, 1e-12 * 2 * 1.5 / 1), rel=1e-6)


# 3 valores de A × 2 de B (con/sin base) × 3 de C = 18 combinaciones, escritas a mano
CLASSES_TABLE = [
    # A,            B,              C,                       clase
    ("replicada", "tiempo", "descartada[factores]", 1),
    ("replicada", "tiempo", "indicada[factores]", 2),
    ("replicada", "tiempo", "no_distinguible", 3),
    ("replicada", "ninguna", "descartada[factores]", 4),
    ("replicada", "ninguna", "indicada[factores]", 2),
    ("replicada", "ninguna", "no_distinguible", 4),
    ("no_replicada", "tiempo", "descartada[factores]", 5),
    ("no_replicada", "tiempo", "indicada[factores]", 5),
    ("no_replicada", "tiempo", "no_distinguible", 5),
    ("no_replicada", "ninguna", "descartada[factores]", 5),
    ("no_replicada", "ninguna", "indicada[factores]", 5),
    ("no_replicada", "ninguna", "no_distinguible", 5),
    ("artefacto[determinista]", "tiempo", "descartada[factores]", 5),
    ("artefacto[determinista]", "tiempo", "indicada[factores]", 5),
    ("artefacto[prior]", "tiempo", "no_distinguible", 5),
    ("artefacto[estacional]", "ninguna", "descartada[factores]", 5),
    ("artefacto[estacional]", "ninguna", "indicada[factores]", 5),
    ("artefacto[determinista]", "ninguna", "no_distinguible", 5),
    # las otras bases de B se comportan como «tiempo»
    ("replicada", "no_gaussianidad", "descartada[factores]", 1),
    ("replicada", "v_estructura", "no_distinguible", 3),
    ("replicada", "prior", "descartada[factores]", 1),
    ("replicada", "prior", "indicada[factores]", 2),
]


def test_classes_table():
    assert len({(a, b == "ninguna", c) for a, b, c, _ in CLASSES_TABLE[:18]}) == 18
    for A, B, C, expected in CLASSES_TABLE:
        assert hyp.edge_class(A, B, C) == expected, (A, B, C)


def test_axis_C_rules():
    """Eje C (fuentes P0): sin F1 todo es «no_distinguible»; con F1, descartada/indicada solo
    para las replicadas."""
    H = pd.DataFrame(dict(dep_p=[1e-9, 1e-9, 0.6, 1e-9, 0.6], dep_p_factores=[1e-9, 0.7, 1e-9, np.nan, 0.7],
                          _fac_ok=[True, True, True, False, True], flags=[""] * 5,
                          direction_basis=["tiempo"] * 5))

    class _FM:
        available = True
    out = hyp._axes(H.copy(), 0.05, _FM())
    # M1: fila 2 (solo rechaza el diseño con factores) ⇒ replicada, pero (8b) no descarta:
    # no_distinguible[solo_con_factores]; fila 1 (solo sin factores) ⇒ indicada; fila 0 (ambos)
    # ⇒ descartada
    assert list(out.eje_C) == ["descartada[factores]", "indicada[factores]",
                               "no_distinguible[solo_con_factores]", "no_distinguible",
                               "no_distinguible"]
    assert list(out.clase) == [1, 2, 3, 3, 5]
    assert out.dep_p_A.tolist() == pytest.approx([2e-9, 2e-9, 2e-9, 1e-9, 1.0])
    out0 = hyp._axes(H.copy(), 0.05, None)
    assert (out0.eje_C == "no_distinguible").all() and list(out0.clase) == [3, 3, 5, 3, 5]
    # el umbral de un diseño es el de BY sobre p_A (no el p_A mínimo): con una sola arista,
    # p_sin = 1e-12 y p_con = 1e-9 ⇒ ambos rechazan ⇒ descartada
    H1 = pd.DataFrame(dict(dep_p=[1e-12], dep_p_factores=[1e-9], _fac_ok=[True], flags=[""],
                           direction_basis=["tiempo"]))
    assert hyp._axes(H1, 0.05, _FM()).eje_C.iat[0] == "descartada[factores]"


def test_evidence_level_deprecated_column_kept(monkeypatch):
    """``evidence_level`` sigue en el esquema (deprecado) y conserva la definición de hyp-1.0:
    el adelanto bloquea el nivel 3 solo en esa columna; la clase no lo usa."""
    assert {"evidence_level", "evidence_label", "evidence_reasons"} <= set(hyp.HYP_COLUMNS)
    _fake_discover(monkeypatch, RETRO_D, tau_max=3)
    h = generate_hypotheses(_retro(0), mode="timeseries", n_placebo=19).hypotheses
    a = h[(h.source == "Xa") & (h.target == "Xb")].iloc[0]
    assert a.placebo_lead_fail and a.evidence_level <= 2 and a.clase == 3


@pytest.mark.slow
def test_feedback_not_penalized_real_discover(monkeypatch):
    """R53 con ``discover`` real (memoizado entre adelanto activo y apagado)."""
    real, cache = api.discover, {}

    def memo(data, **kw):
        key = (len(data), float(data.to_numpy().sum()))
        if key not in cache:
            cache[key] = real(data, **kw)
        return cache[key]
    monkeypatch.setattr(api, "discover", memo)
    flagged, found = 0, 0
    for seed in range(10):
        df = _retro(seed)
        kw = dict(mode="timeseries", seed=seed, n_placebo=19, n_bootstrap=10,
                  latent_check=False, split_halves=False, tau_max=3)
        on = generate_hypotheses(df, **kw).hypotheses
        off = generate_hypotheses(df, lead_horizons=(), **kw).hypotheses
        a = on[(on.source == "Xa") & (on.target == "Xb") & (on.lag == 1)]
        b = off[(off.source == "Xa") & (off.target == "Xb") & (off.lag == 1)]
        if len(a):
            found += 1
            assert (a.clase.iloc[0], a.eje_A.iloc[0]) == (b.clase.iloc[0], b.eje_A.iloc[0])
            flagged += "retroalimentacion" in a["flags"].iloc[0]
    assert found >= 9 and flagged >= found - 1


# ── Correcciones tras la revisión de 8a (B1, M1, M2, M3, L1, L5) ──

def _theorist_candidates(info, seed, p=30, n_spur=30, n_null=15):
    """Candidatas como en la revisión (r8a_guard_theorist_dgp.candidates)."""
    rng = np.random.default_rng(seed + 500)
    edges, loaded = info["edges"], info["loaded"]
    pairs = {frozenset((s, t)) for s, _, t, _ in edges}
    true = [(s, lg, t) for s, lg, t, lab in edges if lab != "hub"]
    hub = [(s, lg, t) for s, lg, t, lab in edges if lab == "hub"]
    spur = []
    for i in loaded:
        for j in loaded:
            if i != j and frozenset((i, j)) not in pairs:
                spur.append((i, 1, j))
                if i < j:
                    spur.append((i, 0, j))
    if len(spur) > n_spur:
        spur = [spur[q] for q in rng.choice(len(spur), n_spur, replace=False)]
    used = {v for s, _, t, _ in edges for v in (s, t)} | set(loaded)
    free = [v for v in range(p) if v not in used]
    null = []
    while len(null) < n_null and len(free) >= 2:
        i, j = rng.choice(free, 2, replace=False)
        null.append((int(i), 1, int(j)))
    return {"spur": spur, "true": true, "hub": hub, "null": null}


def _classes_pa(X, pa, cands, mode="timeseries", use_factors=True, tau=TAU):
    nD = len(X) // 2
    D, C = X[:nD], X[nD + tau:]
    Xd, Xc = (D - D.mean(0)) / D.std(0), (C - C.mean(0)) / C.std(0)
    names = [f"X{i}" for i in range(X.shape[1])]
    fm = F.estimate_factors(Xd, names, tau, timeseries=(mode == "timeseries")) if use_factors else None
    rows, labs = [], []
    for m, lst in cands.items():
        for (s, lg, t) in lst:
            o = hyp._axis_inputs(Xc, Xd, fm, names, s, t, lg, pa, mode, tau)
            o.update(flags="", direction_basis="tiempo", effect_confirm=np.nan)
            rows.append(o)
            labs.append(m)
    H = hyp._axes(pd.DataFrame(rows), 0.05, fm)
    return H.clase.to_numpy(), np.array(labs), fm


def _theorist_rates(seeds, use_factors=True, **kw):
    acc = []
    for sd in seeds:
        df, pa, info = hgen.factor_mixed(sd, **kw)
        cl, lab, fm = _classes_pa(df.to_numpy(), pa, _theorist_candidates(info, sd),
                                  use_factors=use_factors)
        r = {"used": float(fm is not None and fm.k > 0)}
        for m in ("spur", "hub", "true", "null"):
            c = cl[lab == m]
            if len(c):
                r[m + "13"], r[m + "1"], r[m + "5"] = (np.isin(c, [1, 3]).mean(), (c == 1).mean(),
                                                       (c == 5).mean())
        acc.append(r)
    return pd.DataFrame(acc).mean().to_dict()


def test_factor_hub_mixed():
    """B1 (DGP del teórico): hub X0 → X1..X9 con rezago 0 (b = 0.5) y latente k = 10: el hub se
    conserva (clases 1/3 ≥ 0.95) y las espurias del latente no sobreviven (clases 1/3 ≤ 0.20)."""
    r = _theorist_rates(range(3), kind="mixto", k=10, hub_lag=0, b=0.5)
    assert r["used"] == 1.0 and r["hub13"] >= 0.95 and r["spur13"] <= 0.20, r


def test_factor_mixed_lagged_hub():
    """B1: hub con rezago 2 (b = 0.8) y latente k = 4. Con los PC de niveles el factor usado
    era el del hub y 0.89 de las espurias llegaban a la clase 1; con las cargas del factor de
    innovaciones validado, ≤ 0.20."""
    r = _theorist_rates(range(4), kind="mixto", k=4, hub_lag=2, b=0.8)
    assert r["used"] == 1.0 and r["spur1"] <= 0.20 and r["true13"] >= 0.95, r


def test_factor_dominated_factor_is_skipped():
    """B1: un factor de innovaciones dominado por una serie se SALTA (no corta la búsqueda):
    con el hub de rezago 0 fuerte (b = 0.8) y un latente k = 10, el factor del latente se usa."""
    used, skipped = 0, 0
    for sd in range(4):
        df, _, _ = hgen.factor_mixed(sd, kind="mixto", k=10, hub_lag=0, b=0.8)
        X = df.to_numpy()[:500]
        fm = F.estimate_factors((X - X.mean(0)) / X.std(0), [f"X{i}" for i in range(30)], TAU)
        used += fm.k >= 1
        skipped += any(o["factor"] < max(fm.used_factors or [0]) for o in fm.observed)
    assert used == 4 and skipped >= 1


@pytest.mark.parametrize("mode", ["tabular", "timeseries"])
def test_factor_chain_no_f1(mode):
    """M2: cadena observada X0 → … → X11 a rezago 0 (coef 0.7), sin latente: F1 usado ≤ 0.10
    (antes 1.00: la guardia solo reconocía UNA serie dominante)."""
    used = []
    for sd in range(10):
        df, _ = hgen.chain_var(sd, mode=mode, lag=0)
        X = df.to_numpy()[:500]
        fm = F.estimate_factors((X - X.mean(0)) / X.std(0), [f"X{i}" for i in range(30)], TAU,
                                timeseries=(mode == "timeseries"))
        used.append(fm.k > 0)
        if fm.observed:
            assert all(o["kind"] in ("serie", "conjunto") for o in fm.observed)
    assert np.mean(used) <= 0.10
    # sin el criterio del conjunto observado, F1 aparece (el test no es vacuo)
    df, _ = hgen.chain_var(0, mode=mode, lag=0)
    X = df.to_numpy()[:500]
    assert F.estimate_factors((X - X.mean(0)) / X.std(0), list(range(30)), TAU,
                              timeseries=(mode == "timeseries"), sep_frac=2.0).k > 0


def test_separable_fraction_latent_vs_chain():
    """El estadístico de M2: un latente con indicadores ruidosos no tiene pares que anule una
    sola serie; una cadena sí (independencia condicional entre no adyacentes)."""
    rng = np.random.default_rng(0)
    n = 2000
    L = rng.normal(size=n)
    lat = np.column_stack([0.8 * L + rng.normal(size=n) for _ in range(8)])
    ch = np.zeros((n, 8))
    ch[:, 0] = rng.normal(size=n)
    for j in range(1, 8):
        ch[:, j] = 0.8 * ch[:, j - 1] + rng.normal(size=n)
    f_lat, n_lat = F.separable_fraction(F._standardize(lat), np.arange(8))
    f_ch, n_ch = F.separable_fraction(F._standardize(ch), np.arange(8))
    assert n_lat == 28 and f_lat == 0.0
    assert n_ch >= 10 and f_ch >= 0.5


def test_masked_true_not_class5():
    """M1 (DGP del teórico, latente k = 20): las aristas verdaderas que el latente enmascara
    (cancelación de signo) ya no caen en la clase 5 (≤ 0.05) y los pares nulos siguen sin
    sobrevivir (≤ 0.05). Sin factores hay verdaderas en la clase 5 (el test no es vacuo)."""
    r = _theorist_rates(range(6), kind="latente", k=20)
    assert r["used"] == 1.0 and r["true5"] <= 0.05 and r["null13"] <= 0.05, r
    r0 = _theorist_rates(range(6), use_factors=False, kind="latente", k=20)
    assert r0["true5"] > 0.05, r0


def test_fdr_axis_A_two_designs():
    """M1: con dos diseños por arista (sin y con factores, z correlacionados 0.8), BY sobre
    p_A = min(1, 2·min(p₁, p₂)) mantiene la FDR del eje A ≤ 0.05 + 2 ES (500 réplicas)."""
    rng = np.random.default_rng(1)
    fdp = []
    for _ in range(500):
        z1 = np.r_[rng.normal(size=30), rng.normal(4, 1, size=10)]
        z2 = 0.8 * z1 + 0.6 * rng.normal(size=40)
        sig = np.r_[rng.choice([-1, 1], 30), np.ones(10)]
        pA = hyp.axis_A_two_designs(_one_sided_from_z(z1, sig), _one_sided_from_z(z2, sig))
        lab, _ = hyp.axis_A(pA, [""] * 40, 0.05)
        rej = np.array([a == "replicada" for a in lab])
        fdp.append(rej[:30].sum() / max(rej.sum(), 1))
    assert np.mean(fdp) <= 0.05 + 2 * np.std(fdp) / np.sqrt(len(fdp))
    assert hyp.axis_A_two_designs(np.array([0.3, np.nan]), np.array([np.nan, 0.2])).tolist() == \
        pytest.approx([0.3, 0.2])


def _sign_flip(seed, T=1200, beta=0.5):
    """Xa(t−1) → Xb con +β en la primera mitad (D) y −β en la segunda (C)."""
    rng = np.random.default_rng(seed)
    N = T + 200
    e = rng.laplace(size=(N, 3)) / np.sqrt(2)
    X = np.zeros((N, 3))
    for t in range(1, N):
        b = beta if t < 200 + T // 2 else -beta
        X[t] = 0.4 * X[t - 1] + e[t]
        X[t, 1] += b * X[t - 1, 0]
    return hgen.ts_frame(X[200:]).rename(columns={"X0": "Xa", "X1": "Xb", "X2": "W"})


def test_axis_A_sign_from_D(monkeypatch):
    """M3: el signo esperado sale de D. Si el efecto en C tiene el signo opuesto al de D, la
    arista es ``no_replicada`` (con σ tomado de C sería replicada: mutante N16)."""
    rows = [("Xa", "Xb", 1, "-->"), ("Xa", "Xa", 1, "-->"), ("Xb", "Xb", 1, "-->"),
            ("W", "W", 1, "-->")]
    _fake_discover(monkeypatch, rows)
    for seed in range(3):
        h = generate_hypotheses(_sign_flip(seed), mode="timeseries", seed=seed,
                                n_placebo=9).hypotheses
        a = h[(h.source == "Xa") & (h.target == "Xb")].iloc[0]
        assert a.effect_confirm < -0.2 and a.eje_A == "no_replicada" and a.clase == 5
        assert a.dep_p > 0.99


# ── L1: tests que matan a los mutantes supervivientes de la revisión ─

def test_sphericity_alpha_weak_hub():
    """N5: hub débil (±U(0.2, 0.4)), rezago 0, 20 semillas ⇒ k = 0 en ≥ 19/20. Fija
    SPHERICITY_ALPHA = 0.001: con 0.05 Bartlett rechaza la esfericidad del resto y aparece
    un factor falso (18/20 medido)."""
    assert F.SPHERICITY_ALPHA == 0.001
    k0 = 0
    for s in range(20):
        df, _ = hgen.hub_var(s, lag=0, b=(0.2, 0.4))
        X = df.to_numpy()[:500]
        k0 += F.estimate_factors((X - X.mean(0)) / X.std(0), list(range(30)), TAU).k == 0
    assert k0 >= 19


def test_adjusted_estimate_negative_beta():
    """N10: el sesgo de Cinelli–Hazlett reduce |β|: con β < 0 el ajuste es simétrico."""
    pos = sens.adjusted_estimate(0.30, 0.05, 400, 0.111111, 0.3125)
    assert sens.adjusted_estimate(-0.30, 0.05, 400, 0.111111, 0.3125) == pytest.approx(-pos)
    assert pos == pytest.approx(0.102358, abs=1e-4)


def _retro_rho(seed, feedback=0.3, rho=-0.5, T=1000):
    """Xa(t−1) → Xb (0.3), Xb(t−1) → Xa (``feedback``) e innovaciones de Xa y Xb con corr ρ."""
    rng = np.random.default_rng(seed + 300)
    N = T + 300
    z = rng.normal(size=(N, 3))
    e = z.copy()
    e[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    X = np.zeros((N, 3))
    for t in range(1, N):
        X[t, 0] = 0.5 * X[t - 1, 0] + feedback * X[t - 1, 1] + e[t, 0]
        X[t, 1] = 0.5 * X[t - 1, 1] + 0.3 * X[t - 1, 0] + e[t, 1]
        X[t, 2] = 0.5 * X[t - 1, 2] + e[t, 2]
    return hgen.ts_frame(X[300:]).rename(columns={"X0": "Xa", "X1": "Xb", "X2": "W"})


def test_symmetric_signature_negative_rho(monkeypatch):
    """N13: firma simétrica con ρ de innovaciones NEGATIVO (−0.5): se marca por |ρ| > 0.3."""
    _fake_discover(monkeypatch, RETRO_D, tau_max=3)
    n_sym = 0
    for seed in range(4):
        h = generate_hypotheses(_retro_rho(seed, rho=-0.5), mode="timeseries", seed=seed,
                                n_placebo=9).hypotheses
        a = h[(h.source == "Xa") & (h.target == "Xb")].iloc[0]
        assert a.rho_innov < -0.3
        assert ("firma_simetrica" in a["flags"]) == bool(a.placebo_lead_fail)
        n_sym += "firma_simetrica" in a["flags"]
    assert n_sym >= 3


def test_symmetric_signature_needs_reverse_granger(monkeypatch):
    """N15: ρ de innovaciones alto (0.5) SIN retroalimentación: no hay firma simétrica cuando
    la Granger inversa no rechaza."""
    _fake_discover(monkeypatch, RETRO_D, tau_max=3)
    n_free = 0
    for seed in range(4):
        h = generate_hypotheses(_retro_rho(seed, feedback=0.0, rho=0.5), mode="timeseries",
                                seed=seed, n_placebo=9).hypotheses
        a = h[(h.source == "Xa") & (h.target == "Xb")].iloc[0]
        assert a.rho_innov > 0.3
        if not a.placebo_lead_fail:
            n_free += 1
            assert "firma_simetrica" not in a["flags"]
    assert n_free >= 3


def test_deprecated_ladder_frozen(monkeypatch):
    """N14: la escalera deprecada usa el ``confirm_p`` BILATERAL de R37 (no ``dep_p``): su
    ``confirm_q`` es el BY de ``confirm_p``, y los niveles del caso fijo quedan congelados."""
    _fake_discover(monkeypatch, RETRO_D, tau_max=3)
    h = generate_hypotheses(_retro(0), mode="timeseries", seed=0, n_placebo=19).hypotheses
    np.testing.assert_allclose(h.confirm_q, hyp.by_qvalues(h.confirm_p.to_numpy()))
    assert not np.allclose(h.confirm_q, hyp.by_qvalues(h.dep_p.to_numpy()), rtol=0.1, atol=0)
    got = dict(zip(zip(h.source, h.target), zip(h.evidence_level, h.confirm_q)))
    for key, (lvl, cq) in FROZEN_LADDER_RETRO0.items():
        assert got[key][0] == lvl and got[key][1] == pytest.approx(cq, rel=1e-3, abs=1e-14)


# hyp-1.0 (HEAD 144f260, ejecutado con el mismo D falso): nivel y confirm_q de _retro(0)
FROZEN_LADDER_RETRO0 = {("Xa", "Xb"): (1, 1.80753e-12), ("Xb", "Xa"): (1, 1.410063e-08)}


# ── L5: aceptación del addendum (R51, R53) ───────────────

def _var4(seed=3, T=800):
    rng = np.random.default_rng(seed)
    E = rng.laplace(size=(T + 200, 4))
    X = np.zeros((T + 200, 4))
    for t in range(1, T + 200):
        X[t] = 0.4 * X[t - 1] + E[t]
        X[t, 1] += 0.5 * X[t - 1, 0]
        X[t, 2] += 0.5 * X[t - 1, 1]
        X[t, 3] += 0.4 * X[t - 1, 0]
    return hgen.ts_frame(X[200:])


def test_column_order_invariance():
    """R51: invertir el orden de las columnas no cambia ningún texto de las filas con
    ``direction_basis != "ninguna"``; las de ``lingam`` se comparan por conjunto."""
    def texts(h):
        h = h[h.direction_basis != "ninguna"]
        other = {(r.source, r.target, r.lag): r.hypothesis_text
                 for r in h[h.direction_basis != "lingam"].itertuples()}
        ling = {(r.source, r.target, r.lag) for r in h[h.direction_basis == "lingam"].itertuples()}
        return other, ling
    df = _var4()
    kw = dict(mode="timeseries", seed=0, n_bootstrap=4, algorithms=["pcmciplus"],
              latent_check=False, n_placebo=19, tau_max=2)
    a, b = (texts(generate_hypotheses(d, **kw).hypotheses) for d in (df, df[df.columns[::-1]]))
    assert len(a[0]) >= 3 and a == b
    rng = np.random.default_rng(1)
    e = rng.uniform(-1, 1, (2000, 4))
    A = e[:, 0]
    B = 0.8 * A + e[:, 1]
    C = 0.7 * B + e[:, 2]
    D = 0.6 * C + 0.5 * A + e[:, 3]
    dt = pd.DataFrame(dict(A=A, B=B, C=C, D=D))
    kw = dict(mode="tabular", seed=0, n_bootstrap=4, algorithms=["pc", "directlingam"],
              latent_check=False, n_placebo=19)
    a, b = (texts(generate_hypotheses(d, **kw).hypotheses) for d in (dt, dt[dt.columns[::-1]]))
    assert len(a[0]) + len(a[1]) >= 3 and a == b


def test_reverse_granger_equivalence(monkeypatch):
    """R53 (identidad de Sims): ``reverse_granger_p`` es el p de la prueba del coeficiente de
    t(t) en la regresión de s(t+h) sobre t(t), su pasado y Z (h = 1, diseño fijo), expresado
    con la misma transformación de Fisher que el resto del paquete; tolerancia 1e-8."""
    import statsmodels.api as sm
    _fake_discover(monkeypatch, RETRO_D, tau_max=3)
    df = _retro(2)
    res = generate_hypotheses(df, mode="timeseries", seed=0, n_placebo=9, lead_horizons=(1,))
    h = res.hypotheses
    a = h[(h.source == "Xa") & (h.target == "Xb")].iloc[0]
    # mismo C que generate_hypotheses, estandarizado como _prepare_confirm (transform="none")
    c0, c1 = res.split["C"]
    C = df.iloc[c0:c1 + 1].to_numpy(dtype=float)
    Xc = (C - C.mean(0)) / C.std(0)
    par = {1: {(0, 1), (1, 1)}, 0: {(1, 1), (0, 1)}, 2: {(2, 1)}}
    des = hyp.lead_design(hyp.confirm_design(0, 1, 1, par, "timeseries", 3), 1, 3)
    y, x, Z, _ = des.build(Xc)       # y = t(t), x = s(t+1)
    fit = sm.OLS(x, sm.add_constant(np.column_stack([y, Z]))).fit()   # regresión inversa
    tv, df_res = fit.tvalues[1], fit.df_resid
    r = tv / np.sqrt(tv ** 2 + df_res)
    p = 2 * stats.norm.sf(abs(np.arctanh(r)) * np.sqrt(len(y) - Z.shape[1] - 3))
    assert a.reverse_granger_p == pytest.approx(p, abs=1e-8)


# ── Iteración 8b: R66 (mapa de identificabilidad) ────────

def _ar_frame(seed, p=5, T=600, noise="gauss", scale_col=None, break_at=None, factor=3.0):
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((T + 100, p)) if noise == "gauss" else \
        (rng.laplace(size=(T + 100, p)) if noise == "laplace" else rng.standard_t(5, size=(T + 100, p)))
    if scale_col is not None:
        E[100 + break_at:, scale_col] *= factor
    X = np.zeros_like(E)
    for t in range(1, len(E)):
        X[t] = 0.5 * X[t - 1] + E[t]
        X[t, 1] += 0.4 * X[t - 1, 0]
    return hgen.ts_frame(X[100:])


def _fake_rows(df, extra=()):
    rows = [(c, c, 1, "-->") for c in df.columns] + [("X0", "X1", 1, "-->")]
    return rows + list(extra)


def test_id_map_gauss(monkeypatch):
    """Datos gaussianos ⇒ F2 «no disponible»; el mismo diseño con Laplace ⇒ «disponible»."""
    for noise, expected in (("gauss", "no disponible"), ("laplace", "disponible")):
        df = _ar_frame(1, noise=noise)
        _fake_discover(monkeypatch, _fake_rows(df), tau_max=1)
        r = generate_hypotheses(df, mode="timeseries", n_placebo=9)
        assert r.id_map["F2"]["estado"] == expected, (noise, r.id_map["F2"])
        assert set(r.id_map["fuentes"]) == {f"F{i}" for i in range(1, 10)}
        assert all(r.id_map[f]["estado"] == "no evaluada" for f in ("F6", "F7", "F8", "F9"))
        assert r.id_map["F5"]["estado"] == "no evaluada"
        assert r.id_map["F4"]["estado"] == "no disponible"
    assert "Mapa de identificabilidad" in r.summary()


def test_id_map_factor(monkeypatch):
    """DGP con k = 10 ⇒ F1 «disponible» con k̂ = 1; sin factor ⇒ «no disponible»."""
    df, links, loaded = hgen.factor_var(1, k=10)
    _fake_discover(monkeypatch, [(f"X{i}", f"X{i}", 1, "-->") for i in range(30)]
                   + [("X21", "X20", 1, "-->")])
    r = generate_hypotheses(df, mode="timeseries", n_placebo=9)
    assert r.id_map["F1"]["estado"] == "disponible" and r.id_map["F1"]["k"] == 1
    df0 = hgen.ar1_independent(1, p=30, T=1000)
    r0 = generate_hypotheses(df0, mode="timeseries", n_placebo=9)
    assert r0.id_map["F1"]["estado"] == "no disponible" and r0.id_map["F1"]["k"] == 0
    r2 = generate_hypotheses(df, mode="timeseries", n_placebo=9, factors=False)
    assert r2.id_map["F1"]["estado"] == "no evaluada"


def test_id_map_break(monkeypatch):
    """Quiebre de la varianza de X2 (×3 desde 0.6·T) ⇒ F3 «disponible» con la fecha ± 10 % de T;
    sin quiebre ⇒ «no disponible»."""
    T, at = 600, 360
    df = _ar_frame(2, T=T, noise="t5", scale_col=2, break_at=at)
    _fake_discover(monkeypatch, _fake_rows(df), tau_max=1)
    r = generate_hypotheses(df, mode="timeseries", n_placebo=9)
    f3 = r.id_map["F3"]
    assert f3["estado"] == "disponible" and "X2" in f3["series"], f3
    pos = list(map(str, df.index)).index(f3["series"]["X2"])
    assert abs(pos - at) <= 0.1 * T, (pos, at)
    r0 = generate_hypotheses(_ar_frame(2, T=T, noise="t5"), mode="timeseries", n_placebo=9)
    assert r0.id_map["F3"]["estado"] == "no disponible"
    # el mapa nunca cambia la clase: es descriptivo
    assert set(r.hypotheses.clase) <= {1, 2, 3, 4, 5}


def test_cusum_kappa_size():
    """CUSUM de cuadrados corregido por curtosis: Laplace sin quiebre ⇒ quiebre falso ≤ 0.05
    (la versión sin corregir rechaza mucho más) y detecta un quiebre ×3 de la varianza."""
    from causal_pipeline.idmap import cusum_sq_kappa
    rng = np.random.default_rng(0)
    R = 400
    res = [cusum_sq_kappa(rng.laplace(size=500)) for _ in range(R)]
    size = np.mean([o["p"] < 0.05 for o in res])
    size_it = np.mean([o["p_it"] < 0.05 for o in res])
    assert size <= 0.05, size
    assert size_it >= 0.2, size_it        # sin la corrección (Inclán–Tiao): ~0.35
    det = []
    for _ in range(100):
        e = rng.standard_t(5, size=500)
        e[300:] *= np.sqrt(3)
        o = cusum_sq_kappa(e)
        det.append(o["p"] < 0.05 and abs(o["k"] - 300) <= 50)
    assert np.mean(det) >= 0.8


# ── Iteración 8b: R67 (qué medir después) ────────────────

def test_plan_k2(monkeypatch, tmp_path):
    """Latente con k = 2 (caso ``hidden``, p = 5: F1 no estimable) ⇒ la espuria Xa(t−1) → Xb
    queda en la clase 3 y su plan contiene RV, «entorno» y un n_r finito."""
    import json
    df, links, (a, b) = hgen.var_hidden(0, T=1000, noise="gauss")
    rows = [(f"X{i}", f"X{j}", l, "-->") for (i, j, l) in links]
    rows.append((f"X{a}", f"X{b}", 1, "-->"))
    _fake_discover(monkeypatch, rows, tau_max=3)
    r = generate_hypotheses(df, mode="timeseries", n_placebo=9)
    h = r.hypotheses
    sp = h[(h.source == f"X{a}") & (h.target == f"X{b}") & (h.lag == 1)].iloc[0]
    assert sp.clase == 3, sp[["eje_A", "eje_B", "eje_C"]].tolist()
    assert "RV" in sp.plan_medicion and "entorno" in sp.plan_medicion.lower()
    acts = [x for x in r.plan["hipotesis"] if (x["source"], x["target"], x["lag"]) == (f"X{a}", f"X{b}", 1)]
    ent = [x for x in acts[0]["acciones"] if x["tipo"] == "entorno"][0]
    assert ent["n_r"] is not None and np.isfinite(ent["n_r"]) and ent["n_r"] > 0
    per = [x for x in acts[0]["acciones"] if x["tipo"] == "perfil_confusor"][0]
    assert per["rv"] == pytest.approx(sp.rv)
    paths = r.write_outputs(tmp_path)
    doc = json.loads(paths["plan.json"].read_text(encoding="utf-8"))
    assert doc["schema"] == "plan-1.0" and len(doc["hipotesis"]) == int(h.clase.isin([1, 2, 3, 4]).sum())
    assert (h[h.clase == 5].plan_medicion == "").all()
    # 8b: la clase 4 lleva plan «sin dirección», con entorno para las dos series
    c4 = h[h.clase == 4]
    assert c4.plan_medicion.str.contains("Sin dirección").all()
    assert (c4.plan_medicion.str.count(r"\(4\) Entorno") == 2).all()


def test_plan_factor_dates(monkeypatch, tmp_path):
    """Choques plantados en el latente en 3 fechas ⇒ las 3 aparecen en plan.json (huella del
    factor, |f_t| > 3σ) y en factores_comunes.csv."""
    import json
    pos = [150, 520, 830]
    df, links, loaded = hgen.factor_var(2, k=10, shocks=pos)
    rows = [(f"X{i}", f"X{j}", 1, "-->") for i in loaded[:4] for j in loaded[:4] if i != j]
    rows += [("X21", "X20", 1, "-->"), ("X0", "X22", 1, "-->")]
    rows += [(f"X{i}", f"X{i}", 1, "-->") for i in range(30)]
    _fake_discover(monkeypatch, rows)
    doms = {"cargadas": [f"X{i}" for i in loaded], "resto": [f"X{i}" for i in range(10, 30)]}
    r = generate_hypotheses(df, mode="timeseries", n_placebo=9, domains=doms)
    paths = r.write_outputs(tmp_path)
    doc = json.loads(paths["plan.json"].read_text(encoding="utf-8"))
    assert len(doc["factores"]) >= 1
    dates = {c["fecha"] for fp in doc["factores"] for c in fp["choques"]}
    planted = {str(df.index[p]) for p in pos}
    assert planted <= dates, (planted, dates)
    fp = doc["factores"][0]
    assert fp["dominio_principal"] == "cargadas"
    assert len({n for n, _ in fp["series_cargadas"]} & {f"X{i}" for i in loaded}) >= 8
    ft = pd.read_csv(paths["factores_comunes.csv"])
    assert len(ft) == len(doc["factores"]) and all(d in ft.choques.iloc[0] for d in planted)
    # una relación de la clase 2 la explica el factor
    h = r.hypotheses
    if (h.clase == 2).any():
        assert ft.n_aristas.sum() == int((h.clase == 2).sum())
        assert h[h.clase == 2].plan_medicion.str.contains("Huella del factor").all()


# ── Iteración 8b: R64′ (supuestos, ejes y salidas) ───────

def test_columns_supuestos(monkeypatch, tmp_path):
    """Columnas ``supuestos``, ``ejes``, ``clase`` y ``plan_medicion``; tokens según clase y base
    (REDISENO_SECCION8 §8.4) y salidas separadas por clase."""
    for c in ("supuestos", "ejes", "clase", "plan_medicion"):
        assert c in hyp.HYP_COLUMNS
    df, links, loaded = hgen.factor_var(1, k=10)
    rows = [(f"X{i}", f"X{j}", 1, "-->") for i in loaded[:5] for j in loaded[:5] if i != j]
    rows += [("X21", "X20", 1, "-->"), ("X0", "X22", 1, "-->"), ("X25", "X26", 0, "---")]
    rows += [(f"X{i}", f"X{i}", 1, "-->") for i in range(30)]
    _fake_discover(monkeypatch, rows)
    r = generate_hypotheses(df, mode="timeseries", n_placebo=9)
    h = r.hypotheses
    assert (h.ejes == "A=" + h.eje_A + ";B=" + h.eje_B + ";C=" + h.eje_C).all()
    c1 = h[h.clase == 1]
    assert len(c1) >= 1
    for s in c1.supuestos:
        toks = dict(t.split("=", 1) if "=" in t else (t, "") for t in s.split(";"))
        assert toks["markov"] == "nv"
        assert any(k.startswith("sin_confusor_dado[factor_estatico_pervasivo]") for k in toks)
        assert "escala_muestreo" in toks and "mecanismo_estable" in toks and "solapamiento" in toks
        assert "confusor_no_descartado" not in toks
    c2 = h[h.clase == 2]
    assert len(c2) and c2.supuestos.str.contains("senal=factor_absorbe").all()
    assert c2.supuestos.str.contains("alternativas=").all()
    for s in h[h.clase == 5].supuestos:
        assert s.startswith("ninguno")
    h0 = generate_hypotheses(df, mode="timeseries", n_placebo=9, factors=False).hypotheses
    c3 = h0[h0.clase == 3]
    assert len(c3) and c3.supuestos.str.contains("confusor_no_descartado").all()
    assert not c3.supuestos.str.contains("sin_confusor").any()
    assert c3.supuestos.str.contains("escala_muestreo").all()    # base tiempo
    assert not h0[h0.clase == 4].supuestos.str.contains("escala_muestreo").any()
    paths = r.write_outputs(tmp_path)
    cau = pd.read_csv(paths["hypotheses_causales.csv"])
    aso = pd.read_csv(paths["asociaciones.csv"])
    assert set(cau.clase) <= {1, 3} and len(cau) == int(h.clase.isin([1, 3]).sum())
    assert set(aso.clase) <= {4} and len(aso) == int((h.clase == 4).sum())
    ft = pd.read_csv(paths["factores_comunes.csv"])
    assert len(ft) == r.config["factors"]["k"]
    s = r.summary()
    assert "Lista corta" in s and "Clase 1" in s and "Factores comunes descubiertos" in s


def test_readme_que_promete():
    from pathlib import Path
    txt = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "Qué promete" in txt
    sec = txt[txt.index("Qué promete"):]
    assert "Lo que sigue siendo imposible" in sec or "imposible" in sec


def test_factor_positivity_guard():
    """8b (§8.3.8): si la exclusión de t y de sus descendientes contemporáneos deja F(t) como
    combinación de s y de otra serie de Z, s queda determinada por Z ∪ F (R² ≈ 1): el diseño
    con factores no informa ⇒ ``dep_p_factores`` = NaN (antes era ruido numérico y podía dar
    una falsa clase 1)."""
    df, links, loaded = hgen.factor_var(0, k=10)
    X = (df - df.mean()) / df.std()
    Xd, Xc = X.iloc[:500].to_numpy(), X.iloc[500:].to_numpy()
    names = list(df.columns)
    fm = F.estimate_factors(Xd, names, TAU)
    assert fm.k == 1
    s, t = 8, 5
    parents = {i: {(i, 1)} for i in range(30)}
    parents[t] |= {(4, 0)}
    for c in loaded:
        if c not in (4, 5, 8):
            parents[c] |= {(t, 0)}
    out = hyp._axis_inputs(Xc, Xd, fm, names, s, t, 0, parents, "timeseries", TAU)
    assert out["_r2_sZF"] >= hyp.POSITIVITY_R2
    assert np.isnan(out["dep_p_factores"]) and out.get("_fac_positivity") and not out["_fac_ok"]
    # control: sin esos descendientes, el diseño con factores sí se evalúa
    out2 = hyp._axis_inputs(Xc, Xd, fm, names, s, t, 0, {i: {(i, 1)} for i in range(30)},
                            "timeseries", TAU)
    assert np.isfinite(out2["dep_p_factores"]) and out2["_fac_ok"]


def test_split_assumptions_columns():
    """IT8b-4: supuestos_requeridos y diagnosticos_fallidos salen de la columna supuestos."""
    from causal_pipeline import plan
    s = ("markov=nv;fidelidad=nv;ruido_blanco=aviso(LB p=0.003);solapamiento=falla(R2=0.95);"
         "alternativas=no_linealidad:aviso,cambio_mecanismo_t:ok;hub_observado=X3(ρ=0.93): si X3 solo "
         "indica una causa no medida, esta arista puede ser confusión;confusor_no_descartado")
    req, bad = plan.split_assumptions(s)
    assert req.split(";") == ["markov", "fidelidad", "ruido_blanco", "solapamiento", "alternativas",
                              "hub_observado", "confusor_no_descartado"]
    assert [b.split("=", 1)[0] for b in bad.split(";")] == ["ruido_blanco", "solapamiento",
                                                             "alternativas", "hub_observado"]
    assert plan.split_assumptions("ninguno: no se afirma ninguna relación") == ("", "")
    assert plan.split_assumptions("markov=nv;linealidad=ok") == ("markov;linealidad", "")


# ── IT8b-5 / IT8b-6 (REDISENO_SECCION8 §8.5-1 y §8.5-3) ──

def test_class1_blocks_on_fail():
    """§8.5-1: 8 filas con un supuesto en falla o aviso cada una ⇒ ninguna queda en la clase 1."""
    from causal_pipeline.hypotheses import class1_gate
    base = "markov=nv;fidelidad=nv;sin_confusor_dado[factor_estatico_pervasivo]=P(k̂=1, sin hub)"
    bad = ["ruido_blanco=falla(LB p=1e-05)", "estacionariedad=aviso(I(1): X1)",
           "sin_seleccion=aviso(ceros=35%)", "solapamiento=falla(R2_s|Z,F=0.990)",
           "escala_muestreo=aviso(ρ_u=0.45)", "linealidad=aviso(RESET p=0.001)",
           "mecanismo_estable=aviso(quiebre t≈120)", "aciclico=falla(ciclo)"]
    out = [class1_gate(f"{base};{b}") for b in bad]
    assert all(c != 1 for c, _ in out)
    assert [c for c, _ in out[:3]] == [4, 4, 4]          # amenazan la dependencia misma
    assert all(c == 3 for c, _ in out[3:])
    assert class1_gate(base + ";linealidad=ok;hub_observado=X0(ρ=0.90): aviso") == (1, [])


def test_supuestos_por_fila():
    """§8.4: la fila usa exactamente los tokens de su clase y su base, no una lista fija."""
    from causal_pipeline import plan
    ctx = plan.context(mode="timeseries", fm=None, footprints=[], breaks={}, unit="t", tier0=[],
                       f4=False, zero_frac={}, unit_root=[], transform="none", c_date=str)
    row = dict(source="a", target="b", lag=1, flags="", rho_innov=0.0, _lb_p=0.5, _reset_p=0.5,
               _hsic_p=0.5, _r2_sZ=0.1, _mech_p=0.5, _mech_row=3)
    names = lambda r: [t.split("=", 1)[0] for t in plan.row_assumptions(r, ctx).split(";")]
    c1 = names(dict(row, clase=1, eje_B="tiempo"))
    assert {"escala_muestreo", "mecanismo_estable", "solapamiento", "fidelidad"} <= set(c1)
    c3 = names(dict(row, clase=3, eje_B="tiempo"))
    assert "confusor_no_descartado" in c3 and "mecanismo_estable" not in c3 and "fidelidad" not in c3
    c4 = names(dict(row, clase=4, eje_B="ninguna"))
    assert "escala_muestreo" not in c4 and "aciclico_contemp" not in c4
    c2 = names(dict(row, clase=2, eje_B="ninguna"))
    assert "alternativas" in c2 and "senal" in c2
    assert plan.row_assumptions(dict(row, clase=5, eje_B="ninguna"), ctx).startswith("ninguno")
    tab = plan.context(mode="tabular", fm=None, footprints=[], breaks={}, unit="obs", tier0=[],
                       f4=False, zero_frac={}, unit_root=[], transform="none", c_date=str)
    t1 = [t.split("=", 1)[0] for t in
          plan.row_assumptions(dict(row, lag=0, clase=1, eje_B="no_gaussianidad"), tab).split(";")]
    assert "aciclico" in t1 and "ruido_blanco" not in t1 and "estacionariedad" not in t1


def test_class2_nonlinear_not_confounder():
    """§8.5-3: y = s + 0.5·s² + ruido Laplace, sin latente ⇒ la señal «indicada» no puede quedar
    como factor común: la no linealidad avisa (RESET o HSIC) en ≥ 90 % de las semillas, y con
    ese aviso la fila no es clase 2. En el caso lineal la alternativa avisa en ≤ 15 %."""
    import numpy as np
    from causal_pipeline.hypotheses import class2_alternatives, edge_class, hsic_p, reset_p
    hit, lin_hit = 0, 0
    Z = np.empty((1000, 0))
    for s in range(20):
        rng = np.random.default_rng(s)
        x = rng.normal(size=1000)
        for nonlin in (True, False):
            y = x + (0.5 * x ** 2 if nonlin else 0) + rng.laplace(size=1000)
            b = np.polyfit(x, y, 1)
            e = y - np.polyval(b, x)
            r = {"_reset_p": reset_p(y, x, Z), "_hsic_p": hsic_p(x - x.mean(), e)}
            alt = class2_alternatives(r)
            C = "indicada[factores" + (f";alternativa={'+'.join(alt)}]" if alt else "]")
            if nonlin:
                hit += edge_class("replicada", "ninguna", C) != 2
            else:
                lin_hit += bool(alt)
    assert hit / 20 >= 0.90
    assert lin_hit / 20 <= 0.15


def test_class4_text_has_no_arrow():
    """Una fila de clase 4 (p. ej. bajada por la compuerta) no lleva flecha en el texto."""
    from causal_pipeline import hypotheses as hyp
    r = dict(source="a", target="b", lag=1, edge_type="-->", effect_confirm=0.3, direction_basis="tiempo",
             eje_A="replicada", eje_B="tiempo", eje_C="no_distinguible", clase=4, dep_q=0.01,
             flags="clase1_bloqueada[estacionariedad]", rv=float("nan"))
    txt = hyp._text(r, "timeseries")
    assert "→" not in txt.split(":")[0] and "estacionariedad" in txt


def test_iu_disagree_flag_it101():
    """IT10-1: _iu_disagree marca las filas que la IU no replica pero el diseño 1 solo sí; no
    cambia eje A ni clase."""
    import numpy as np
    import pandas as pd
    from causal_pipeline.hypotheses import _axes
    H = pd.DataFrame({"flags": ["", "", ""], "dep_p": [1e-6, 0.9, 0.9], "_p_d1": [1e-6, 1e-6, 0.9],
                      "direction_basis": ["lingam", "lingam", "lingam"]})
    out = _axes(H.copy(), 0.05, None)
    assert list(out["_iu_disagree"]) == [False, True, False]
    assert list(out["eje_A"]) == ["replicada", "no_replicada", "no_replicada"]
    assert np.isfinite(out["dep_q"]).all()


def test_y_witness_it106():
    """IT10-6: con w1 → s ← w2 y s → t casi siempre hay testigo Y; con s ← L → t sin arista,
    casi nunca; sin colisionador alrededor de s, nunca (tasas sobre 30 semillas)."""
    pos = neg = none = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n = 2000
        w1, w2 = rng.laplace(size=n), rng.laplace(size=n)
        s = w1 + w2 + rng.laplace(size=n)
        t = s + rng.laplace(size=n)
        pos += hyp.YWitness(np.column_stack([w1, w2, s, t])).has_witness(2, 3, [])
        L = rng.normal(size=n)
        s2 = w1 + w2 + L + rng.laplace(size=n)
        t2 = 1.2 * L + rng.laplace(size=n)
        neg += hyp.YWitness(np.column_stack([w1, w2, s2, t2])).has_witness(2, 3, [])
        none += hyp.YWitness(np.column_stack([rng.laplace(size=n), s, t])).has_witness(1, 2, [])
    assert pos / 30 >= 0.5
    assert neg / 30 <= 0.1
    assert none == 0


def test_y_witness_conditions_on_other_parents_it106c():
    """IT10-6c: un w que llega a t solo por otro padre de t (w ← a → b → t, a → s) no es testigo
    de s → t cuando s ← L → t: la dependencia w–t desaparece al condicionar en Z₁ = {b}."""
    hits = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 2000
        a, w2, L = rng.laplace(size=n), rng.laplace(size=n), rng.normal(size=n)
        w = a + rng.laplace(size=n)
        s = a + w2 + L + rng.laplace(size=n)
        b = a + rng.laplace(size=n)
        t = b + 1.2 * L + rng.laplace(size=n)
        X = np.column_stack([w, w2, s, b, t, a])
        hits += hyp.YWitness(X[:, :5]).has_witness(2, 4, [3])
    assert hits / 20 <= 0.1


def test_y_witness_var_innovations_it108():
    """IT10-8: en series, el testigo Y sobre las innovaciones del VAR(1) ve w1 → s ← w2, s → t
    contemporáneos, y casi nunca lo ve con s ← L → t (L latente AR(0.8)); 20 semillas."""
    from causal_pipeline import factors as fac
    pos = neg = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n, a = 1500, 0.4
        E = rng.laplace(size=(n, 4))
        eL = rng.standard_t(5, size=n)
        X, Y = np.zeros((n, 4)), np.zeros((n, 4))
        L = 0.0
        for k in range(1, n):
            w1, w2 = a * X[k - 1, 0] + E[k, 0], a * X[k - 1, 1] + E[k, 1]
            sv = a * X[k - 1, 2] + w1 + w2 + E[k, 2]
            X[k] = [w1, w2, sv, a * X[k - 1, 3] + sv + E[k, 3]]
            L = 0.8 * L + eL[k]
            sy = a * Y[k - 1, 2] + w1 + w2 + L + E[k, 2]
            Y[k] = [w1, w2, sy, a * Y[k - 1, 3] + 1.2 * L + E[k, 3]]
        pos += hyp.YWitness(fac.var_innovations(X, 1)).has_witness(2, 3, [])
        neg += hyp.YWitness(fac.var_innovations(Y, 1)).has_witness(2, 3, [])
    assert pos / 20 >= 0.5
    assert neg / 20 <= 0.1


def test_local_markov_it1010():
    """IT10-10: con L AR(0.8) que mueve s(t) y t(t+1) sin arista, el pasado de s predice t dado
    {s(t−1), t(t−1)}: se rechaza a veces (potencia parcial); con s(t−1) → t verdadera, ≈ α."""
    rej_lat = rej_true = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 1000
        e = rng.standard_t(5, size=(n, 3))
        X, Y = np.zeros((n, 2)), np.zeros((n, 2))
        L = np.zeros(n)
        for k in range(1, n):
            L[k] = 0.8 * L[k - 1] + e[k, 2]
            X[k, 0] = 0.4 * X[k - 1, 0] + e[k, 0]
            X[k, 1] = 0.3 * X[k - 1, 1] + 0.5 * X[k - 1, 0] + e[k, 1]
            Y[k, 0] = 0.4 * Y[k - 1, 0] + 0.8 * L[k] + e[k, 0]
            Y[k, 1] = 0.3 * Y[k - 1, 1] + 0.8 * L[k - 1] + e[k, 1]
        des = hyp.EdgeDesign(1, (0, 1), [(1, 1)])
        rej_true += hyp.local_markov_p(X, des) < hyp.LM_ALPHA
        rej_lat += hyp.local_markov_p(Y, des) < hyp.LM_ALPHA
    assert rej_lat / 20 >= 0.3   # potencia medida 9/20: la prueba es parcial
    assert rej_true / 20 <= 0.15  # medido 1/20 (≈ α)


def test_local_markov_axis_it1010():
    """IT10-10: en ``_axes``, una fila descartada[factores] con _lm_p < LM_ALPHA baja a la clase 3."""
    from types import SimpleNamespace
    p = np.array([1e-9] * 6 + [0.9] * 4)
    H = pd.DataFrame({"dep_p": p, "dep_p_factores": p, "_fac_ok": True, "flags": "",
                      "direction_basis": "tiempo", "_lm_p": [0.5] * 5 + [0.001] + [np.nan] * 4})
    out = hyp._axes(H, 0.05, SimpleNamespace(available=True))
    assert (out.clase.iloc[:5] == 1).all()
    assert out.clase.iloc[5] == 3 and out.eje_C.iloc[5] == "no_distinguible[markov_local]"
    assert "markov_local_rechazado" in out["flags"].iloc[5]


def test_class1_q_threshold_it107():
    """IT10-7: en ``_axes``, una fila de la clase 1 con q_BY entre q/5 y q baja a la clase 3."""
    from types import SimpleNamespace
    p = np.array([1e-9] * 5 + [0.004] + [0.9] * 4)
    H = pd.DataFrame({"dep_p": p, "dep_p_factores": p, "_fac_ok": True, "flags": "",
                      "direction_basis": "tiempo"})
    q = 0.05
    out = hyp._axes(H, q, SimpleNamespace(available=True))
    assert out.eje_A.iloc[5] == "replicada" and out.eje_C.iloc[5] == "descartada[factores]"
    assert q / hyp.CLASS1_Q_DIV < out.dep_q.iloc[5] <= q
    assert out.clase.iloc[5] == 3 and "evidencia_clase1_insuficiente" in out["flags"].iloc[5]
    assert (out.clase.iloc[:5] == 1).all()
    assert not out["flags"].iloc[:5].str.contains("evidencia_clase1_insuficiente").any()


def _sim_nl_conf(r, eff):
    rng = np.random.default_rng(1000 + r)
    n = 500
    z = rng.standard_normal(n)
    x = 0.5 * z + 1.0 * (z ** 2 - 1) + rng.standard_normal(n)
    y = -0.5 * z + 0.9 * (z ** 2 - 1) + eff * x + rng.standard_normal(n)
    return x, y, z[:, None]


def test_nonlinear_gcm_it1011():
    """IT10-11: con confusión observada Z, Z², el GCM lineal pierde el tamaño y el aditivo no.
    Pisos fijados antes de medir: nulo ≤ 0.15, verdadera ≥ 0.8 (medido: 3/20 y 20/20)."""
    from causal_pipeline.hypotheses import gcm_p, nonlinear_gcm_p
    lin0 = np.mean([gcm_p(*_sim_nl_conf(r, 0.0)) < 0.05 for r in range(20)])
    nl0 = np.mean([nonlinear_gcm_p(*_sim_nl_conf(r, 0.0)) < 0.05 for r in range(20)])
    nl1 = np.mean([nonlinear_gcm_p(*_sim_nl_conf(r, 0.3)) < 0.05 for r in range(20)])
    assert lin0 >= 0.8          # la falla que se corrige
    assert nl0 <= 0.15
    assert nl1 >= 0.8
    x, y, _ = _sim_nl_conf(0, 0.3)
    assert nonlinear_gcm_p(x, y, None) == pytest.approx(gcm_p(x, y, None))


def test_collider_free_designs_it1012():
    """IT10-12: Z = {z, c} con c = x + y + e colisionador y z confusor observado. El diseño Z∖{c}
    separa el par nulo; con una arista verdadera todos los diseños rechazan.
    Pisos fijados antes de medir: nulo ≤ 0.15, verdadera ≥ 0.8 (medido: 1/20 y 20/20)."""
    from causal_pipeline.hypotheses import EdgeDesign, collider_free_designs, gcm_p, robust_z_p

    def sim(r, eff):
        rng = np.random.default_rng(2000 + r)
        n = 500
        z = rng.standard_normal(n)
        x = z + rng.standard_normal(n)
        y = z + eff * x + rng.standard_normal(n)
        c = x + y + rng.standard_normal(n)
        return np.column_stack([x, y, z, c])

    adj = {0: {1, 2, 3}, 1: {0, 2, 3}, 2: {0, 1}, 3: {0, 1}}
    d = [EdgeDesign(1, (0, 0), [(2, 0), (3, 0)])]
    red = collider_free_designs(d, 0, 1, adj)
    assert sorted(tuple(r.z) for r in red) == [((2, 0),), ((3, 0),)]

    def rate(eff):
        k = 0
        for r in range(20):
            X = sim(r, eff)
            y, x, Z, _ = d[0].build(X)
            k += gcm_p(x, y, Z) < 0.05 and max(robust_z_p(X, d, True), robust_z_p(X, red)) < 0.05
        return k / 20

    assert rate(0.0) <= 0.15
    assert rate(0.3) >= 0.8


def _it116_data(kind, seed, n=1500):
    rng = np.random.default_rng(seed)
    u = lambda: rng.uniform(-np.sqrt(3), np.sqrt(3), n)
    env = rng.integers(0, 3, n)
    mu = np.array([0.0, 1.0, 2.0])[env]
    L = u()
    if kind == "causal":
        s = mu + u(); t = 0.8 * s + u()
    else:  # confusor oculto, E sobre s
        s = mu + L + u(); t = L + u()
    df = pd.DataFrame({"s": s, "t": t, "d": 0.6 * s + u(), "c": 0.7 * t + u()})
    return df, pd.Series(env.astype(str), name="entorno")


def test_invariance_route_it116():
    """IT11-6b. Medido (informe_11, bloque 3500, 20 réplicas): causal 16/20; confusor, E sobre t
    e invertida 0/20. Aquí una réplica de cada uno (semillas del bloque 3500)."""
    import warnings
    out = {}
    for kind, seed in (("causal", 3500), ("confusor", 3520)):
        df, env = _it116_data(kind, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = generate_hypotheses(df, mode="tabular", environments=env, seed=seed).hypotheses
        st = h[(h.source == "s") & (h.target == "t")]
        out[kind] = st
    c = out["causal"]
    assert (c.eje_C == "descartada[invarianza]").any() and (c.clase == 1).any()
    f = out["confusor"]
    assert not ((f.clase == 1).any())
    # sin entornos del usuario la vía no actúa
    df, _ = _it116_data("causal", 3500)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h0 = generate_hypotheses(df, mode="tabular", seed=3500).hypotheses
    assert not (h0.eje_C == "descartada[invarianza]").any()

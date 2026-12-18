"""R36–R38, R40, R44–R46, R49–R50: hipótesis rankeadas con nivel de evidencia."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import causal_pipeline.api as api
from causal_pipeline import generate_hypotheses
from causal_pipeline import hypotheses as hyp
from causal_pipeline.benchmarks import hgen

FAST = dict(n_bootstrap=3, algorithms=["pc", "ges"], latent_check=False)
FAST_TS = dict(n_bootstrap=3, algorithms=["pcmciplus"], latent_check=False, split_halves=False)
ROOT = Path(__file__).resolve().parents[1]


def _pair(n=2000, b=0.5, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    w = rng.standard_normal(n)
    y = b * x + 0.7 * w + rng.standard_normal(n)
    return pd.DataFrame({"X": x, "W": w, "Y": y})


# ── R36 ──────────────────────────────────────────────────

def test_split_disjoint_tabular():
    df = _pair(600)
    a = generate_hypotheses(df, seed=3, **FAST)
    b = generate_hypotheses(df, seed=3, **FAST)
    c = generate_hypotheses(df, seed=4, **FAST)
    D, C = set(a.split["D_index"]), set(a.split["C_index"])
    assert not D & C and D | C == set(df.index) and len(C) == int(np.ceil(0.5 * len(df)))
    assert a.split == b.split and a.split["C_index"] != c.split["C_index"]


def test_split_contiguous_ts():
    df = hgen.ts_frame(hgen.simulate_var(hgen.stabilize(hgen.make_links(4, 2, 0), 4), 4, 400, 0))
    r = generate_hypotheses(df, **FAST_TS)
    s = r.split
    assert s["D"][1] + s["gap"] < s["C"][0]
    assert s["gap"] == r.discovery.config["tau_max"] + r.discovery.config["block_length"]
    assert s["C"][0] == s["D"][1] + 1 + s["gap"]


def test_discovery_never_sees_C(monkeypatch):
    seen = {}
    real = api.discover

    def spy(data, **kw):
        seen["index"] = list(data.index)
        seen["n"] = len(data)
        return real(data, **kw)
    monkeypatch.setattr(api, "discover", spy)
    df = _pair(500)
    r = generate_hypotheses(df, **FAST)
    assert seen["n"] == r.split["n_D"]
    assert not set(seen["index"]) & set(r.split["C_index"])


def test_confirm_frac_validated():
    with pytest.raises(ValueError, match="confirm_frac"):
        generate_hypotheses(_pair(300), confirm_frac=0.9, **FAST)


# ── R37 ──────────────────────────────────────────────────

def test_confirm_true_edge():
    r = generate_hypotheses(_pair(2000), **FAST)
    h = r.hypotheses
    row = h[h.source.isin(["X", "Y"]) & h.target.isin(["X", "Y"])].iloc[0]
    assert row.confirm_p < 1e-6 and bool(row.confirm_sign_agree)


def test_confirm_null():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((500, 2))
    hits = 0
    for _ in range(200):
        x, y = rng.standard_normal((2, 500))
        hits += hyp.parcorr_test(y, x, Z)[1] < 0.05
    assert 0.02 <= hits / 200 <= 0.08


def test_mci_set_ts():
    s, t, u, w = 0, 1, 2, 3
    parents = {t: {(t, 1), (u, 2), (s, 1)}, s: {(w, 1), (s, 1)}}
    d = hyp.confirm_design(s, t, 1, parents, "timeseries", tau_max=2)
    assert d.x == (s, 1)
    assert {(t, 1), (t, 2), (u, 2), (w, 2), (s, 2)} <= set(d.z)
    assert (s, 1) not in d.z
    dt = hyp.confirm_design(s, t, 0, {t: {(u, 0), (s, 0)}}, "tabular", tau_max=0)
    assert dt.z == [(u, 0)]


# ── R38 ──────────────────────────────────────────────────

def test_by_applied():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(0)
    p = np.r_[rng.uniform(0, 1e-4, 10), rng.uniform(0, 1, 40)]
    sign = rng.random(50) < 0.8
    q = hyp.by_qvalues(p)
    np.testing.assert_allclose(q, multipletests(p, method="fdr_by")[1], atol=1e-12)
    rep = hyp.replicated_mask(q, sign, np.zeros(50, bool), 0.05)
    assert rep.sum() == int(np.sum((q <= 0.05) & sign))
    p2 = p.copy(); p2[3] = np.nan
    q2 = hyp.by_qvalues(p2)
    assert np.isnan(q2[3]) and not hyp.replicated_mask(q2, sign, np.zeros(50, bool), 0.05)[3]


# ── R40 ──────────────────────────────────────────────────

def test_shift_kills_common_seasonality():
    ok, n_cand = 0, 0
    for seed in range(10):
        r = generate_hypotheses(hgen.seasonal_common(seed, T=240), **FAST_TS)
        h = r.hypotheses
        n_cand += len(h)
        ok += not (h.placebo_shift_p <= 0.05).any()
    assert ok >= 8
    assert n_cand > 0  # no es vacío: hay aristas candidatas espurias en D


def _pilot_var(seed, p=5, T=500):
    links = hgen.stabilize(hgen.make_links(p, 3, seed), p, 0.95)
    X = hgen.simulate_var(links, p, T, seed)
    return (X - X.mean(0)) / X.std(0), links


def test_shift_keeps_true_lagged():
    rng = np.random.default_rng(0)
    good = tot = 0
    for seed in range(6):
        X, links = _pilot_var(seed)
        parents = {}
        for (i, j, l) in links:
            parents.setdefault(j, set()).add((i, l))
        for (i, j, l) in links:
            if i == j:
                continue
            par = {k: v - {(i, l)} if k == j else v for k, v in parents.items()}
            d = hyp.confirm_design(i, j, l, par, "timeseries", 3)
            y, x, Z, tt = d.build(X)
            r = hyp.parcorr_test(y, x, Z)[0]
            good += hyp._placebo_shift(X, d, r, "timeseries", 99, rng, None, tt) <= 0.05
            tot += 1
    assert good / tot >= 0.9


def test_lead_conditions_on_source_past():
    base = hyp.confirm_design(0, 1, 2, {}, "timeseries", 3)
    ld = hyp.lead_design(base, 1, 3)
    assert ld.x == (0, -1)
    assert {(0, k) for k in range(0, 2 + 3 + 1)} <= set(ld.z)
    assert set(base.z) <= set(ld.z)


def test_placebo_runtime():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((1000, 12))
    t0 = time.perf_counter()
    for e in range(40):
        s, t = e % 12, (e + 1 + e // 12) % 12
        par = {t: {((t + 2) % 12, 1), ((t + 3) % 12, 2)}, s: {((s + 5) % 12, 1)}}
        d = hyp.confirm_design(s, t, 1 + e % 3, par, "timeseries", 3)
        y, x, Z, tt = d.build(X)
        r = hyp.parcorr_test(y, x, Z)[0]
        hyp._placebo_shift(X, d, r, "timeseries", 99, rng, None, tt)
        for h in (1, 2, 3, 12):
            yl, xl, Zl, _ = hyp.lead_design(d, h, 3).build(X)
            hyp.parcorr_test(yl, xl, Zl)
    assert time.perf_counter() - t0 < 20


# ── R44 ──────────────────────────────────────────────────

def test_novelty_hook_separate():
    df = _pair(1000)
    a = generate_hypotheses(df, **FAST)
    b = generate_hypotheses(df, edge_scorers=[lambda e: pd.Series(0.3, index=e.index, name="novelty")],
                            **FAST)
    assert b.hypotheses.novelty.eq(0.3).all() and b.hypotheses.rank_novelty.notna().all()
    assert a.hypotheses.novelty.isna().all() and a.hypotheses.rank_novelty.isna().all()
    pd.testing.assert_series_equal(a.hypotheses.rank_evidence, b.hypotheses.rank_evidence)
    pd.testing.assert_series_equal(a.hypotheses.evidence_level, b.hypotheses.evidence_level)


def test_no_llm_calls():
    import re
    pat = re.compile(r"openai|anthropic|llm\(")
    hits = [p for p in (ROOT / "causal_pipeline").rglob("*.py") if pat.search(p.read_text(encoding="utf-8"))]
    assert not hits


# ── R45 ──────────────────────────────────────────────────

def test_text_contains():
    r = generate_hypotheses(_pair(1000), **FAST)
    row = r.hypotheses.iloc[0]
    assert row.source in row.hypothesis_text and row.target in row.hypothesis_text
    # hyp-2.0 (R52′): el texto informa la clase y los ejes; el nivel 0–4 es una columna deprecada
    assert f"Clase {int(row.clase)}" in row.hypothesis_text and "no usados" in row.hypothesis_text
    fake = dict(row)
    fake.update(flags="no_invariante", evidence_level=2, evidence_label="replicada")
    assert "inestable" in hyp._text(fake, "tabular")
    assert "(t−" not in row.hypothesis_text


# ── R46 ──────────────────────────────────────────────────

def test_dml_confirm():
    covered = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        n = 2000
        w = rng.standard_normal(n)
        x = 0.6 * w + rng.standard_normal(n)
        y = 0.5 * x + 0.7 * w + rng.standard_normal(n)
        # efecto estandarizado verdadero: 0.5·sd(X)/sd(Y) (poblacional)
        vx = 0.36 + 1
        vy = 0.25 * vx + 0.49 + 2 * 0.5 * 0.7 * 0.6 + 1
        true = 0.5 * np.sqrt(vx) / np.sqrt(vy)
        out = hyp._dml_confirm(y, x, w[:, None], seed)
        covered += out["effect_ci_low"] <= true <= out["effect_ci_high"]
    assert covered >= 9


def test_dml_integration_and_ts_error():
    r = generate_hypotheses(_pair(800), confirm_method="dml", **FAST)
    assert r.hypotheses.effect_ci_low.notna().any()
    df = hgen.ts_frame(np.random.default_rng(0).standard_normal((300, 3)))
    with pytest.raises(ValueError, match="dml"):
        generate_hypotheses(df, confirm_method="dml", **FAST_TS)


# ── R36 guardas / salida ─────────────────────────────────

def test_outputs_and_schema(tmp_path):
    r = generate_hypotheses(_pair(600), **FAST)
    assert list(r.hypotheses.columns) == hyp.HYP_COLUMNS
    assert r.hypotheses.attrs["schema_version"] == "hyp-2.5"
    r.to_csv(tmp_path / "h.csv"); r.to_json(tmp_path / "h.json")
    assert len(pd.read_csv(tmp_path / "h.csv")) == len(r.hypotheses)
    assert "NO es probabilidad" in r.summary()
    assert {"discover", "post"} <= set(r.timings)


def test_self_loops_separated():
    df = hgen.ts_frame(hgen.simulate_var(hgen.stabilize(hgen.make_links(4, 2, 1), 4), 4, 400, 1))
    r = generate_hypotheses(df, **FAST_TS)
    assert (r.self_loops.source == r.self_loops.target).all() and len(r.self_loops)
    assert (r.hypotheses.source != r.hypotheses.target).all()


# ── R49 ──────────────────────────────────────────────────

def test_cli_hypotheses_writes(tmp_path):
    from click.testing import CliRunner
    from causal_pipeline import cli
    p = tmp_path / "d.csv"
    _pair(400).to_csv(p, index=False)
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.main, ["hypotheses", str(p), "--mode", "tabular", "--out", str(out),
                                        "--n-bootstrap", "2", "--confirm-frac", "0.5"])
    assert res.exit_code == 0, res.output
    for f in ("hypotheses.csv", "self_loops.csv", "result.json"):
        assert (out / f).exists()


# ── R50 ──────────────────────────────────────────────────

def test_readme_honest():
    txt = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "no garantiza" in txt and "máximo es 3" in txt and "92" in txt
    assert "H4" in txt and "AUC 0.50" in txt
    assert "nivel 4" in txt and "potencia" in txt and "T = 1000" in txt


def test_confirmation_insufficient_flag():
    rng = np.random.default_rng(0)
    n = 120
    x = rng.standard_normal(n); w = rng.standard_normal(n)
    y = 1.5 * x + 1.5 * w + rng.standard_normal(n)
    r = generate_hypotheses(pd.DataFrame({"X": x, "W": w, "Y": y}), confirm_frac=0.2, **FAST)
    h = r.hypotheses
    assert len(h)
    assert h["flags"].str.contains("confirmacion_insuficiente").all()
    assert h.confirm_p.isna().all() and (h.evidence_level <= 1).all()
    assert any("pocas observaciones" in w for w in r.warnings)


def test_C_rows_do_not_affect_D():
    """REV5-3: alterar las filas de C no cambia nada del descubrimiento en D."""
    df = _pair(600, seed=1)
    a = generate_hypotheses(df, seed=2, **FAST)
    C = a.split["C_index"]
    df2 = df.copy()
    rng = np.random.default_rng(9)
    df2.loc[C] = rng.permutation(df2.loc[C].to_numpy())  # mezcla los valores entre filas de C
    df2.loc[C, "Y"] = rng.standard_normal(len(C))        # y destruye Y en C
    b = generate_hypotheses(df2, seed=2, **FAST)
    assert a.split == b.split
    drop = ["strength", "p_value", "q_value"]
    pd.testing.assert_frame_equal(a.discovery.edges.drop(columns=drop), b.discovery.edges.drop(columns=drop))
    pd.testing.assert_frame_equal(a.discovery.edges, b.discovery.edges)


def test_D_rows_do_not_affect_confirmation():
    """S1: con el mismo grafo de D (mismo Z), alterar D no cambia las estadísticas de C."""
    df = _pair(1000, seed=3)
    a = generate_hypotheses(df, seed=2, **FAST)
    D = a.split["D_index"]
    df2 = df.copy()
    df2.loc[D] = df2.loc[D] * 1.0001 + 1e-4  # cambio mínimo: mismo grafo en D
    b = generate_hypotheses(df2, seed=2, **FAST)
    cols = ["source", "target", "lag"]
    assert a.hypotheses[cols].equals(b.hypotheses[cols])
    np.testing.assert_allclose(a.hypotheses.confirm_stat, b.hypotheses.confirm_stat, rtol=0, atol=1e-12)
    assert a.config["placebo_null"] == "permutacion"

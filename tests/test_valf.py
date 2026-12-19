"""Cambios VALF-n (validación final independiente): presupuesto de rezagos con la división D/C,
desacuerdo entre mitades y diagnóstico de confusores con p > 30."""
import numpy as np
import pandas as pd

from causal_pipeline import discover, generate_hypotheses


def _lag2_panel(p=12, T=140, seed=0):
    """p series AR(1); x0(t−2) → x1(t) fuerte. Con T/2 la regla p·tau ≤ 0.3·T da tau=1."""
    rng = np.random.default_rng(seed)
    X = np.zeros((T + 100, p))
    E = rng.standard_normal((T + 100, p))
    for t in range(2, T + 100):
        X[t] = 0.4 * X[t - 1] + E[t]
        X[t, 1] += 0.9 * X[t - 2, 0]
    return pd.DataFrame(X[100:], columns=[f"v{i}" for i in range(p)])


FAST = dict(n_bootstrap=8, latent_check=False, split_halves=False, n_placebo=19)


# ── VALF-1 (F13): la división D/C no reduce tau_max ─────

def test_discover_lag_budget_T_controls_rule():
    df = _lag2_panel(T=70)
    kw = dict(n_bootstrap=4, latent_check=False, split_halves=False, mode="timeseries")
    r1 = discover(df, **kw)
    assert r1.config["tau_max"] == 1 and r1.config["tau_max_requested"] == 3
    w = [x for x in r1.warnings if "tau_max reducido" in x]
    assert w and "3 (por defecto)" in w[0] and "a 1 (aplicado)" in w[0]
    assert "rezago > 1 NO pueden detectarse" in w[0]
    r2 = discover(df, lag_budget_T=140, **kw)
    assert r2.config["tau_max"] == 3 and r2.config["lag_budget_T"] == 140
    assert not any("tau_max reducido" in x for x in r2.warnings)
    r3 = discover(df, tau_max=2, **kw)
    assert any("de 2 (pedido) a 1 (aplicado)" in x for x in r3.warnings)


def test_hypotheses_keep_lag2_with_split():
    df = _lag2_panel()
    kw = {k: v for k, v in FAST.items() if k != "n_placebo"}
    r = generate_hypotheses(df, mode="timeseries", seed=0, n_placebo=19, **kw)
    assert r.config["tau_max"] == 3 and r.config["tau_max_requested"] == 3
    assert r.config["lag_budget_T"] == len(df)
    H = r.hypotheses
    assert ((H.source == "v0") & (H.target == "v1") & (H.lag == 2)).any()
    assert not any("tau_max reducido" in x for x in r.discovery.warnings)


def test_hypotheses_warn_when_tau_reduced():
    df = _lag2_panel(p=12, T=80)  # 0.3·80 = 24 → con p=12, tau=2 (pedido 3)
    kw = {k: v for k, v in FAST.items() if k != "n_placebo"}
    r = generate_hypotheses(df, mode="timeseries", seed=0, n_placebo=19, **kw)
    assert r.config["tau_max"] == 2
    assert any("tau_max aplicado = 2 < pedido = 3" in x and "rezago > 2" in x for x in r.warnings)


def test_hypotheses_lag_budget_T_user_override():
    df = _lag2_panel()
    kw = {k: v for k, v in FAST.items() if k != "n_placebo"}
    r = generate_hypotheses(df, mode="timeseries", seed=0, n_placebo=19, lag_budget_T=70, **kw)
    assert r.config["tau_max"] == 1


# ── VALF-3 (F15): confusor_check con p > max_vars_full en series ─

def _chain_with_noise(p=7, T=300, seed=0):
    """x0(t−1) → x1(t), x1(t−1) → x2(t); el resto AR(1) independiente."""
    rng = np.random.default_rng(seed)
    X = np.zeros((T + 50, p))
    E = rng.standard_normal((T + 50, p))
    for t in range(1, T + 50):
        X[t] = 0.3 * X[t - 1] + E[t]
        X[t, 1] += 0.8 * X[t - 1, 0]
        X[t, 2] += 0.8 * X[t - 1, 1]
    return pd.DataFrame(X[50:], columns=[f"v{i}" for i in range(p)])


def test_local_latent_check_runs_when_p_exceeds_limit():
    from causal_pipeline import Budget
    df = _chain_with_noise()
    r = discover(df, mode="timeseries", n_bootstrap=6, split_halves=False, tau_max=2,
                 budget=Budget(max_vars_full=5))
    cons = r.edges[r.edges.in_consensus & (r.edges.source != r.edges.target)]
    assert len(cons)
    assert r.diagnostics["latent_check"]["method"] == "lpcmci_local"
    assert (cons.confusor_check != "no_evaluado").any()
    assert any("confusores LOCAL" in w for w in r.warnings)
    assert not any("omitido por tamaño" in w for w in r.warnings)
    out = r.edges[~r.edges.in_consensus]
    assert (out.confusor_check == "no_evaluado").all()


def test_local_latent_marks_matches_full_on_active_subgraph():
    from causal_pipeline.discovery import checks
    df = _chain_with_noise()
    X = ((df - df.mean()) / df.std()).to_numpy()
    names = list(df.columns)
    edges = pd.DataFrame({"source": ["v0", "v1", "v3"], "target": ["v1", "v2", "v4"],
                          "lag": [1, 1, 1], "in_consensus": [True, True, False],
                          "adjacency_freq": [1.0, 1.0, 0.1]})
    marks, info = checks.local_latent_marks(edges, X, names, 0.01, 2, max_vars=5)
    assert info["scope"] == "subgrafo_activo" and info["n_active"] == 3
    G = checks._lpcmci_graph(X[:, :3], names[:3], 0.01, 2)
    assert marks[:2] == [str(G[0, 1, 1]), str(G[1, 2, 1])] and marks[2] == "n/a"
    marks2, info2 = checks.local_latent_marks(edges, X, names, 0.01, 2, max_vars=2)
    assert info2["scope"] == "vecindario_por_arista" and info2["n_runs"] == 2
    assert all(m != "n/a" for m in marks2[:2]) and marks2[2] == "n/a"


# ── VALF-2 (F14): desacuerdo_mitades informa, no resta ─

def test_desacuerdo_mitades_is_info_only():
    """El efecto a→b falta en la 2.ª mitad de D pero está en C: lleva la bandera
    desacuerdo_mitades, que ya no resta nivel (VALF-2) y se explica en el texto."""
    rng = np.random.default_rng(3)
    T = 1200
    X = np.zeros((T, 4))
    E = rng.standard_normal((T, 4))
    for t in range(1, T):
        X[t] = 0.3 * X[t - 1] + E[t]
        X[t, 1] += (0.0 if 300 <= t < 600 else 0.9) * X[t - 1, 0]  # ausente en la 2.ª mitad de D
        X[t, 3] += 0.6 * X[t - 1, 2]
    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    r = generate_hypotheses(df, mode="timeseries", seed=0, n_placebo=19, n_bootstrap=8,
                            latent_check=False, tau_max=1)
    ab = r.hypotheses.set_index(["source", "target", "lag"]).loc[("a", "b", 1)]
    assert ab.half_agreement < 0.5 and "desacuerdo_mitades" in ab["flags"]
    assert "penalizacion" not in ab.evidence_reasons
    assert ab.evidence_level == 3, ab.evidence_reasons
    assert "no resta nivel" in ab.hypothesis_text


# ── REV7-2: corrección de la rama por vecindario (orientación y elección de vecinos) ─

def _fake_graph_recorder(calls):
    def fake(X, names, alpha, tau_max):
        calls.append(tuple(names))
        p = len(names)
        G = np.empty((p, p, tau_max + 1), dtype=object)
        for i in range(p):
            for j in range(p):
                for k in range(tau_max + 1):
                    G[i, j, k] = f"{names[i]}>{names[j]}@{k}"
        return G
    return fake


def test_local_latent_marks_neighbourhood_orientation_and_neighbours(monkeypatch):
    from causal_pipeline.discovery import checks
    calls: list = []
    monkeypatch.setattr(checks, "_lpcmci_graph", _fake_graph_recorder(calls))
    names = [f"v{i}" for i in range(6)]
    X = np.zeros((50, 6))
    # v0–v1 con vecinos v2 (freq 0.9) y v3 (0.6) de v0, y v4 (0.7) de v1; v5 fuera del consenso
    edges = pd.DataFrame({
        "source": ["v0", "v0", "v0", "v4", "v3"],
        "target": ["v1", "v2", "v3", "v1", "v5"],
        "lag": [1, 0, 2, 1, 1],
        "in_consensus": [True, True, True, True, False],
        "adjacency_freq": [1.0, 0.9, 0.6, 0.7, 0.1]})
    marks, info = checks.local_latent_marks(edges, X, names, 0.01, 2, max_vars=3)
    assert info["scope"] == "vecindario_por_arista"
    # orientación source→target y rezago exacto en cada vecindario
    assert marks[:4] == ["v0>v1@1", "v0>v2@0", "v0>v3@2", "v4>v1@1"] and marks[4] == "n/a"
    # v0–v1 conserva el vecino de mayor adjacency_freq (v2: 0.9 > v4: 0.7 > v3: 0.6)
    assert calls[0] == ("v0", "v1", "v2")
    assert all(len(c) == 3 for c in calls)


def test_local_latent_marks_max_vars_below_two_never_exceeds_pair(monkeypatch):
    from causal_pipeline.discovery import checks
    calls: list = []
    monkeypatch.setattr(checks, "_lpcmci_graph", _fake_graph_recorder(calls))
    names = ["a", "b", "c", "d"]
    edges = pd.DataFrame({"source": ["a", "a", "c"], "target": ["b", "c", "d"], "lag": [1, 1, 1],
                          "in_consensus": [True, True, True], "adjacency_freq": [1.0, 0.9, 0.8]})
    marks, _ = checks.local_latent_marks(edges, np.zeros((20, 4)), names, 0.01, 1, max_vars=1)
    assert marks == ["a>b@1", "a>c@1", "c>d@1"]
    assert all(len(c) == 2 for c in calls)


# ── REV7-3: posible_confusor_local solo informa ─

def test_posible_confusor_local_is_info_only():
    from causal_pipeline.hypotheses import INFO_FLAGS, PENALTIES, evidence_level
    BASE4 = dict(stable=True, replicated=True, shift_ok=True, lead_fail=False,
                 invariance_status="invariante", icp_parent=np.nan)
    assert "posible_confusor_local" in INFO_FLAGS and "posible_confusor_local" not in PENALTIES
    lvl, _ = evidence_level(**BASE4, flags=["posible_confusor_local"])
    lvl_full, _ = evidence_level(**BASE4, flags=["posible_confusor"])
    assert lvl == 4 and lvl_full == 3


def _ts_chain(T=300, seed=1):
    rng = np.random.default_rng(seed)
    X = np.zeros((T + 50, 4))
    E = rng.standard_normal((T + 50, 4))
    for t in range(1, T + 50):
        X[t] = 0.3 * X[t - 1] + E[t]
        X[t, 1] += 0.8 * X[t - 1, 0]
        X[t, 2] += 0.8 * X[t - 1, 1]
    return pd.DataFrame(X[50:], columns=["a", "b", "c", "d"])


def _force_marks(monkeypatch, method):
    """Hace que todo par candidato quede no_descartado ('o-o'), con el método indicado."""
    from causal_pipeline.discovery import checks

    def full(edges, *a, **k):
        return ["o-o"] * len(edges), "lpcmci"

    def local(edges, *a, **k):
        return ["o-o"] * len(edges), {"method": "lpcmci_local", "n_active": 3,
                                      "scope": "subgrafo_activo"}
    monkeypatch.setattr(checks, "latent_marks", full)
    monkeypatch.setattr(checks, "local_latent_marks", local)
    return method


def test_rev7_3_wiring_local_vs_full(monkeypatch):
    """REV7-3 de punta a punta: con el diagnóstico local la bandera es informativa (no resta);
    con el completo es la penalización posible_confusor."""
    from causal_pipeline import api
    df = _ts_chain()
    kw = dict(mode="timeseries", n_bootstrap=4, split_halves=False, n_placebo=19,
              latent_check=True)
    _force_marks(monkeypatch, "full")
    r_full = generate_hypotheses(df, **kw)
    # p=4 ≤ max_vars_full → diagnóstico completo
    h_full = r_full.hypotheses
    assert len(h_full)
    assert h_full["flags"].str.contains(r"posible_confusor(?!_local)").all()
    assert not h_full["flags"].str.contains("posible_confusor_local").any()
    # forzar el camino local bajando el límite
    r_loc = generate_hypotheses(df, budget=api.Budget(max_vars_full=2), **kw)
    h_loc = r_loc.hypotheses
    assert len(h_loc)
    assert h_loc["flags"].str.contains("posible_confusor_local").all()
    assert not h_loc["flags"].str.contains(r"posible_confusor(?!_local)").any()
    # misma arista: el modo local nunca baja el nivel respecto al completo
    m = h_full.merge(h_loc, on=["source", "target", "lag"], suffixes=("_f", "_l"))
    assert len(m) and (m.evidence_level_l >= m.evidence_level_f).all()


def test_readme_lists_desacuerdo_mitades_as_info_only():
    """REV7 H1: en el README, desacuerdo_mitades y posible_confusor_local están en la lista que
    solo informa, no en la de penalizaciones."""
    from pathlib import Path
    txt = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    i = txt.index("Penalizaciones de −1:")
    j = txt.index("Solo informan, sin restar:", i)
    pen, info = txt[i:j], txt[j:j + 400]
    for f in ("desacuerdo_mitades", "posible_confusor_local"):
        assert f not in pen and f in info
    assert "posible_confusor" in pen

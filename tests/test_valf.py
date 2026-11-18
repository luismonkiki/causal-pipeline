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

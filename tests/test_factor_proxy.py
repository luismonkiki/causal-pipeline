"""8b: guardia de factores — nula corregida por el error de medida del puntaje de factor."""
import numpy as np
from scipy import stats

from causal_pipeline.factors import estimate_factors, var_innovations
from causal_pipeline.hypotheses import one_sided_p


def _latent_panel(seed, p=30, k=10, T=1000):
    rng = np.random.default_rng(seed)
    lam = np.zeros(p)
    lam[:k] = rng.uniform(0.5, 1.0, k) * rng.choice([-1, 1], k)
    L = np.zeros(T)
    X = np.zeros((T, p))
    e = rng.standard_t(5, (T, p))
    eL = rng.standard_t(5, T)
    for t in range(1, T):
        L[t] = 0.8 * L[t - 1] + eL[t]
        X[t] = 0.3 * X[t - 1] + e[t] + lam * L[t]
    return X


def test_one_sided_p_shift_reduces_to_usual():
    assert one_sided_p(0.1, 500, 1.0) == one_sided_p(0.1, 500, 1.0, 0.0)
    assert one_sided_p(0.1, 500, 1.0, 0.08) > one_sided_p(0.1, 500, 1.0)
    # r0 de signo contrario a σ no relaja ni endurece: la nula sigue en 0
    assert one_sided_p(0.1, 500, 1.0, -0.08) == one_sided_p(0.1, 500, 1.0)


def _emp_partial(Uz, fm, s, t, excl):
    keep, W = fm.loadings(excl)
    F = Uz[:, keep] @ W
    Q = np.column_stack([np.ones(len(F)), F])
    ra = Uz[:, s] - Q @ np.linalg.lstsq(Q, Uz[:, s], rcond=None)[0]
    rb = Uz[:, t] - Q @ np.linalg.lstsq(Q, Uz[:, t], rcond=None)[0]
    return float(stats.pearsonr(ra, rb)[0])


def test_proxy_residual_matches_empirical_partial():
    """r0 analítico ≈ correlación parcial empírica de dos cargadas dado F (sin arista), y crece
    cuando la exclusión de t y de sus «descendientes» deja a F(t) con pocos indicadores."""
    X = _latent_panel(1)
    Xz = (X - X.mean(0)) / X.std(0)
    fm = estimate_factors(Xz, [f"X{i}" for i in range(30)], 1)
    assert fm.k == 1
    U = var_innovations(Xz, 1)
    Uz = (U - U.mean(0)) / U.std(0)
    small, big = (1,), (1, 2, 3, 4, 5, 6, 7, 8)
    r_small = [abs(fm.proxy_residual_corr(s, 1, small)) for s in (0, 9)]
    r_big = [abs(fm.proxy_residual_corr(s, 1, big)) for s in (0, 9)]
    assert np.mean(r_big) > np.mean(r_small)
    for excl in (small, big):
        for s in (0, 9):
            r0 = fm.proxy_residual_corr(s, 1, excl)
            assert abs(_emp_partial(Uz, fm, s, 1, excl) - r0) < 3 / np.sqrt(len(Uz))


def test_proxy_residual_zero_outside_factor():
    X = _latent_panel(2)
    fm = estimate_factors((X - X.mean(0)) / X.std(0), [f"X{i}" for i in range(30)], 1)
    assert fm.proxy_residual_corr(20, 21, (21,)) == 0.0
    assert fm.proxy_residual_corr(0, 21, (21,)) == 0.0


def test_axis_C_requires_both_designs():
    """8b: si solo el diseño con factores rechaza, el eje C no descarta el confusor."""
    import pandas as pd
    from types import SimpleNamespace

    from causal_pipeline.hypotheses import _axes
    n = 40
    H = pd.DataFrame({"flags": [""] * n, "direction_basis": ["tiempo"] * n,
                      "dep_p": [1e-12, 0.5] + [0.9] * (n - 2),
                      "dep_p_factores": [1e-12, 1e-12] + [0.9] * (n - 2),
                      "_fac_ok": [True] * n})
    H = _axes(H, 0.05, SimpleNamespace(available=True))
    assert H.eje_C[0] == "descartada[factores]" and H.clase[0] == 1
    assert H.eje_C[1] == "no_distinguible[solo_con_factores]" and H.clase[1] == 3


def test_class5_substate_rules():
    """TEORIA §9: subestados de la clase 5; nunca «not_replicated» sin potencia calculable."""
    from causal_pipeline.hypotheses import class5_substate
    base = dict(clase=5, eje_A="no_replicada", dep_p_A=0.4, _lb_p=0.5, strength_D=0.3, _se_std=0.05)
    assert class5_substate({**base, "clase": 3}) == ""
    assert class5_substate({**base, "eje_A": "artefacto[determinista]"}) == "artifact_suspected"
    assert class5_substate({**base, "dep_p_A": float("nan")}) == "not_evaluable"
    assert class5_substate({**base, "_lb_p": 0.001}) == "invalid_test"
    assert class5_substate({**base, "strength_D": float("nan")}) == "not_evaluable"
    assert class5_substate(base) == "not_replicated"            # 0.3/0.05 = 6 ⇒ potencia ≈ 1
    assert class5_substate({**base, "strength_D": 0.05}) == "insufficient_power"
    # IT9-10: 0.15/0.05 = 3 daría potencia 0.91 con el efecto de D; con el límite inferior al 80 %
    # (0.15 − 1.28·0.05) la potencia es ≈ 0.53 ⇒ falta de potencia, no «no replicada».
    assert class5_substate({**base, "strength_D": 0.15}) == "insufficient_power"
    # IT10-1: mecanismo inestable y diseños de la IU en desacuerdo (antes que la potencia)
    assert class5_substate({**base, "invariance_status": "no_invariante"}) == "unstable_mechanism"
    assert class5_substate({**base, "_iu_disagree": True}) == "designs_disagree"
    assert class5_substate({**base, "_iu_disagree": True, "_lb_p": 0.001}) == "invalid_test"

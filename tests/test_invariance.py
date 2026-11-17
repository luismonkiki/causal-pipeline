"""R41: invarianza por arista."""
import numpy as np
import pandas as pd
import pytest

from causal_pipeline import generate_hypotheses
from causal_pipeline import hypotheses as hyp
from causal_pipeline.benchmarks import hgen

FAST = dict(n_bootstrap=3, algorithms=["pc", "ges"], latent_check=False)
FAST_TS = dict(n_bootstrap=3, algorithms=["pcmciplus"], latent_check=False, split_halves=False)


def _xy_status(df, env):
    r = generate_hypotheses(df, environments=env, **FAST)
    h = r.hypotheses
    row = h[h.source.isin(["X", "Y"]) & h.target.isin(["X", "Y"])]
    return row.invariance_status.iloc[0] if len(row) else None


def test_invariant_true_edge():
    ok = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        n = 2000
        env = rng.integers(0, 2, n)
        x = np.where(env == 1, 1.0 + 2.0 * rng.standard_normal(n), rng.standard_normal(n))
        y = 0.6 * x + rng.standard_normal(n)
        ok += _xy_status(pd.DataFrame({"X": x, "Y": y}), pd.Series(env)) == "invariante"
    assert ok >= 9


def test_spurious_latent_shift_detected():
    ok = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        n = 2000
        env = rng.integers(0, 2, n)
        L = rng.standard_normal(n) * np.where(env == 1, 2.0, 1.0)
        x = 0.8 * L + rng.standard_normal(n)
        y = 0.8 * L + rng.standard_normal(n)
        ok += _xy_status(pd.DataFrame({"X": x, "Y": y}), pd.Series(env)) == "no_invariante"
    assert ok >= 8


def test_flip_detected():
    hit = tot = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        T = 1000
        X = np.zeros((T, 3))
        for t in range(1, T):
            sgn = -1.0 if t >= 750 else 1.0  # el cambio cae dentro de C (segunda mitad)
            X[t, 0] = 0.5 * X[t - 1, 0] + rng.standard_normal()
            X[t, 1] = 0.4 * X[t - 1, 1] + sgn * 0.6 * X[t - 1, 0] + rng.standard_normal()
            X[t, 2] = 0.4 * X[t - 1, 2] + sgn * 0.6 * X[t - 1, 1] + rng.standard_normal()
        r = generate_hypotheses(hgen.ts_frame(X), seed=seed, **FAST_TS)
        h = r.hypotheses
        true = h[((h.source == "X0") & (h.target == "X1")) | ((h.source == "X1") & (h.target == "X2"))]
        true = true[true.lag == 1]
        hit += int((true.invariance_status == "no_invariante").sum())
        tot += len(true)
    assert tot >= 10 and hit / tot >= 0.9


def test_icp_matches_package():
    causalicp = pytest.importorskip("causalicp")
    rng = np.random.default_rng(0)
    envs, ys, Xs = [], [], []
    for e, sc in enumerate([1.0, 2.0]):
        X = rng.standard_normal((300, 9)) * sc
        y = 0.8 * X[:, 0] + rng.standard_normal(300)
        Xs.append(X); ys.append(y); envs.append(np.full(300, e))
    X, y, env = np.vstack(Xs), np.concatenate(ys), np.concatenate(envs)
    ref = causalicp.fit([np.column_stack([X[env == e], y[env == e]]) for e in (0, 1)], 9,
                        verbose=False, color=False).estimate
    assert ref == {0}
    got, note = hyp.icp_parent_check(y, X, env, 0)
    assert got is True and note == "icp_ok"
    got2, _ = hyp.icp_parent_check(y, X, env, 3)
    assert got2 is False

"""R39: entornos."""
import numpy as np
import pandas as pd
import pytest

from causal_pipeline import PriorKnowledge, generate_hypotheses
from causal_pipeline.benchmarks import hgen

FAST = dict(n_bootstrap=3, algorithms=["pc", "ges"], latent_check=False)
FAST_TS = dict(n_bootstrap=3, algorithms=["pcmciplus"], latent_check=False, split_halves=False)


def test_auto_blocks_ts():
    links = hgen.stabilize(hgen.make_links(3, 2, 0), 3)
    df = hgen.ts_frame(hgen.simulate_var(links, 3, 640, 0))
    r = generate_hypotheses(df, confirm_frac=0.5, **FAST_TS)
    n_c = r.split["n_C"]
    assert n_c >= 300 and r.environments["K"] == 3
    sizes = list(r.environments["sizes"].values())
    assert max(sizes) - min(sizes) <= 1 and sum(sizes) == n_c


def test_tabular_auto_none():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(800)
    df = pd.DataFrame({"X": x, "Y": 0.6 * x + rng.standard_normal(800)})
    r = generate_hypotheses(df, **FAST)
    assert (r.hypotheses.invariance_status == "sin_entornos").all()
    assert any("Sin entornos" in w for w in r.warnings)
    assert (r.hypotheses.evidence_level < 4).all()


def test_env_is_target_raises():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(600)
    df = pd.DataFrame({"X": x, "Y": 0.6 * x + rng.standard_normal(600)})
    with pytest.raises(ValueError, match="no es exógeno"):
        generate_hypotheses(df, environments=pd.qcut(df.Y, 3, labels=False).rename("Y"), **FAST)
    with pytest.raises(ValueError, match="variable analizada"):
        generate_hypotheses(df, environments="Y", **FAST)
    # declarada exógena (tier 0): se permite
    df["G"] = np.repeat([0, 1, 2], 200).astype(float)
    r = generate_hypotheses(df, environments="G", prior=PriorKnowledge(tiers=[["G"], ["X", "Y"]]), **FAST)
    assert r.environments["kind"] == "usuario(tier0)"
    with pytest.raises(ValueError, match="Demasiados entornos"):
        generate_hypotheses(df, environments=pd.Series(np.arange(600)), **FAST)


def test_uninformative():
    rng = np.random.default_rng(0)
    statuses = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        n = 2000
        X = rng.standard_normal((n, 4))
        X[:, 1] += 0.7 * X[:, 0]; X[:, 2] += 0.7 * X[:, 1]; X[:, 3] += 0.5 * X[:, 0]
        df = pd.DataFrame(X, columns=list("ABCD"))
        env = pd.Series(rng.integers(0, 3, n))
        r = generate_hypotheses(df, environments=env, seed=seed, **FAST)
        statuses += list(r.hypotheses.invariance_status)
    st = pd.Series(statuses)
    assert len(st) and (st == "no_informativo").mean() >= 0.9


def test_informative_prewhitened_ts():
    """En series estacionarias persistentes, los bloques NO deben parecer informativos."""
    from causal_pipeline.hypotheses import env_informative_p, prewhiten
    false_inf = raw_inf = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = np.zeros(450)
        for t in range(1, 450):
            x[t] = 0.9 * x[t - 1] + rng.standard_normal()
        env = np.repeat(["0", "1", "2"], 150)
        raw_inf += env_informative_p(x, env) < 0.05
        false_inf += env_informative_p(prewhiten(x, 3), env) < 0.05
    assert false_inf <= 3 and raw_inf > false_inf

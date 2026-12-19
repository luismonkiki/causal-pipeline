"""R28 (P1): datos discretos (ASIA de pgmpy)."""
from causal_pipeline import discover, evaluate
from causal_pipeline.benchmarks.datasets import load_bnlearn


def test_discrete_asia():
    df, truth = load_bnlearn("asia", 5000, seed=0)
    r = discover(df, n_bootstrap=5, seed=0)
    assert r.config["discrete"] and not r.config["standardize"]["applied"]
    assert r.failures["directlingam"].startswith("omitido: datos discretos")
    assert r.edges.strength.isna().all()
    assert evaluate(r, truth)["skeleton_f1"] >= 0.6

"""R32: los cargadores del Nivel B devuelven las formas esperadas (sin red, sin marca slow)."""
from causal_pipeline.benchmarks import datasets


def test_sachs_shape():
    X, t17, t18 = datasets.load_sachs()
    assert X.shape == (7466, 11)
    assert len(t17.edges()) == 17 and len(t18.edges()) == 18


def test_tuebingen_pairs():
    assert len(datasets.load_tuebingen()) == 99


def test_asia():
    df, truth = datasets.load_bnlearn("asia", 500, seed=0)
    assert df.shape[1] == 8 and len(truth.edges()) == 8


def test_macrodata_identity():
    df = datasets.load_macrodata_identity()
    assert {"infl", "cpi_infl"} <= set(df.columns) and (df["infl"] - df["cpi_infl"]).abs().max() < 0.01

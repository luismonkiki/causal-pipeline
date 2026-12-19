"""IT11-8: entrada simple analizar(ruta)."""
import numpy as np
import pandas as pd
import pytest

from causal_pipeline import simple
from causal_pipeline.simple import analizar, detect_time_column, prepare, detectable_r


def _chain(n, rng):
    a = rng.standard_normal(n)
    b = 0.8 * a + rng.standard_normal(n)
    c = 0.8 * b + rng.standard_normal(n)
    return a, b, c


def test_detect_year_and_names():
    df = pd.DataFrame({"Año": range(1990, 2020), "x": np.arange(30.0), "y": np.arange(30.0) ** 2})
    assert detect_time_column(df) == "Año"
    d, av, t, env = prepare(df)
    assert t == "Año" and isinstance(d.index, pd.PeriodIndex) and d.index.freqstr.startswith("Y")
    assert env is None and list(d.columns) == ["x", "y"]


def test_detect_dates_unnamed_and_tabular():
    idx = pd.date_range("2000-01-31", periods=40, freq="ME")
    df = pd.DataFrame({"cuando": idx.strftime("%Y-%m-%d"), "x": np.arange(40.0), "y": np.ones(40) + np.arange(40)})
    assert detect_time_column(df) == "cuando"
    d, *_ = prepare(df)
    assert simple.season_period(d.index) == 12
    tab = pd.DataFrame({"x": np.random.default_rng(0).normal(size=30), "y": np.arange(30.0) * 0.5 + 3})
    assert detect_time_column(tab) is None  # 'y' no es una columna de años


def test_prepare_drops_text_missing_constant_and_aligns_env():
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n), "nombre": ["a"] * n,
                       "k": 1.0, "grupo": np.repeat(["A", "B", "C"], n // 3)})
    df.loc[5, "x"] = np.nan
    d, av, t, env = prepare(df, col_entornos="grupo")
    assert list(d.columns) == ["x", "y"] and len(d) == n - 1
    assert len(env) == len(d) and env.iloc[5] == "A"
    assert any("no numéricas" in a for a in av) and any("constantes" in a for a in av)
    assert any("faltantes" in a for a in av)


def test_errors():
    with pytest.raises(ValueError, match="al menos 2"):
        prepare(pd.DataFrame({"x": np.arange(30.0)}))
    with pytest.raises(ValueError, match="filas"):
        prepare(pd.DataFrame({"x": np.arange(5.0), "y": np.arange(5.0) ** 2}))


def test_detectable_r_monotone():
    assert detectable_r(250, 45) > detectable_r(1000, 45) > detectable_r(5000, 45)
    assert np.isnan(detectable_r(3, 10))


def test_analizar_csv_tabular(tmp_path):
    rng = np.random.default_rng(2)
    a, b, c = _chain(600, rng)
    p = tmp_path / "datos.csv"
    pd.DataFrame({"a": a, "b": b, "c": c}).to_csv(p, index=False)
    res = analizar(p, n_bootstrap=10)
    out = tmp_path / "datos_resultados"
    rep = (out / "reporte.md").read_text(encoding="utf-8")
    assert "tabular" in rep and "no es una probabilidad" in rep
    assert (out / "hypotheses.csv").exists() and len(res.hypotheses) >= 1


def test_analizar_excel_years(tmp_path):
    pytest.importorskip("openpyxl")
    rng = np.random.default_rng(3)
    n = 120
    x = np.cumsum(rng.normal(size=n))
    y = np.r_[0, 0.7 * x[:-1]] + rng.normal(size=n)
    p = tmp_path / "series.xlsx"
    pd.DataFrame({"year": range(1900, 1900 + n), "x": x, "y": y}).to_excel(p, index=False)
    analizar(p, out=tmp_path / "r", n_bootstrap=5)
    rep = (tmp_path / "r" / "reporte.md").read_text(encoding="utf-8")
    assert "series de tiempo" in rep and "`year`" in rep


def _sqlite(tmp_path, df):
    import sqlite3
    db = tmp_path / "datos.db"
    with sqlite3.connect(db) as con:
        df.to_sql("medidas", con, index=False)
    return db


def test_sqlite_table_and_query(tmp_path):
    rng = np.random.default_rng(4)
    a, b, c = _chain(80, rng)
    db = _sqlite(tmp_path, pd.DataFrame({"anio": range(1900, 1980), "a": a, "b": b, "c": c}))
    t = simple.read_table(db, consulta="medidas")
    assert list(t.columns) == ["anio", "a", "b", "c"] and len(t) == 80
    q = simple.read_table(db, consulta="SELECT anio, a, b FROM medidas WHERE anio >= 1950")
    assert list(q.columns) == ["anio", "a", "b"] and len(q) == 30
    with pytest.raises(ValueError, match="tabla o la consulta"):
        simple.read_table(db)


def test_sql_env_url_and_password_hidden(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    a, b, c = _chain(50, rng)
    db = _sqlite(tmp_path, pd.DataFrame({"a": a, "b": b, "c": c}))
    monkeypatch.setenv(simple.DB_URL_ENV, "sqlite:///" + db.resolve().as_posix())
    assert len(simple.read_sql("medidas")) == 50
    monkeypatch.delenv(simple.DB_URL_ENV)
    with pytest.raises(ValueError, match="falta la conexión"):
        simple.read_sql("medidas")
    secret = "postgresql://usuario:CLAVE_SECRETA@127.0.0.1:1/base"
    with pytest.raises((ValueError, ImportError)) as e:
        simple.read_sql("medidas", secret)
    assert "CLAVE_SECRETA" not in str(e.value)


def test_analizar_dataframe_and_powerbi(tmp_path, monkeypatch):
    rng = np.random.default_rng(6)
    a, b, c = _chain(600, rng)
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    monkeypatch.chdir(tmp_path)
    analizar(df, n_bootstrap=10)
    rep = (tmp_path / "resultados_causal" / "reporte.md").read_text(encoding="utf-8")
    assert "`DataFrame`" in rep
    t = simple.tabla_powerbi(df, n_bootstrap=10)
    assert {"source", "target", "clase", "hypothesis_text"} <= set(t.columns)
    assert not any(c.startswith("_") for c in t.columns)

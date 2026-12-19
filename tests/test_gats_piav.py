"""IT11-1: adaptador GATS de PIAV, con archivos sintéticos (sin datos reales)."""
import numpy as np
import pandas as pd
import pytest

from causal_pipeline.data.gats_piav import load_gats_panel, read_gats_flow, read_exchange_rate


def _write_flow(root, grupo, producto, flujo, months, rng, hs=("0201", "0202")):
    p = root / grupo / producto / "Comercio" / "Raw_data"
    p.mkdir(parents=True, exist_ok=True)
    rows = []
    for (y, m) in months:
        for code in hs:
            rows.append({"value": float(rng.integers(1, 1000)), "date": 0, "hS10Code": code,
                         "mes_origen": float(m), "year": y, "quantity1": 1.0})
    pd.DataFrame(rows).to_csv(p / f"{flujo}.csv", index=False)


def _months(start_year, n):
    out = []
    y, m = start_year, 1
    for _ in range(n):
        out.append((y, m))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def test_zero_fill_and_sum(tmp_path):
    rng = np.random.default_rng(0)
    months = _months(2000, 24)
    del months[5]  # un mes sin registro
    _write_flow(tmp_path, "G", "Res", "MX_USA", months, rng)
    s = read_gats_flow(tmp_path / "G/Res/Comercio/Raw_data/MX_USA.csv", "2000-01", "2001-12")
    assert len(s) == 24
    assert s.iloc[5] == 0.0
    raw = pd.read_csv(tmp_path / "G/Res/Comercio/Raw_data/MX_USA.csv")
    assert s.sum() == pytest.approx(raw["value"].sum())


def test_coverage_rule_and_names(tmp_path):
    rng = np.random.default_rng(1)
    full = _months(2000, 36)
    _write_flow(tmp_path, "G", "Res", "MX_USA", full, rng)
    _write_flow(tmp_path, "G", "Res", "USA_MX", full, rng)
    _write_flow(tmp_path, "G", "Maiz forrajero", "MX_USA", full[::3], rng)  # cobertura 1/3
    panel = load_gats_panel(tmp_path, "2000-01", "2002-12", min_coverage=0.95)
    assert list(panel.data.columns) == ["res_MX_USA", "res_USA_MX"]
    assert "maiz_forrajero_MX_USA" in panel.excluded
    assert isinstance(panel.data.index, pd.DatetimeIndex) and panel.data.index.freqstr == "ME"
    assert panel.domains == {"comercio_mx": ["res_MX_USA", "res_USA_MX"]}
    assert np.all(np.isfinite(panel.data.values))
    assert set(panel.coverage["serie"]) == {"res_MX_USA", "res_USA_MX", "maiz_forrajero_MX_USA"}


def test_flows_filter_and_exchange_rate(tmp_path):
    pytest.importorskip("openpyxl")
    rng = np.random.default_rng(2)
    full = _months(2000, 24)
    _write_flow(tmp_path, "G", "Res", "MX_USA", full, rng)
    _write_flow(tmp_path, "G", "Res", "CA_USA", full, rng)
    days = pd.date_range("1999-12-01", "2002-01-31", freq="D")
    xr = pd.DataFrame({"Fecha": days, "SF": np.linspace(9.0, 11.0, len(days))})
    xr.to_excel(tmp_path / "tc.xlsx", index=False)
    panel = load_gats_panel(tmp_path, "2000-01", "2001-12", flows=("MX_USA",),
                            exchange_rate=tmp_path / "tc.xlsx")
    assert list(panel.data.columns) == ["res_MX_USA", "tipo_cambio_mxn"]
    assert panel.domains["precios"] == ["tipo_cambio_mxn"]
    tc = read_exchange_rate(tmp_path / "tc.xlsx", "2000-01", "2001-12")
    assert tc.is_monotonic_increasing


def test_exchange_rate_gap_raises(tmp_path):
    pytest.importorskip("openpyxl")
    days = pd.date_range("2000-01-01", "2000-06-30", freq="D")
    pd.DataFrame({"Fecha": days, "SF": 10.0}).to_excel(tmp_path / "tc.xlsx", index=False)
    with pytest.raises(ValueError, match="faltan"):
        read_exchange_rate(tmp_path / "tc.xlsx", "2000-01", "2000-12")


def test_no_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_gats_panel(tmp_path, "2000-01", "2000-12")

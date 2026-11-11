"""R16: diagnósticos previos y fallos nunca silenciosos."""
import numpy as np
import pandas as pd
import pytest

from causal_pipeline import DiscoveryError, discover
from causal_pipeline.discovery import algorithms
from causal_pipeline.simulation.dgp import generate_static_dgp


def test_deterministic_warning():
    rng = np.random.default_rng(0)
    x, y, w = rng.standard_normal((3, 1000))
    r = discover(pd.DataFrame({"X": x, "Y": y, "Z": x + y, "W": w}), n_bootstrap=3)
    assert any("Z" in m and "determin" in m.lower() for m in r.warnings)
    rows = r.edges[(r.edges.source == "Z") | (r.edges.target == "Z")]
    assert rows["flags"].str.contains("deterministic").all()


def test_gaussian_gates_lingam():
    d = generate_static_dgp(n=1000, p=6, seed=1, noise="gaussian")
    r = discover(d.data, n_bootstrap=0)
    assert "directlingam" in r.failures and "gaussian" in r.failures["directlingam"]


def test_unit_root_warning():
    rng = np.random.default_rng(0)
    rw = np.cumsum(rng.standard_normal((500, 2)), axis=0)
    r = discover(pd.DataFrame(rw, columns=["a", "b"]), mode="timeseries",
                 algorithms=["pcmciplus"], n_bootstrap=0, tau_max=1)
    assert any("raíz unitaria" in w for w in r.warnings)


def test_constant_removed():
    d = generate_static_dgp(n=300, p=4, seed=0).data.assign(K=1.0)
    r = discover(d, algorithms=["pc"], n_bootstrap=0)
    assert "K" not in r.variables and any("constantes" in w for w in r.warnings)


def test_failure_recorded(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(algorithms, "run_ges", boom)
    d = generate_static_dgp(n=500, p=5, seed=0)
    r = discover(d.data, n_bootstrap=2)
    assert "boom" in r.failures["ges"]
    assert len(r.edges) > 0


def test_all_fail_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    for a in algorithms.ALL_ALGORITHMS:
        monkeypatch.setattr(algorithms, f"run_{a}", boom)
    d = generate_static_dgp(n=300, p=4, seed=0)
    with pytest.raises(DiscoveryError):
        discover(d.data, n_bootstrap=0)


def test_strict_raises(monkeypatch):
    monkeypatch.setattr(algorithms, "run_ges", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    d = generate_static_dgp(n=300, p=4, seed=0)
    with pytest.raises(DiscoveryError):
        discover(d.data, n_bootstrap=0, strict=True)

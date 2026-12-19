"""Configuración de pytest: marcas y utilidades compartidas (sin red)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _no_holdout(monkeypatch):
    """IT10-5: los tests no corren los bloques de semillas nuevas de H10′ (subproceso del banco)."""
    from causal_pipeline.benchmarks import level_h2
    monkeypatch.setattr(level_h2, "HOLDOUT_OFFSETS", ())


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: pruebas de escala (minutos)")
    config.addinivalue_line("markers", "bench: banco de validación Nivel A")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)


def make_t01(n: int = 2000, seed: int = 0) -> np.ndarray:
    """DAG de [Aud t01]: X0→X1→X2, X0→X3←X4 con ruido uniforme."""
    rng = np.random.default_rng(seed)
    f = lambda s: rng.uniform(-1.7, 1.7, s)  # noqa: E731
    x0 = f(n); x4 = f(n)
    x1 = 0.9 * x0 + f(n)
    x2 = 0.9 * x1 + f(n)
    x3 = 0.9 * x0 + 0.9 * x4 + f(n)
    return np.c_[x0, x1, x2, x3, x4]


def make_t05(n: int = 2000, seed: int = 1) -> np.ndarray:
    """VAR de [Aud t05]: X1(t−1)→X0, X0→X2 contemporánea, autocorrelación 0.5."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 3))
    for t in range(1, n):
        e = rng.uniform(-1.7, 1.7, 3)
        X[t, 1] = 0.5 * X[t - 1, 1] + e[1]
        X[t, 0] = 0.5 * X[t - 1, 0] + 0.6 * X[t - 1, 1] + e[0]
        X[t, 2] = 0.5 * X[t - 1, 2] + 0.8 * X[t, 0] + e[2]
    return X


@pytest.fixture
def t01_data():
    import pandas as pd
    return pd.DataFrame(make_t01(), columns=[f"X{i}" for i in range(5)])

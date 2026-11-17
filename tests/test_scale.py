"""R18–R19: escala (marca slow)."""
import time

import numpy as np
import pandas as pd
import pytest

from causal_pipeline import discover
from causal_pipeline.simulation.dgp import generate_static_dgp


@pytest.mark.slow
def test_tabular_p100():
    d = generate_static_dgp(n=500, p=100, seed=0)
    t0 = time.perf_counter()
    r = discover(d.data)
    assert time.perf_counter() - t0 < 600
    assert len(r.edges) > 0


@pytest.mark.slow
def test_timeseries_p50():
    rng = np.random.default_rng(0)
    p, T = 50, 500
    A = np.zeros((p, p))
    for j in range(p):  # grado medio 1: un padre cruzado por variable
        i = rng.choice([k for k in range(p) if k != j])
        A[i, j] = rng.uniform(0.4, 0.6) * rng.choice([-1, 1])
    for j in range(p):
        A[j, j] = 0.3
    rho = max(abs(np.linalg.eigvals(A.T)))
    if rho >= 0.95:
        A *= 0.9 / rho
    X = np.zeros((T + 100, p))
    for t in range(1, T + 100):
        X[t] = X[t - 1] @ A + rng.laplace(size=p)
    X = X[100:]
    t0 = time.perf_counter()
    r = discover(pd.DataFrame(X, columns=[f"v{i}" for i in range(p)]), mode="timeseries")
    assert time.perf_counter() - t0 < 900
    true = {(f"v{i}", f"v{j}") for i, j in zip(*np.nonzero(A)) if i != j}
    c = r.edges[r.edges.in_consensus & (r.edges.lag == 1)]
    found = set(zip(c.source, c.target))
    assert len(true & found) / len(true) >= 0.6


@pytest.mark.slow
def test_hypotheses_p30_tabular():
    from causal_pipeline import generate_hypotheses
    d = generate_static_dgp(n=1000, p=30, seed=0, noise="laplace")
    t0 = time.perf_counter()
    r = generate_hypotheses(d.data, seed=0)
    total = time.perf_counter() - t0
    print("timings", r.timings)
    assert total <= 240
    assert r.timings["post"] <= 0.15 * r.timings["discover"]


@pytest.mark.slow
def test_hypotheses_ts_p15():
    from causal_pipeline import generate_hypotheses
    from causal_pipeline.benchmarks import hgen
    links = hgen.stabilize(hgen.make_links(15, 3, 0), 15)
    df = hgen.ts_frame(hgen.simulate_var(links, 15, 500, 0))
    t0 = time.perf_counter()
    r = generate_hypotheses(df, seed=0)
    total = time.perf_counter() - t0
    print("timings", r.timings)
    assert total <= 360
    assert r.timings["post"] <= 0.15 * r.timings["discover"]

"""IT9-8 (N32 + N44): calibración de tests de independencia condicional (CI) bajo nulas difíciles.

Mide el tamaño empírico (rechazos con X ⊥ Y | Z verdadero, α = 0.05) y la potencia (con una
dependencia condicional pequeña) de cinco tests de la correlación parcial de (X, Y) dado Z:

- ``fisherz``: correlación parcial de Pearson con Fisher-z, n − |Z| − 3 grados de libertad. Es la
  que usan hoy PC (causal-learn ``fisherz``), PCMCI+ (tigramite ``ParCorr`` analítico) y las
  pruebas de la etapa C.
- ``rank``: lo mismo sobre rangos normalizados (puntajes normales de van der Waerden) de X, Y, Z.
- ``robust``: estadístico Σ rₓr_y / √Σ rₓ² r_y² de los residuos (tipo White); es asintóticamente
  N(0, 1) bajo H0 aunque la varianza de los errores dependa de Z.
- ``perm``: permutación de los residuos de X (B permutaciones, p de Phipson–Smyth).
- ``neff``: Fisher-z con n efectivo de Bartlett, n / (1 + 2 Σₖ ρₓ(k) ρ_y(k)), para series
  autocorrelacionadas.

Escenarios: ``gauss``, ``t3`` (errores t con 3 g.l.), ``outliers`` (2 % de valores ×10,
independientes entre X y Y), ``hetero`` (la escala de los errores de X y de Y depende de Z₁),
``autocorr`` (errores AR(1) con φ = 0.8, Z i.i.d.) y ``nolineal`` (X y Y dependen de Z₁²; el
ajuste lineal no quita la confusión, así que la nula condicional lineal es falsa: mide el riesgo
de especificación, no la calibración).

Salida: ``n32_n44.csv`` y ``resumen.md`` en ``--out``. Informativo: no cambia pisos.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
TESTS = ("fisherz", "rank", "robust", "perm", "neff")
SCENARIOS = ("gauss", "t3", "outliers", "hetero", "autocorr", "nolineal")
DIMS = (0, 1, 3, 5)
NS = (200, 1000)
N_PERM = 199
NEFF_LAGS = 20


def _errors(rng, scen, n, Z):
    if scen == "t3":
        return rng.standard_t(3, size=(n, 2)) / np.sqrt(3.0)
    e = rng.standard_normal((n, 2))
    if scen == "outliers":
        m = rng.random((n, 2)) < 0.02
        e[m] *= 10.0
    elif scen == "hetero" and Z.shape[1]:
        e *= np.exp(0.8 * Z[:, [0]])
    elif scen == "autocorr":
        for t in range(1, n):
            e[t] += 0.8 * e[t - 1]
    return e


def simulate(rng, scen, n, d, beta):
    """X ⊥ Y | Z si beta = 0; si no, Y recibe beta·X."""
    Z = rng.standard_normal((n, d))
    a, b = rng.uniform(0.3, 0.8, d), rng.uniform(0.3, 0.8, d)
    e = _errors(rng, scen, n, Z)
    if scen == "nolineal":
        X = Z @ a + Z[:, 0] ** 2 + e[:, 0]
        Y = Z @ b + Z[:, 0] ** 2 + e[:, 1]
    else:
        X = Z @ a + e[:, 0]
        Y = Z @ b + e[:, 1]
    Y = Y + beta * X
    return X, Y, Z


def _resid(v, Z):
    A = np.column_stack([np.ones(len(v)), Z])
    return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]


def _nscore(v):
    return stats.norm.ppf(stats.rankdata(v) / (len(v) + 1))


def _fz_p(r, dof):
    r = float(np.clip(r, -0.999999, 0.999999))
    return float(2 * stats.norm.sf(abs(np.arctanh(r)) * np.sqrt(max(dof, 1.0))))


def _acf(x, k):
    x = x - x.mean()
    return np.array([np.dot(x[:-j], x[j:]) for j in range(1, k + 1)]) / np.dot(x, x)


def pvalues(X, Y, Z, rng):
    n, d = len(X), Z.shape[1]
    rx, ry = _resid(X, Z), _resid(Y, Z)
    r = float(np.dot(rx, ry) / np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    out = {"fisherz": _fz_p(r, n - d - 3)}
    Xr, Yr = _nscore(X), _nscore(Y)
    Zr = np.column_stack([_nscore(Z[:, j]) for j in range(d)]) if d else Z
    sx, sy = _resid(Xr, Zr), _resid(Yr, Zr)
    out["rank"] = _fz_p(np.dot(sx, sy) / np.sqrt(np.dot(sx, sx) * np.dot(sy, sy)), n - d - 3)
    w = rx * ry
    out["robust"] = float(2 * stats.norm.sf(abs(w.sum()) / np.sqrt(np.dot(w, w))))
    perm = np.array([np.dot(rx[rng.permutation(n)], ry) for _ in range(N_PERM)])
    out["perm"] = float((1 + np.sum(np.abs(perm) >= abs(np.dot(rx, ry)))) / (N_PERM + 1))
    k = min(NEFF_LAGS, n // 4)
    neff = n / max(1.0, 1 + 2 * float(np.dot(_acf(rx, k), _acf(ry, k))))
    out["neff"] = _fz_p(r, neff - d - 3)
    return out


def _cell(args):
    scen, n, d, beta, reps, seed = args
    rng = np.random.default_rng(seed)
    rej = dict.fromkeys(TESTS, 0)
    for _ in range(reps):
        X, Y, Z = simulate(rng, scen, n, d, beta)
        for k, p in pvalues(X, Y, Z, rng).items():
            rej[k] += p < ALPHA
    return [dict(scenario=scen, n=n, d=d, beta=beta, test=k, reps=reps, rejections=v,
                 rate=v / reps) for k, v in rej.items()]


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--reps-power", type=int, default=400)
    ap.add_argument("--workers", type=int, default=max(1, (3 * (os.cpu_count() or 4)) // 4))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, i = [], 0
    for scen in SCENARIOS:
        for n in NS:
            for d in DIMS:
                if d == 0 and scen in ("hetero", "nolineal"):
                    continue  # estos escenarios necesitan Z₁
                # potencia: beta tal que la correlación parcial verdadera sea ≈ 3/√n (pequeña)
                for beta, reps in ((0.0, a.reps), (3.0 / np.sqrt(n), a.reps_power)):
                    jobs.append((scen, n, d, float(beta), reps, 20_260_000 + i))
                    i += 1
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
        rows = [r for res in ex.map(_cell, jobs) for r in res]
    df = pd.DataFrame(rows)
    lo, hi = wilson(df.rejections.to_numpy(), df.reps.to_numpy())
    df["wilson_lo"], df["wilson_hi"] = lo, hi
    df["inflado"] = (df.beta == 0) & (df.wilson_lo > ALPHA)
    df.to_csv(out / "n32_n44.csv", index=False, encoding="utf-8")
    size = df[df.beta == 0].pivot_table(index=["scenario", "n", "d"], columns="test",
                                         values="rate").reindex(columns=list(TESTS))
    infl = df[df.beta == 0].groupby(["scenario", "test"]).inflado.sum().unstack()
    infl = infl.reindex(index=list(SCENARIOS), columns=list(TESTS))
    power = df[df.beta > 0].pivot_table(index=["scenario", "n", "d"], columns="test",
                                         values="rate").reindex(columns=list(TESTS))
    txt = ["# N32 + N44: calibración de tests CI", "",
           f"α = {ALPHA}; {a.reps} réplicas bajo H0 y {a.reps_power} bajo H1 por celda. "
           "«Inflado» = el límite inferior de Wilson al 95 % del tamaño supera α.", "",
           "## Celdas infladas por escenario (2 n × 4 |Z|; 2 × 3 en hetero y nolineal)", "", "```",
           infl.to_string(), "```", "", "## Tamaño empírico (H0)", "", "```",
           size.round(3).to_string(), "```", "", "## Potencia (ρ parcial ≈ 3/√n)", "", "```",
           power.round(3).to_string(), "```", ""]
    (out / "resumen.md").write_text("\n".join(txt), encoding="utf-8")
    print(f"escrito: {out / 'resumen.md'}")


if __name__ == "__main__":
    main()

"""Validación N02 y N46 (TEORIA.md, Fase 0). Informativa: no cambia clases ni pisos.

N02: por algoritmo de descubrimiento (en D), adyacencias TP/FP/FN contra la verdad y aciertos de
     dirección entre las TP dirigidas; algoritmos omitidos o fallidos se cuentan aparte.
N46: recall de las relaciones verdaderas en la clase 1 o 3 según el tamaño de muestra.

Uso: python scripts/val_n02_n46.py --out <dir> [--workers N]
"""
from __future__ import annotations

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = range(5)
SIZES = (250, 500, 1000, 2000)


def _truth(kind: str, seed: int, n: int):
    """(datos, modo, verdad {(i, j, lag)}, nombres)."""
    from causal_pipeline.benchmarks import hgen
    if kind == "tab_laplace10":
        df, W, _, _ = hgen.gen_tabular(n, 10, "laplace", 0.0, 0.15, 10_000 + seed)
        truth = {(i, j, 0) for i in range(W.shape[0]) for j in range(W.shape[1]) if W[i, j] != 0}
        return df, "tabular", truth, list(df.columns)
    if kind == "ts_hidden5":
        df, links, _ = hgen.var_hidden(seed, T=n, noise="gauss")
        return df, "timeseries", {(i, j, l) for (i, j, l) in links if i != j}, list(df.columns)
    if kind == "ts_hub30":
        df, links = hgen.hub_var(seed, lag=1, T=n)
        return df, "timeseries", {(i, j, l) for (i, j, l) in links if i != j}, list(df.columns)
    raise ValueError(kind)


def _key(a: int, b: int, lag: int):
    return (min(a, b), max(a, b), 0) if lag == 0 else (a, b, lag)


def _n02_job(spec):
    kind, seed = spec
    from causal_pipeline import api
    df, mode, truth, names = _truth(kind, seed, 1000 if kind != "tab_laplace10" else 2000)
    ix = {c: i for i, c in enumerate(names)}
    D = df.iloc[: len(df) // 2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = api.discover(D, mode=mode, seed=seed, **({"lag_budget_T": len(df)} if mode == "timeseries" else {}))
    tk = {_key(i, j, l) for (i, j, l) in truth}
    rows = []
    for alg, g in sorted(res.per_algorithm.items()):
        est = {}
        for e in g.edges():
            if e.source == e.target:
                continue
            est[_key(ix[e.source], ix[e.target], int(e.lag))] = e
        tp = [k for k in est if k in tk]
        dir_ok = dir_n = 0
        for k in tp:
            e = est[k]
            if not e.is_directed:
                continue
            dir_n += 1
            dir_ok += (ix[e.source], ix[e.target], int(e.lag)) in truth
        rows.append(dict(caso=kind, semilla=seed, algoritmo=alg, estado="corrio", tp=len(tp),
                         fp=len(est) - len(tp), fn=len(tk) - len(tp), dirigidas_tp=dir_n,
                         direccion_ok=dir_ok))
    for alg, why in sorted((res.failures or {}).items()):
        rows.append(dict(caso=kind, semilla=seed, algoritmo=alg, estado=f"no_corrio: {str(why)[:80]}",
                         tp=np.nan, fp=np.nan, fn=np.nan, dirigidas_tp=np.nan, direccion_ok=np.nan))
    return rows


def _n46_job(spec):
    kind, seed, n = spec
    from causal_pipeline import generate_hypotheses
    df, mode, truth, names = _truth(kind, seed, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = generate_hypotheses(df, mode=mode, seed=seed, n_bootstrap=20, latent_check=False,
                                split_halves=False).hypotheses
    ix = {c: i for i, c in enumerate(names)}
    got = {(ix[a], ix[b], int(l)) for a, b, l, c in zip(h.source, h.target, h.lag, h.clase) if c in (1, 3)}
    hit = len(truth & got)
    return dict(caso=kind, semilla=seed, n=n, verdaderas=len(truth), en_clase13=hit,
                recall=hit / len(truth) if truth else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(2, (3 * (os.cpu_count() or 4)) // 4))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = get_context("spawn")
    n02_specs = [(k, s) for k in ("tab_laplace10", "ts_hidden5", "ts_hub30") for s in SEEDS]
    n46_specs = [(k, s, n) for k in ("tab_laplace10", "ts_hidden5") for n in SIZES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
        n02 = [r for rows in ex.map(_n02_job, n02_specs) for r in rows]
        n46 = list(ex.map(_n46_job, n46_specs))
    A = pd.DataFrame(n02)
    A.to_csv(out / "n02_por_algoritmo.csv", index=False, encoding="utf-8")
    ok = A[A.estado == "corrio"]
    S = ok.groupby(["caso", "algoritmo"])[["tp", "fp", "fn", "dirigidas_tp", "direccion_ok"]].sum()
    S["precision_ady"] = S.tp / (S.tp + S.fp).replace(0, np.nan)
    S["recall_ady"] = S.tp / (S.tp + S.fn).replace(0, np.nan)
    S["precision_dir"] = S.direccion_ok / S.dirigidas_tp.replace(0, np.nan)
    nc = A[A.estado != "corrio"].groupby(["caso", "algoritmo"]).size().rename("semillas_sin_correr")
    S = S.join(nc, how="outer").fillna({"semillas_sin_correr": 0})
    S.to_csv(out / "n02_resumen.csv", encoding="utf-8")
    B = pd.DataFrame(n46)
    B.to_csv(out / "n46_recall_por_n.csv", index=False, encoding="utf-8")
    R = B.groupby(["caso", "n"]).agg(verdaderas=("verdaderas", "sum"), en_clase13=("en_clase13", "sum"))
    R["recall"] = R.en_clase13 / R.verdaderas
    R.to_csv(out / "n46_resumen.csv", encoding="utf-8")
    with open(out / "resumen.md", "w", encoding="utf-8") as f:
        f.write("# N02: descubrimiento por algoritmo (en D)\n\n" + "```\n" + S.round(3).to_string() + "\n```\n\n")
        f.write("# N46: recall de relaciones verdaderas en las clases 1 o 3, según n\n\n"
                + "```\n" + R.round(3).to_string() + "\n```\n")


if __name__ == "__main__":
    main()

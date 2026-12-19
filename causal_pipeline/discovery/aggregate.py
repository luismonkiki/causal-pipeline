"""
Agregación de corridas (algoritmo × remuestreo) en la tabla de aristas (§1.3).

Se cuentan PARES (o triples con rezago), nunca celdas de matrices. Las
frecuencias son estabilidad bajo remuestreo, no probabilidad de causalidad.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ..graph import CausalGraph, Edge
from .algorithms import FAMILY_OF
from .prior import PriorKnowledge

__all__ = ["RunCounts", "count_runs", "build_edge_table", "consensus_graph",
           "compute_strength", "FIXED_COLUMNS_HEAD", "FIXED_COLUMNS_TAIL", "SCHEMA_VERSION"]

SCHEMA_VERSION = "1.2"
FIXED_COLUMNS_HEAD = ["source", "target", "lag", "edge_type", "adjacency_freq", "dir_freq",
                      "rev_freq", "nondir_freq", "bidir_freq", "directed_stability"]
FIXED_COLUMNS_TAIL = ["n_algorithms", "algo_support", "families_run", "families_support",
                      "algorithms", "strength", "strength_method", "p_value", "q_value", "in_consensus",
                      "prior_status", "flags", "pag_mark", "confusor_check", "half_agreement",
                      "llm_prior", "novelty"]
NONDIR_TYPES = ("---", "o-o", "o->", "x-x")


@dataclass
class RunCounts:
    """Conteos de un algoritmo sobre sus corridas. Arreglos (p, p, L+1)."""

    n_runs: int
    adj: np.ndarray       # lag 0 simétrico
    directed: np.ndarray  # [s, t, lag] corridas con s-->t
    bidir: np.ndarray     # lag 0 simétrico
    nondir: dict[str, np.ndarray]  # tipo -> (p, p) ; "o->" orientado [s, t]

    @property
    def freq(self) -> np.ndarray:
        return self.adj / max(self.n_runs, 1)


def count_runs(graphs: Sequence[CausalGraph], names: Sequence[str], max_lag: int) -> RunCounts:
    """Cuenta adyacencias y marcas sobre una lista de grafos del mismo algoritmo."""
    p, L = len(names), max_lag + 1
    idx = {n: i for i, n in enumerate(names)}
    adj = np.zeros((p, p, L)); di = np.zeros((p, p, L)); bi = np.zeros((p, p, L))
    nd = {t: np.zeros((p, p)) for t in NONDIR_TYPES}
    for g in graphs:
        for e in g.edges():
            if e.lag > max_lag:
                continue
            s, t, k = idx[e.source], idx[e.target], e.lag
            adj[s, t, k] += 1
            if k == 0:
                adj[t, s, 0] += 1
            et = e.edge_type
            if et == "-->":
                di[s, t, k] += 1
            elif et == "<->":
                bi[s, t, 0] += 1; bi[t, s, 0] += 1
            elif et == "o->":
                nd["o->"][s, t] += 1
            elif et in nd:
                nd[et][s, t] += 1; nd[et][t, s] += 1
            else:  # "o--" u otras marcas raras: no direccionales
                nd["o-o"][s, t] += 1; nd["o-o"][t, s] += 1
    return RunCounts(len(graphs), adj, di, bi, nd)


def _f(x: float) -> float:
    return float(x) if np.isfinite(x) else float("nan")


def build_edge_table(counts: dict[str, RunCounts], names: Sequence[str], max_lag: int,
                     prior: PriorKnowledge | None = None, min_stability: float = 0.5,
                     report_min_freq: float = 0.05) -> tuple[pd.DataFrame, list[str]]:
    """Construye la tabla de aristas (sin fuerza ni p-valores) y avisos del prior."""
    prior = prior or PriorKnowledge()
    algs = list(counts)
    p, L = len(names), max_lag + 1
    warnings: list[str] = []
    if not algs:
        raise ValueError("No hay algoritmos que agregar")
    freqs = {a: counts[a].freq for a in algs}
    adj_mean = np.mean([freqs[a] for a in algs], axis=0)
    tot_adj = sum(counts[a].adj for a in algs)
    tot_dir = sum(counts[a].directed for a in algs)
    tot_bi = sum(counts[a].bidir for a in algs)
    tot_nd = {t: sum(counts[a].nondir[t] for a in algs) for t in NONDIR_TYPES}
    fams = sorted({FAMILY_OF.get(a, a) for a in algs})
    required = set(prior.required)

    keys: list[tuple[int, int, int]] = []
    for k in range(L):
        for i in range(p):
            for j in range(p):
                if k == 0 and j <= i:
                    continue
                if adj_mean[i, j, k] >= report_min_freq or \
                        (k == 0 and ((names[i], names[j]) in required or (names[j], names[i]) in required)):
                    keys.append((i, j, k))

    rows = []
    for i, j, k in keys:
        n_adj = tot_adj[i, j, k]
        den = n_adj if n_adj > 0 else np.nan
        d_ij = tot_dir[i, j, k] / den
        d_ji = (tot_dir[j, i, k] / den) if k == 0 else 0.0
        bid = (tot_bi[i, j, 0] / den) if k == 0 else 0.0
        nd_counts = {t: (tot_nd[t][i, j] + (tot_nd[t][j, i] if t == "o->" else 0)) if k == 0 else 0.0
                     for t in NONDIR_TYPES}
        nondir = (sum(nd_counts.values()) / den) if k == 0 else 0.0
        s, t = i, j
        if k > 0:
            et = "-->"
        elif d_ij >= 0.5:
            et = "-->"
        elif d_ji >= 0.5:
            et, s, t, d_ij, d_ji = "-->", j, i, d_ji, d_ij
        elif bid >= 0.5:
            et = "<->"
        else:
            best = max(NONDIR_TYPES, key=lambda x: (nd_counts[x], x == "---"))
            et = best if nd_counts[best] > 0 else "---"
            if et == "o->" and tot_nd["o->"][j, i] > tot_nd["o->"][i, j]:
                s, t, d_ij, d_ji = j, i, d_ji, d_ij
        fa = {a: float(freqs[a][s, t, k]) for a in algs}
        support = [a for a in algs if fa[a] >= 0.5]
        fam_support = sum(
            1 for f in fams
            if np.mean([fa[a] for a in algs if FAMILY_OF.get(a, a) == f]) >= 0.5)
        adjf = float(adj_mean[s, t, k])
        row = {
            "source": names[s], "target": names[t], "lag": int(k), "edge_type": et,
            "adjacency_freq": adjf, "dir_freq": _f(d_ij if n_adj else 0.0),
            "rev_freq": _f(d_ji if n_adj else 0.0), "nondir_freq": _f(nondir if n_adj else 0.0),
            "bidir_freq": _f(bid if n_adj else 0.0),
        }
        row["directed_stability"] = adjf * row["dir_freq"]
        for a in algs:
            row[f"freq_{a}"] = fa[a]
        row.update({
            "n_algorithms": len(algs), "algo_support": len(support),
            "families_run": len(fams), "families_support": int(fam_support),
            "algorithms": ";".join(support), "strength": np.nan, "strength_method": "",
            "p_value": np.nan, "q_value": np.nan, "in_consensus": False, "prior_status": "", "flags": "",
            "pag_mark": "n/a", "confusor_check": "no_evaluado", "half_agreement": np.nan,
            "llm_prior": np.nan, "novelty": np.nan,
        })
        _apply_prior(row, prior, min_stability, warnings)
        rows.append(row)

    cols = FIXED_COLUMNS_HEAD + [f"freq_{a}" for a in algs] + FIXED_COLUMNS_TAIL
    df = pd.DataFrame(rows, columns=cols)
    df = _enforce_dtypes(df)  # también con tabla vacía (si no, df[df.in_consensus] pierde columnas)
    df = sort_edges(df)
    df.attrs["schema_version"] = SCHEMA_VERSION
    return df, warnings


_BOOL_COLS = ("in_consensus",)
_INT_COLS = ("lag", "n_algorithms", "algo_support", "families_run", "families_support")
_STR_COLS = ("source", "target", "edge_type", "algorithms", "strength_method", "prior_status",
             "flags", "pag_mark", "confusor_check")


def _enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if c in _BOOL_COLS:
            df[c] = df[c].astype(bool)
        elif c in _INT_COLS:
            df[c] = df[c].astype(int)
        elif c in _STR_COLS:
            df[c] = df[c].astype(object)
        else:
            df[c] = df[c].astype(float)
    return df


def _swap(row: dict) -> None:
    row["source"], row["target"] = row["target"], row["source"]
    row["dir_freq"], row["rev_freq"] = row["rev_freq"], row["dir_freq"]
    row["directed_stability"] = row["adjacency_freq"] * row["dir_freq"]


def _apply_prior(row: dict, prior: PriorKnowledge, min_stability: float,
                 warnings: list[str]) -> None:
    """Cumplimiento post-hoc del conocimiento previo sobre una fila."""
    s, t, k = row["source"], row["target"], row["lag"]
    flags: list[str] = []
    if k == 0 and ((s, t) in prior.required or (t, s) in prior.required):
        if (t, s) in prior.required:
            _swap(row)
        row["edge_type"] = "-->"
        row["prior_status"] = "required"
        row["in_consensus"] = True
        return
    status = ""
    if row["edge_type"] == "-->":
        status = prior.violates(s, t, k)
    elif k == 0 and row["edge_type"] in ("---", "o-o", "o->", "x-x"):
        fwd, bwd = prior.violates(s, t, 0), prior.violates(t, s, 0)
        if fwd and bwd:
            status = fwd
        elif fwd or bwd:
            if fwd:
                _swap(row)
            row["edge_type"] = "-->"
            flags.append("oriented_by_prior")
    if status:
        row["prior_status"] = status
        if row["adjacency_freq"] >= 0.5:
            warnings.append(
                f"Arista {row['source']}-->{row['target']} (lag {k}) con estabilidad "
                f"{row['adjacency_freq']:.2f} descartada por conocimiento previo ({status})")
    row["in_consensus"] = bool(row["adjacency_freq"] >= min_stability and not status)
    row["flags"] = ";".join(flags)


def sort_edges(df: pd.DataFrame) -> pd.DataFrame:
    """Orden §1.3 (con desempate determinista por nombres y rezago)."""
    if df.empty:
        return df.reset_index(drop=True)
    key = df.assign(_abs=df["strength"].abs().fillna(-1.0))
    key = key.sort_values(["in_consensus", "adjacency_freq", "_abs", "source", "target", "lag"],
                          ascending=[False, False, False, True, True, True], kind="mergesort")
    out = df.loc[key.index].reset_index(drop=True)
    out.attrs = dict(df.attrs)
    return out


def consensus_graph(df: pd.DataFrame, names: Sequence[str], max_lag: int) -> CausalGraph:
    """Grafo con las filas ``in_consensus``."""
    g = CausalGraph(names, max_lag=max_lag)
    for r in df[df["in_consensus"]].itertuples(index=False):
        g.add_edge(Edge.from_type(r.source, r.target, r.edge_type, int(r.lag)))
    return g


def _lagged_columns(X: np.ndarray, max_lag: int):
    T = X.shape[0]

    def col(v: int, lag: int) -> np.ndarray:
        return X[max_lag - lag:T - lag, v]
    return col


def _std_ols_coef(y: np.ndarray, Z: np.ndarray) -> float:
    """Coeficiente estandarizado de la primera columna de Z en la regresión de y."""
    sd = Z.std(axis=0)
    if y.std() == 0 or np.any(sd == 0):
        return float("nan")
    Zs = (Z - Z.mean(axis=0)) / sd
    ys = (y - y.mean()) / y.std()
    beta, _, rank, _ = np.linalg.lstsq(Zs, ys, rcond=None)
    if rank < Zs.shape[1]:
        return float("nan")
    return float(beta[0])


def _resid(y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    if Z.shape[1] == 0:
        return y - y.mean()
    Z1 = np.column_stack([np.ones(len(y)), Z])
    beta, *_ = np.linalg.lstsq(Z1, y, rcond=None)
    return y - Z1 @ beta


def compute_strength(df: pd.DataFrame, X: np.ndarray, names: Sequence[str], max_lag: int) -> pd.DataFrame:
    """Rellena ``strength`` y ``strength_method`` según §1.3 (datos ya preprocesados)."""
    if df.empty:
        return df
    idx = {n: i for i, n in enumerate(names)}
    col = _lagged_columns(np.asarray(X, dtype=float), max_lag)
    parents: dict[int, set[tuple[int, int]]] = {i: set() for i in range(len(names))}
    for r in df[df["in_consensus"] & (df["edge_type"] == "-->")].itertuples(index=False):
        parents[idx[r.target]].add((idx[r.source], int(r.lag)))
    strength, method = [], []
    for r in df.itertuples(index=False):
        s, t, k = idx[r.source], idx[r.target], int(r.lag)
        if r.edge_type == "-->":
            regs = [(s, k)] + sorted(parents[t] - {(s, k)})
            Z = np.column_stack([col(v, l) for v, l in regs])
            strength.append(_std_ols_coef(col(t, 0), Z)); method.append("ols_std")
        else:
            cond = sorted((parents[s] | parents[t]) - {(s, 0), (t, 0)})
            Z = np.column_stack([col(v, l) for v, l in cond]) if cond else np.empty((len(col(s, 0)), 0))
            rs, rt = _resid(col(s, 0), Z), _resid(col(t, 0), Z)
            den = np.sqrt((rs @ rs) * (rt @ rt))
            strength.append(float(rs @ rt / den) if den > 0 else float("nan"))
            method.append("partial_corr")
    out = df.copy()
    out["strength"] = strength
    out["strength_method"] = method
    out.attrs = dict(df.attrs)
    return out

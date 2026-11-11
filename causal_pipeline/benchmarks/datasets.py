"""Cargadores de datasets embebidos (sin red)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..graph import CausalGraph, Edge

DATA_DIR = Path(__file__).resolve().parent / "data"
SACHS_CDT_TO_BN = {"praf": "Raf", "pmek": "Mek", "plcg": "Plcg", "PIP2": "PIP2", "PIP3": "PIP3",
                   "p44/42": "Erk", "pakts473": "Akt", "PKA": "PKA", "PKC": "PKC", "P38": "P38",
                   "pjnk": "Jnk"}

__all__ = ["load_sachs", "load_tuebingen", "load_bnlearn", "load_macrodata_identity",
           "graph_from_edges"]


def graph_from_edges(nodes, edges) -> CausalGraph:
    g = CausalGraph(list(nodes))
    for a, b in edges:
        if not g.adjacent(a, b):
            g.add_edge(Edge(a, b))
    return g


def _example_model(name: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pgmpy.utils import get_example_model
        return get_example_model(name)


def load_sachs(log1p: bool = True) -> tuple[pd.DataFrame, CausalGraph, CausalGraph]:
    """Sachs (7466×11) con nombres bnlearn; verdades: bnlearn (17) y cdt (18)."""
    X = pd.read_csv(DATA_DIR / "cyto_full_data.csv").rename(columns=SACHS_CDT_TO_BN)
    if log1p:
        X = np.log1p(X)
    tgt = pd.read_csv(DATA_DIR / "cyto_full_target.csv")
    nodes = list(X.columns)
    cdt_truth = graph_from_edges(nodes, [(SACHS_CDT_TO_BN[a], SACHS_CDT_TO_BN[b])
                                         for a, b in zip(tgt.Cause, tgt.Effect)])
    bn = _example_model("sachs")
    bn_truth = graph_from_edges(nodes, list(bn.edges()))
    return X, bn_truth, cdt_truth


def load_tuebingen() -> list[tuple[str, np.ndarray, np.ndarray, int]]:
    """Lista (id, A, B, etiqueta) con 1 = A→B. Pares no escalares o de distinta longitud se omiten."""
    P = pd.read_csv(DATA_DIR / "Tuebingen_pairs.csv")
    T = pd.read_csv(DATA_DIR / "Tuebingen_targets.csv").set_index("SampleID")
    out = []
    for sid, a, b in zip(P.SampleID, P.A, P.B):
        A = np.array(str(a).split(), dtype=float)
        B = np.array(str(b).split(), dtype=float)
        if len(A) != len(B) or len(A) < 10:
            continue
        out.append((sid, A, B, int(T.loc[sid, "Target"])))
    return out


def load_bnlearn(name: str, n: int, seed: int = 0) -> tuple[pd.DataFrame, CausalGraph]:
    """Muestra ``n`` filas de una red bnlearn embebida en pgmpy y devuelve la verdad."""
    m = _example_model(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = m.simulate(n_samples=n, seed=seed, show_progress=False) \
            if "show_progress" in m.simulate.__code__.co_varnames else m.simulate(n_samples=n, seed=seed)
    nodes = list(df.columns)
    return df, graph_from_edges(nodes, list(m.edges()))


def load_macrodata_identity() -> pd.DataFrame:
    """macrodata: ``infl`` y la serie construida 400·Δlog(cpi) + 4 series macro en diferencias."""
    from statsmodels.datasets import macrodata

    d = macrodata.load_pandas().data
    out = pd.DataFrame({
        "infl": d["infl"],
        "cpi_infl": 400 * np.log(d["cpi"]).diff(),
        "d_realgdp": 400 * np.log(d["realgdp"]).diff(),
        "d_realcons": 400 * np.log(d["realcons"]).diff(),
        "d_realinv": 400 * np.log(d["realinv"]).diff(),
        "d_unemp": d["unemp"].diff(),
    }).dropna()
    out.index = pd.period_range("1959Q2", periods=len(out), freq="Q")
    return out

"""
Etapa 4–5: Ensemble de Causal Discovery + propagación de incertidumbre del grafo.

Ejecuta múltiples algoritmos (PC, FCI, GES, LiNGAM para tabulares;
PCMCI+, VAR-LiNGAM, Bagged-PCMCI+ para series temporales), construye
una matriz de consenso y propaga la incertidumbre estructural.

Principio: NO colapsar un CPDAG/PAG en un DAG arbitrario único.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

logger = logging.getLogger("causal_pipeline.discovery")


@dataclass
class SingleDiscoveryResult:
    """Resultado de un solo algoritmo de causal discovery."""
    algorithm: str
    graph: NDArray            # Matriz de adyacencia (puede ser CPDAG/PAG)
    graph_type: str           # "dag" | "cpdag" | "pag"
    edge_confidences: NDArray | None = None  # Bootstrap frequencies
    metadata: dict = field(default_factory=dict)


@dataclass
class EnsembleResult:
    """Resultado del ensemble de causal discovery."""
    individual_results: list[SingleDiscoveryResult]
    consensus_matrix: NDArray          # Frecuencia de cada arista [0,1]
    orientation_agreement: NDArray     # Acuerdo en orientación [0,1]
    variable_names: list[str]
    compatible_dags: list[NDArray]     # DAGs enumerados del CPDAG/PAG
    effect_range: dict[str, tuple[float, float]] | None = None


# ─── Algoritmos tabulares ─────────────────────────────────

def run_pc(
    data: NDArray,
    names: list[str],
    cfg: dict[str, Any],
) -> SingleDiscoveryResult:
    """Ejecuta PC (Peter-Clark) via causal-learn."""
    from causallearn.search.ConstraintBased.PC import pc

    alpha = cfg.get("alpha", 0.05)
    indep_test = cfg.get("indep_test", "fisherz")

    logger.info(f"Ejecutando PC (alpha={alpha}, test={indep_test})")
    cg = pc(data, alpha=alpha, indep_test=indep_test, node_names=names)

    # Extraer matriz de adyacencia del grafo
    adj = cg.G.graph  # Formato causal-learn

    return SingleDiscoveryResult(
        algorithm="PC",
        graph=adj,
        graph_type="cpdag",
        metadata={"alpha": alpha, "indep_test": indep_test},
    )


def run_fci(
    data: NDArray,
    names: list[str],
    cfg: dict[str, Any],
) -> SingleDiscoveryResult:
    """Ejecuta FCI — crucial para representar confusión latente."""
    from causallearn.search.ConstraintBased.FCI import fci

    alpha = cfg.get("alpha", 0.05)
    indep_test = cfg.get("indep_test", "fisherz")

    logger.info(f"Ejecutando FCI (alpha={alpha}, test={indep_test})")
    G, edges = fci(data, independence_test_method=indep_test, alpha=alpha)

    adj = G.graph

    return SingleDiscoveryResult(
        algorithm="FCI",
        graph=adj,
        graph_type="pag",
        metadata={"alpha": alpha, "indep_test": indep_test},
    )


def run_ges(
    data: NDArray,
    names: list[str],
    cfg: dict[str, Any],
) -> SingleDiscoveryResult:
    """Ejecuta GES (Greedy Equivalence Search)."""
    from causallearn.search.ScoreBased.GES import ges

    score_func = cfg.get("score_func", "local_score_BIC")

    logger.info(f"Ejecutando GES (score={score_func})")
    record = ges(data, score_func=score_func, node_names=names)

    adj = record["G"].graph

    return SingleDiscoveryResult(
        algorithm="GES",
        graph=adj,
        graph_type="cpdag",
        metadata={"score_func": score_func},
    )


def run_lingam(
    data: NDArray,
    names: list[str],
    cfg: dict[str, Any],
) -> SingleDiscoveryResult:
    """
    Ejecuta LiNGAM (explota no gaussianidad para identificar direcciones).

    Usar como miembro del ensemble, no como verdad única.
    """
    import lingam

    method = cfg.get("method", "direct")

    logger.info(f"Ejecutando LiNGAM ({method})")
    if method == "direct":
        model = lingam.DirectLiNGAM()
    else:
        model = lingam.ICALiNGAM()

    model.fit(data)
    adj = model.adjacency_matrix_

    return SingleDiscoveryResult(
        algorithm=f"LiNGAM-{method}",
        graph=adj,
        graph_type="dag",
        metadata={"method": method, "causal_order": model.causal_order_.tolist()},
    )


# ─── Algoritmos de series temporales ─────────────────────

def run_pcmciplus(
    data: NDArray,
    names: list[str],
    cfg: dict[str, Any],
) -> SingleDiscoveryResult:
    """
    Ejecuta PCMCI+ para descubrimiento causal en series temporales.

    Diseñado para relaciones causales rezagadas y contemporáneas
    en datos autocorrelacionados.
    """
    import tigramite
    from tigramite.pcmci import PCMCI
    from tigramite import data_processing as pp

    tau_max = cfg.get("tau_max", 12)
    pc_alpha = cfg.get("pc_alpha", 0.05)
    cond_ind_test_name = cfg.get("cond_ind_test", "ParCorr")

    # Seleccionar test de independencia condicional
    if cond_ind_test_name == "ParCorr":
        from tigramite.independence_tests.parcorr import ParCorr
        cond_ind_test = ParCorr()
    elif cond_ind_test_name == "GPDC":
        from tigramite.independence_tests.gpdc import GPDC
        cond_ind_test = GPDC()
    elif cond_ind_test_name == "CMIknn":
        from tigramite.independence_tests.cmiknn import CMIknn
        cond_ind_test = CMIknn()
    else:
        from tigramite.independence_tests.parcorr import ParCorr
        cond_ind_test = ParCorr()

    logger.info(f"Ejecutando PCMCI+ (tau_max={tau_max}, alpha={pc_alpha})")

    dataframe = pp.DataFrame(data, var_names=names)
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test)

    results = pcmci.run_pcmciplus(
        tau_max=tau_max,
        pc_alpha=pc_alpha,
    )

    # Extraer grafo: results['graph'] tiene shape (n_vars, n_vars, tau_max+1)
    graph = results["graph"]
    val_matrix = results["val_matrix"]

    # Crear matriz de adyacencia contemporánea (lag=0)
    p = len(names)
    adj_contemp = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            if graph[i, j, 0] == "-->":
                adj_contemp[i, j] = val_matrix[i, j, 0]
            elif graph[i, j, 0] == "o-o":
                adj_contemp[i, j] = val_matrix[i, j, 0]

    return SingleDiscoveryResult(
        algorithm="PCMCI+",
        graph=adj_contemp,
        graph_type="cpdag",  # puede contener orientaciones ambiguas
        metadata={
            "tau_max": tau_max,
            "full_graph": graph,
            "val_matrix": val_matrix,
            "cond_ind_test": cond_ind_test_name,
        },
    )


def run_var_lingam(
    data: NDArray,
    names: list[str],
    cfg: dict[str, Any],
) -> SingleDiscoveryResult:
    """Ejecuta VAR-LiNGAM para series temporales."""
    import lingam

    lags = cfg.get("lags", 12)

    logger.info(f"Ejecutando VAR-LiNGAM (lags={lags})")
    model = lingam.VARLiNGAM(lags=lags)
    model.fit(data)

    # Matriz contemporánea
    adj = model.adjacency_matrices_[0]

    return SingleDiscoveryResult(
        algorithm="VAR-LiNGAM",
        graph=adj,
        graph_type="dag",
        metadata={
            "lags": lags,
            "lagged_matrices": [m.tolist() for m in model.adjacency_matrices_[1:]],
            "causal_order": model.causal_order_.tolist(),
        },
    )


# ─── Ensemble y consenso ─────────────────────────────────

def build_consensus_matrix(
    results: list[SingleDiscoveryResult],
    min_agreement: float = 0.6,
) -> tuple[NDArray, NDArray]:
    """
    Construye matriz de consenso a partir del ensemble.

    Returns
    -------
    consensus : Frecuencia de cada arista (i→j) en [0, 1]
    orientation_agreement : Acuerdo en la orientación [0, 1]
    """
    if not results:
        raise ValueError("No hay resultados de discovery")

    p = results[0].graph.shape[0]
    n_algo = len(results)

    # Contar presencia de aristas (cualquier dirección)
    edge_count = np.zeros((p, p))
    # Contar orientación específica i→j
    orient_count = np.zeros((p, p))

    for r in results:
        adj = r.graph
        for i in range(p):
            for j in range(p):
                if i == j:
                    continue
                # Arista presente (cualquier dirección)
                if abs(adj[i, j]) > 1e-10 or abs(adj[j, i]) > 1e-10:
                    edge_count[i, j] = edge_count.get((i, j), 0) if False else edge_count[i, j] + 0.5
                    edge_count[j, i] += 0.5
                # Orientación i→j
                if abs(adj[i, j]) > 1e-10:
                    orient_count[i, j] += 1

    # Normalizar
    edge_count /= n_algo
    consensus = edge_count

    # Acuerdo en orientación: proporción de algoritmos que dan la misma dirección
    orientation_agreement = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p):
            total = orient_count[i, j] + orient_count[j, i]
            if total > 0:
                orientation_agreement[i, j] = max(orient_count[i, j], orient_count[j, i]) / total
                orientation_agreement[j, i] = orientation_agreement[i, j]

    return consensus, orientation_agreement


def enumerate_compatible_dags(
    cpdag: NDArray,
    max_dags: int = 100,
) -> list[NDArray]:
    """
    Enumera DAGs compatibles con un CPDAG.

    Para cada arista no dirigida, prueba ambas orientaciones
    verificando aciclicidad. Limita a max_dags.
    """
    p = cpdag.shape[0]

    # Encontrar aristas no dirigidas (presentes en ambas direcciones)
    undirected = []
    for i in range(p):
        for j in range(i + 1, p):
            if abs(cpdag[i, j]) > 1e-10 and abs(cpdag[j, i]) > 1e-10:
                undirected.append((i, j))

    if len(undirected) == 0:
        return [cpdag.copy()]

    if 2 ** len(undirected) > max_dags:
        logger.warning(
            f"{len(undirected)} aristas ambiguas → {2**len(undirected)} DAGs posibles. "
            f"Muestreando {max_dags}."
        )

    dags = []
    rng = np.random.default_rng(42)

    # Intentar orientaciones
    n_attempts = min(2 ** len(undirected), max_dags * 10)
    for _ in range(n_attempts):
        if len(dags) >= max_dags:
            break

        candidate = cpdag.copy()
        # Orientar cada arista ambigua aleatoriamente
        for i, j in undirected:
            if rng.random() < 0.5:
                candidate[j, i] = 0  # mantener i→j
            else:
                candidate[i, j] = 0  # mantener j→i

        # Verificar aciclicidad
        if _is_dag(candidate):
            # Verificar que no es duplicado
            is_dup = any(np.allclose(candidate, d) for d in dags)
            if not is_dup:
                dags.append(candidate)

    logger.info(f"DAGs compatibles enumerados: {len(dags)}")
    return dags


def _is_dag(adj: NDArray) -> bool:
    """Verifica si una matriz de adyacencia es un DAG (sin ciclos)."""
    p = adj.shape[0]
    visited = np.zeros(p, dtype=int)  # 0=no, 1=en progreso, 2=done

    def dfs(node):
        visited[node] = 1
        children = np.where(np.abs(adj[:, node]) > 1e-10)[0]
        for ch in children:
            if visited[ch] == 1:
                return False  # ciclo
            if visited[ch] == 0 and not dfs(ch):
                return False
        visited[node] = 2
        return True

    for i in range(p):
        if visited[i] == 0:
            if not dfs(i):
                return False
    return True


# ─── Orquestador principal ───────────────────────────────

def run_discovery_ensemble(
    data: pd.DataFrame,
    cfg: dict[str, Any],
    mode: Literal["tabular", "timeseries"] = "tabular",
) -> EnsembleResult:
    """
    Ejecuta el ensemble completo de causal discovery.

    Parameters
    ----------
    data : DataFrame con las variables
    cfg : sección 'discovery' de la configuración
    mode : "tabular" o "timeseries"
    """
    names = list(data.columns)
    X = data.values
    results = []

    if mode == "tabular":
        algos_cfg = cfg.get("tabular_algorithms", {})

        if "pc" in algos_cfg:
            try:
                results.append(run_pc(X, names, algos_cfg["pc"]))
            except Exception as e:
                logger.error(f"PC falló: {e}")

        if "fci" in algos_cfg:
            try:
                results.append(run_fci(X, names, algos_cfg["fci"]))
            except Exception as e:
                logger.error(f"FCI falló: {e}")

        if "ges" in algos_cfg:
            try:
                results.append(run_ges(X, names, algos_cfg["ges"]))
            except Exception as e:
                logger.error(f"GES falló: {e}")

        if "lingam" in algos_cfg:
            try:
                results.append(run_lingam(X, names, algos_cfg["lingam"]))
            except Exception as e:
                logger.error(f"LiNGAM falló: {e}")

    elif mode == "timeseries":
        algos_cfg = cfg.get("timeseries_algorithms", {})

        if "pcmciplus" in algos_cfg:
            try:
                results.append(run_pcmciplus(X, names, algos_cfg["pcmciplus"]))
            except Exception as e:
                logger.error(f"PCMCI+ falló: {e}")

        if "var_lingam" in algos_cfg:
            try:
                results.append(run_var_lingam(X, names, algos_cfg["var_lingam"]))
            except Exception as e:
                logger.error(f"VAR-LiNGAM falló: {e}")

    if not results:
        raise RuntimeError("Ningún algoritmo de discovery completó exitosamente")

    # Ensemble
    ensemble_cfg = cfg.get("ensemble", {})
    min_agreement = ensemble_cfg.get("min_agreement", 0.6)

    consensus, orientation = build_consensus_matrix(results, min_agreement)

    # Enumerar DAGs compatibles si se solicita
    compatible_dags = []
    if ensemble_cfg.get("propagate_graph_uncertainty", True):
        # Usar el CPDAG del primer resultado con tipo cpdag/pag
        for r in results:
            if r.graph_type in ("cpdag", "pag"):
                max_dags = cfg.get("graph_uncertainty", {}).get("max_dags", 100)
                compatible_dags = enumerate_compatible_dags(r.graph, max_dags)
                break

    logger.info(
        f"Ensemble completado: {len(results)} algoritmos, "
        f"{len(compatible_dags)} DAGs compatibles"
    )

    return EnsembleResult(
        individual_results=results,
        consensus_matrix=consensus,
        orientation_agreement=orientation,
        variable_names=names,
        compatible_dags=compatible_dags,
    )

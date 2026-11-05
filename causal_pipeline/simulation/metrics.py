"""
Métricas de evaluación para simulaciones.

Métricas de recuperación del grafo (SHD, F1, orientación)
y métricas de estimación causal (bias, RMSE, coverage).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ─── Métricas del grafo ──────────────────────────────────

def structural_hamming_distance(true_dag: NDArray, est_dag: NDArray) -> int:
    """Structural Hamming Distance entre dos DAGs."""
    true_bin = (true_dag != 0).astype(int)
    est_bin = (est_dag != 0).astype(int)

    # SHD = aristas faltantes + aristas sobrantes + orientaciones incorrectas
    shd = 0
    p = true_bin.shape[0]
    for i in range(p):
        for j in range(i + 1, p):
            true_ij = true_bin[i, j] + true_bin[j, i]
            est_ij = est_bin[i, j] + est_bin[j, i]

            if true_ij == 0 and est_ij > 0:
                shd += 1  # arista sobrante
            elif true_ij > 0 and est_ij == 0:
                shd += 1  # arista faltante
            elif true_ij > 0 and est_ij > 0:
                # Ambos tienen arista: verificar orientación
                if (true_bin[i, j] != est_bin[i, j] or
                        true_bin[j, i] != est_bin[j, i]):
                    shd += 1  # orientación incorrecta
    return shd


def skeleton_f1(true_dag: NDArray, est_dag: NDArray) -> dict[str, float]:
    """Precision, recall y F1 del skeleton (ignorando orientación)."""
    true_skel = ((true_dag != 0) | (true_dag.T != 0)).astype(int)
    est_skel = ((est_dag != 0) | (est_dag.T != 0)).astype(int)

    # Solo upper triangle para no contar doble
    p = true_skel.shape[0]
    true_edges = set()
    est_edges = set()
    for i in range(p):
        for j in range(i + 1, p):
            if true_skel[i, j]:
                true_edges.add((i, j))
            if est_skel[i, j]:
                est_edges.add((i, j))

    tp = len(true_edges & est_edges)
    fp = len(est_edges - true_edges)
    fn = len(true_edges - est_edges)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def orientation_f1(true_dag: NDArray, est_dag: NDArray) -> dict[str, float]:
    """Precision, recall y F1 de las orientaciones (aristas dirigidas)."""
    true_bin = (true_dag != 0).astype(int)
    est_bin = (est_dag != 0).astype(int)

    true_directed = set()
    est_directed = set()
    p = true_bin.shape[0]
    for i in range(p):
        for j in range(p):
            if true_bin[i, j]:
                true_directed.add((i, j))
            if est_bin[i, j]:
                est_directed.add((i, j))

    tp = len(true_directed & est_directed)
    fp = len(est_directed - true_directed)
    fn = len(true_directed - est_directed)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


# ─── Métricas de estimación causal ───────────────────────

def ate_metrics(
    true_ate: float,
    estimated_ates: NDArray,
    confidence_intervals: NDArray | None = None,
    alpha: float = 0.05,
) -> dict[str, float]:
    """
    Métricas de estimación del ATE sobre múltiples replicaciones.

    Parameters
    ----------
    true_ate : float
    estimated_ates : array de shape (n_reps,)
    confidence_intervals : array de shape (n_reps, 2) con [lower, upper]
    alpha : nivel de significancia
    """
    bias = float(np.mean(estimated_ates) - true_ate)
    abs_bias = float(np.mean(np.abs(estimated_ates - true_ate)))
    rmse = float(np.sqrt(np.mean((estimated_ates - true_ate) ** 2)))
    std = float(np.std(estimated_ates))

    result = {
        "bias": bias,
        "abs_bias": abs_bias,
        "rmse": rmse,
        "std": std,
        "mean_estimate": float(np.mean(estimated_ates)),
    }

    if confidence_intervals is not None:
        covered = ((confidence_intervals[:, 0] <= true_ate) &
                   (true_ate <= confidence_intervals[:, 1]))
        result["coverage"] = float(np.mean(covered))
        result["mean_ci_width"] = float(np.mean(
            confidence_intervals[:, 1] - confidence_intervals[:, 0]
        ))

    return result


def cate_metrics(
    true_cate: NDArray,
    estimated_cate: NDArray,
) -> dict[str, float]:
    """Métricas de estimación del CATE."""
    mse = float(np.mean((estimated_cate - true_cate) ** 2))
    rmse = float(np.sqrt(mse))
    corr = float(np.corrcoef(true_cate, estimated_cate)[0, 1])
    rank_corr = float(
        np.corrcoef(
            np.argsort(np.argsort(true_cate)),
            np.argsort(np.argsort(estimated_cate)),
        )[0, 1]
    )

    return {
        "rmse": rmse,
        "correlation": corr,
        "rank_correlation": rank_corr,
        "bias": float(np.mean(estimated_cate - true_cate)),
    }


def irf_metrics(
    true_irf: NDArray,
    estimated_irf: NDArray,
    horizon: int | None = None,
) -> dict[str, float]:
    """Métricas para Impulse Response Functions."""
    if horizon is not None:
        true_irf = true_irf[:horizon]
        estimated_irf = estimated_irf[:horizon]

    mse = float(np.mean((estimated_irf - true_irf) ** 2))
    rmse = float(np.sqrt(mse))
    max_error = float(np.max(np.abs(estimated_irf - true_irf)))

    # ¿Acertó el signo del efecto acumulado?
    sign_match = bool(np.sign(np.sum(true_irf)) == np.sign(np.sum(estimated_irf)))

    return {
        "rmse": rmse,
        "max_error": max_error,
        "cumulative_bias": float(np.sum(estimated_irf) - np.sum(true_irf)),
        "sign_correct": sign_match,
    }

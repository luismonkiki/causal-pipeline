"""
Métricas de evaluación para simulaciones.

Métricas de recuperación del grafo (SHD, F1, orientación)
y métricas de estimación causal (bias, RMSE, coverage).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# ─── Métricas del grafo (redirigidas a evaluation.metrics, R21) ──────
# Las matrices de entrada usan la convención heredada del DGP (fila = hijo).
# Se convierten a CausalGraph en el borde y se evalúan con ``evaluate``.

def _graphs(true_dag: NDArray, est_dag: NDArray):
    from ..graph import CausalGraph

    true_dag, est_dag = np.asarray(true_dag), np.asarray(est_dag)
    if true_dag.shape != est_dag.shape:
        raise ValueError(f"Formas distintas: {true_dag.shape} vs {est_dag.shape}")
    names = [f"X{i}" for i in range(true_dag.shape[0])]
    return (CausalGraph.from_amat(est_dag, names, convention="row_is_child"),
            CausalGraph.from_amat(true_dag, names, convention="row_is_child"))


def structural_hamming_distance(true_dag: NDArray, est_dag: NDArray) -> int:
    """SHD (espacio DAG). Redirige a ``evaluation.metrics.evaluate``."""
    from ..evaluation.metrics import evaluate

    est, truth = _graphs(true_dag, est_dag)
    return int(evaluate(est, truth, compare_to="dag")["shd"])


def skeleton_f1(true_dag: NDArray, est_dag: NDArray) -> dict[str, float]:
    """Precisión, recall y F1 del esqueleto. Redirige a ``evaluate``."""
    from ..evaluation.metrics import evaluate

    est, truth = _graphs(true_dag, est_dag)
    m = evaluate(est, truth, compare_to="dag")
    return {"precision": m["skeleton_precision"], "recall": m["skeleton_recall"], "f1": m["skeleton_f1"]}


def orientation_f1(true_dag: NDArray, est_dag: NDArray) -> dict[str, float]:
    """Precisión, recall y F1 de orientación (solo pares verdaderamente adyacentes)."""
    from ..evaluation.metrics import evaluate

    est, truth = _graphs(true_dag, est_dag)
    m = evaluate(est, truth, compare_to="dag")
    return {"precision": m["orient_precision"], "recall": m["orient_recall"], "f1": m["orient_f1"]}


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

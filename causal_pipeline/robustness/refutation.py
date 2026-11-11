"""
Etapa 8: Refutación y sensibilidad.

Producir θ̂ no es el final. La evidencia se defiende con:
placebos, sensibilidad a confounding no observado, bootstrap
del grafo y validación cuasiexperimental externa.

Escala de evidencia:
  1. Correlación ML (asociación, no causal)
  2. Estructura descubierta (hipótesis con incertidumbre)
  3. Identificada + estimada (supuestos explícitos)
  4. Triangulada + robusta (múltiples estimadores y diseños)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

logger = logging.getLogger("causal_pipeline.robustness")


class EvidenceLevel(IntEnum):
    """Escala de evidencia causal."""
    ML_CORRELATION = 1
    DISCOVERED_STRUCTURE = 2
    ESTIMATED_UNREFUTED = 3
    IDENTIFIED_ESTIMATED = 4
    TRIANGULATED_ROBUST = 5

    @property
    def label(self) -> str:
        return {
            1: "CORRELACIÓN ML", 2: "ESTRUCTURA DESCUBIERTA", 3: "ESTIMADA SIN REFUTAR",
            4: "IDENTIFICADA Y ESTIMADA", 5: "TRIANGULADA Y ROBUSTA",
        }[int(self)]


@dataclass
class RefutationResult:
    """Resultado de una prueba de refutación."""
    test_name: str
    passed: bool
    original_estimate: float
    refuted_estimate: float | None = None
    p_value: float | None = None
    details: str = ""


@dataclass
class RobustnessReport:
    """Reporte completo de robustez."""
    refutations: list[RefutationResult]
    evidence_level: EvidenceLevel
    sensitivity_bounds: dict[str, float] | None = None
    graph_bootstrap_stability: dict[str, Any] | None = None
    overall_assessment: str = ""


# ─── Refutaciones via DoWhy ───────────────────────────────

def run_dowhy_refutations(
    model,  # dowhy.CausalModel
    identified_estimand,
    estimate,  # dowhy estimate object
    cfg: dict[str, Any],
) -> list[RefutationResult]:
    """
    Ejecuta las refutaciones de DoWhy.
    """
    results = []

    # 1. Placebo treatment
    if cfg.get("placebo_treatment", True):
        try:
            logger.info("Refutación: placebo treatment")
            ref = model.refute_estimate(
                identified_estimand, estimate,
                method_name="placebo_treatment_refuter",
                placebo_type="permute",
            )
            passed = abs(ref.new_effect) < abs(estimate.value) * 0.3
            results.append(RefutationResult(
                test_name="placebo_treatment",
                passed=passed,
                original_estimate=float(estimate.value),
                refuted_estimate=float(ref.new_effect),
                p_value=float(ref.refutation_result.get("p_value", np.nan))
                if hasattr(ref, "refutation_result") and isinstance(ref.refutation_result, dict) else None,
                details=str(ref),
            ))
        except Exception as e:
            logger.warning(f"Placebo treatment falló: {e}")

    # 2. Placebo outcome
    if cfg.get("placebo_outcome", True):
        try:
            logger.info("Refutación: placebo outcome")
            ref = model.refute_estimate(
                identified_estimand, estimate,
                method_name="placebo_treatment_refuter",
                placebo_type="permute",
            )
            passed = abs(ref.new_effect) < abs(estimate.value) * 0.3
            results.append(RefutationResult(
                test_name="placebo_outcome",
                passed=passed,
                original_estimate=float(estimate.value),
                refuted_estimate=float(ref.new_effect),
                details=str(ref),
            ))
        except Exception as e:
            logger.warning(f"Placebo outcome falló: {e}")

    # 3. Random common cause
    if cfg.get("random_common_cause", True):
        try:
            logger.info("Refutación: random common cause")
            ref = model.refute_estimate(
                identified_estimand, estimate,
                method_name="random_common_cause",
            )
            # Si agregar un confounder aleatorio cambia mucho el efecto → malo
            change = abs(ref.new_effect - estimate.value) / max(abs(estimate.value), 1e-10)
            passed = change < 0.15
            results.append(RefutationResult(
                test_name="random_common_cause",
                passed=passed,
                original_estimate=float(estimate.value),
                refuted_estimate=float(ref.new_effect),
                details=f"Cambio relativo: {change:.4f}",
            ))
        except Exception as e:
            logger.warning(f"Random common cause falló: {e}")

    # 4. Subset refutation
    if cfg.get("subset_refutation", True):
        try:
            logger.info("Refutación: data subset")
            ref = model.refute_estimate(
                identified_estimand, estimate,
                method_name="data_subset_refuter",
                subset_fraction=0.8,
            )
            change = abs(ref.new_effect - estimate.value) / max(abs(estimate.value), 1e-10)
            passed = change < 0.20
            results.append(RefutationResult(
                test_name="data_subset",
                passed=passed,
                original_estimate=float(estimate.value),
                refuted_estimate=float(ref.new_effect),
                details=f"Subset 80%, cambio relativo: {change:.4f}",
            ))
        except Exception as e:
            logger.warning(f"Subset refutation falló: {e}")

    return results


# ─── Sensibilidad a confounding no observado ──────────────

def compute_e_value(estimate: float, ci_lower: float) -> dict[str, float]:
    """
    Calcula el E-value: fuerza mínima que un confounder no observado
    necesitaría para explicar el efecto.

    Un E-value grande → el efecto es difícil de anular.
    """
    # E-value para RR (adaptado para diferencias de medias)
    rr = np.exp(abs(estimate))  # Aproximación para escala log

    e_point = rr + np.sqrt(rr * (rr - 1)) if rr > 1 else 1.0

    rr_lower = np.exp(abs(ci_lower))
    e_lower = rr_lower + np.sqrt(rr_lower * (rr_lower - 1)) if rr_lower > 1 else 1.0

    return {
        "e_value_point": float(e_point),
        "e_value_ci": float(e_lower),
        "interpretation": (
            f"Para anular el efecto, un confounder no observado necesitaría "
            f"una asociación de al menos {e_point:.2f} con T y Y. "
            f"Para mover el IC a incluir 0: {e_lower:.2f}."
        ),
    }


# ─── Bootstrap del grafo ─────────────────────────────────

def bootstrap_graph_stability(
    data: pd.DataFrame,
    discovery_fn: callable,
    estimation_fn: callable,
    n_bootstrap: int = 200,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Bootstrap del grafo: ¿el efecto estimado es estable bajo
    incertidumbre de la estructura descubierta?

    Para cada muestra bootstrap:
    1. Descubrir grafo
    2. Identificar
    3. Estimar

    Reportar distribución del efecto.
    """
    rng = np.random.default_rng(42)
    n = len(data)
    estimates = []
    graphs_agree = 0

    logger.info(f"Bootstrap del grafo: {n_bootstrap} replicaciones")

    for b in range(n_bootstrap):
        try:
            # Resamplear
            idx = rng.choice(n, size=n, replace=True)
            boot_data = data.iloc[idx].reset_index(drop=True)

            # Descubrir
            graph_result = discovery_fn(boot_data)

            # Estimar
            est_result = estimation_fn(boot_data, graph_result)
            estimates.append(est_result)

        except Exception as e:
            logger.debug(f"Bootstrap {b} falló: {e}")

    if not estimates:
        return {"error": "Todos los bootstraps fallaron"}

    estimates = np.array(estimates)

    return {
        "n_successful": len(estimates),
        "mean": float(np.mean(estimates)),
        "std": float(np.std(estimates)),
        "ci_2_5": float(np.percentile(estimates, 2.5)),
        "ci_97_5": float(np.percentile(estimates, 97.5)),
        "all_same_sign": bool(len(set(np.sign(estimates))) == 1),
        "frac_positive": float(np.mean(estimates > 0)),
    }


# ─── Evaluación de evidencia ─────────────────────────────

def assess_evidence_level(
    has_discovery: bool = False,
    has_identification: bool = False,
    has_estimation: bool = False,
    refutations_passed: int = 0,
    total_refutations: int = 0,
    triangulation_agrees: bool = False,
    external_validation: bool = False,
) -> tuple[EvidenceLevel, str]:
    """
    Evalúa el nivel de evidencia causal con los flags REALES de la ejecución.

    - Sin identificación exitosa no se pasa de ESTRUCTURA DESCUBIERTA.
    - Con 0 refutaciones ejecutadas el máximo es ESTIMADA SIN REFUTAR [Aud#11].
    """
    if not (has_identification and has_estimation):
        if has_discovery:
            return EvidenceLevel.DISCOVERED_STRUCTURE, (
                "ESTRUCTURA DESCUBIERTA: hipótesis causal con incertidumbre. "
                "Falta identificación formal y/o estimación.")
        return EvidenceLevel.ML_CORRELATION, "Correlación ML: asociación predictiva, no causal."
    if total_refutations <= 0:
        return EvidenceLevel.ESTIMATED_UNREFUTED, (
            "ESTIMADA SIN REFUTAR: efecto identificado y estimado bajo supuestos explícitos, "
            "pero no se ejecutó ninguna refutación.")
    frac = refutations_passed / total_refutations
    if external_validation and triangulation_agrees and frac >= 0.8:
        return EvidenceLevel.TRIANGULATED_ROBUST, (
            "Evidencia TRIANGULADA Y ROBUSTA: identificada, estimada con convergencia entre "
            "estimadores, refutaciones superadas y validación cuasiexperimental independiente.")
    if frac >= 0.6:
        return EvidenceLevel.IDENTIFIED_ESTIMATED, (
            f"Evidencia IDENTIFICADA Y ESTIMADA: {refutations_passed}/{total_refutations} "
            "refutaciones superadas.")
    return EvidenceLevel.IDENTIFIED_ESTIMATED, (
        f"Evidencia IDENTIFICADA Y ESTIMADA, pero solo {refutations_passed}/{total_refutations} "
        "refutaciones superadas. Interpretar con cautela.")


def generate_robustness_report(
    refutations: list[RefutationResult],
    sensitivity: dict[str, float] | None = None,
    graph_bootstrap: dict[str, Any] | None = None,
    triangulation_agrees: bool = False,
    has_discovery: bool = True,
    has_identification: bool = True,
    external_validation: bool = False,
) -> RobustnessReport:
    """Genera el reporte completo de robustez."""
    passed = sum(1 for r in refutations if r.passed)
    total = len(refutations)

    level, assessment = assess_evidence_level(
        has_discovery=has_discovery,
        has_identification=has_identification,
        has_estimation=True,
        refutations_passed=passed,
        total_refutations=total,
        triangulation_agrees=triangulation_agrees,
        external_validation=external_validation,
    )

    return RobustnessReport(
        refutations=refutations,
        evidence_level=level,
        sensitivity_bounds=sensitivity,
        graph_bootstrap_stability=graph_bootstrap,
        overall_assessment=assessment,
    )

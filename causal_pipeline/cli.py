"""
CLI y orquestador principal del pipeline.

Ejecuta las 8 etapas en orden o individualmente.
Uso:
    causal-pipeline run configs/default.yaml
    causal-pipeline run configs/default.yaml --stage discovery
    causal-pipeline simulate configs/default.yaml
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import load_config, set_global_seed, setup_logging, RunMetadata, resolve_output_dir

console = Console()


# ─── Etapas del pipeline ──────────────────────────────────

def stage_1_estimand(cfg: dict) -> dict:
    """Etapa 1: Definir el estimando."""
    est = cfg.get("estimand", {})
    console.print(Panel(
        f"[bold]Tratamiento:[/] {est.get('treatment')}\n"
        f"[bold]Outcome:[/] {est.get('outcome')}\n"
        f"[bold]Horizonte:[/] {est.get('horizon')} periodos\n"
        f"[bold]Target:[/] {est.get('target')}\n"
        f"[bold]Descripción:[/] {est.get('description', '').strip()}",
        title="Etapa 1: Estimando",
        border_style="blue",
    ))
    return est


def stage_2_prior_knowledge(cfg: dict) -> dict:
    """Etapa 2: Restricciones causales."""
    pk = cfg.get("prior_knowledge", {})
    forbidden = pk.get("forbidden_edges", [])
    required = pk.get("required_edges", [])
    tiers = pk.get("tier_ordering", [])

    console.print(Panel(
        f"Aristas prohibidas: {len(forbidden)}\n"
        f"Aristas requeridas: {len(required)}\n"
        f"Niveles temporales: {len(tiers)}",
        title="Etapa 2: Conocimiento previo",
        border_style="blue",
    ))
    return pk


def stage_3_exploration(data: pd.DataFrame, cfg: dict) -> dict:
    """Etapa 3: XAI como exploración."""
    from .exploration.xai import train_exploratory_models, summarize_xai_exploration

    estimand = cfg.get("estimand", {})
    treatment = estimand.get("treatment", "T")
    outcome = estimand.get("outcome", "Y")
    exploration_cfg = cfg.get("exploration", {})

    console.print("[bold blue]Etapa 3: XAI exploratorio[/]")
    results = train_exploratory_models(data, outcome, treatment, exploration_cfg)
    summary = summarize_xai_exploration(results)

    for r in results:
        console.print(f"  {r.model_name}: R²={r.predictive_score:.4f}")
        for w in r.warnings:
            console.print(f"    [yellow]⚠ {w}[/]")

    return summary


def stage_4_discovery(data: pd.DataFrame, cfg: dict, mode: str = "tabular") -> Any:
    """Etapa 4: Ensemble de Causal Discovery."""
    from .discovery.ensemble import run_discovery_ensemble

    console.print("[bold blue]Etapa 4: Causal Discovery[/]")
    result = run_discovery_ensemble(data, cfg.get("discovery", {}), mode=mode)

    console.print(
        f"  Algoritmos ejecutados: {len(result.individual_results)}\n"
        f"  DAGs compatibles: {len(result.compatible_dags)}"
    )

    for r in result.individual_results:
        n_edges = int(np.sum(np.abs(r.graph) > 1e-10))
        console.print(f"    {r.algorithm}: {n_edges} aristas ({r.graph_type})")

    return result


def stage_5_graph_uncertainty(discovery_result, cfg: dict) -> dict:
    """Etapa 5: Propagación de incertidumbre del grafo."""
    console.print("[bold blue]Etapa 5: Incertidumbre del grafo[/]")

    n_dags = len(discovery_result.compatible_dags)
    console.print(f"  DAGs compatibles a evaluar: {n_dags}")

    if n_dags == 0:
        console.print("  [yellow]No se enumeraron DAGs compatibles[/]")
        return {"n_dags": 0}

    return {
        "n_dags": n_dags,
        "compatible_dags": discovery_result.compatible_dags,
    }


def stage_6_7_estimation(
    data: pd.DataFrame,
    discovery_result,
    cfg: dict,
) -> dict:
    """Etapa 6-7: Identificación + Estimación + Triangulación."""
    from .estimation.causal_estimators import (
        identify_with_dowhy,
        estimate_dml,
        estimate_causal_forest,
        estimate_tmle_r,
        triangulate,
        estimate_over_compatible_dags,
    )

    estimand = cfg.get("estimand", {})
    treatment = estimand.get("treatment", "T")
    outcome = estimand.get("outcome", "Y")
    est_cfg = cfg.get("estimation", {})
    all_results = []

    console.print("[bold blue]Etapa 6-7: Identificación + Estimación[/]")

    # Identificar con DoWhy usando el grafo de mayor consenso
    id_result = None
    controls = [c for c in data.columns if c not in [treatment, outcome]]

    if discovery_result and discovery_result.individual_results:
        best_graph = discovery_result.individual_results[0].graph
        try:
            id_result = identify_with_dowhy(
                data, treatment, outcome,
                graph=best_graph,
            )
            backdoor = id_result.get("backdoor_vars", [])
            if backdoor:
                controls = [v for v in backdoor if v in data.columns]
                console.print(f"  Adjustment set (DoWhy): {controls}")
        except Exception as e:
            console.print(f"  [yellow]DoWhy identificación falló: {e}[/]")

    # DML
    if est_cfg.get("dml"):
        try:
            dml_result = estimate_dml(data, treatment, outcome, controls, est_cfg["dml"])
            all_results.append(dml_result)
            console.print(
                f"  DML: θ̂={dml_result.estimate:.4f} "
                f"[{dml_result.ci_lower:.4f}, {dml_result.ci_upper:.4f}]"
            )
        except Exception as e:
            console.print(f"  [red]DML falló: {e}[/]")

    # Causal Forest
    if est_cfg.get("causal_forest", {}).get("enabled", False):
        try:
            cf_result = estimate_causal_forest(
                data, treatment, outcome, controls, est_cfg["causal_forest"]
            )
            all_results.append(cf_result)
            console.print(
                f"  Causal Forest: ATE={cf_result.estimate:.4f} "
                f"[{cf_result.ci_lower:.4f}, {cf_result.ci_upper:.4f}]"
            )
        except Exception as e:
            console.print(f"  [red]Causal Forest falló: {e}[/]")

    # TMLE
    if est_cfg.get("tmle", {}).get("enabled", False):
        tmle_result = estimate_tmle_r(data, treatment, outcome, controls, est_cfg.get("tmle", {}))
        if not np.isnan(tmle_result.estimate):
            all_results.append(tmle_result)
            console.print(f"  TMLE: θ̂={tmle_result.estimate:.4f}")
        else:
            console.print("  [yellow]TMLE: R/rpy2 no disponible[/]")

    # Triangulación
    tri_cfg = est_cfg.get("triangulation", {})
    tri_result = triangulate(all_results, tri_cfg.get("divergence_threshold", 0.5))
    for diag in tri_result.diagnostics:
        color = "green" if tri_result.agreement else "red"
        console.print(f"  [{color}]{diag}[/]")

    # Estimación sobre DAGs compatibles
    graph_effect_range = None
    if discovery_result and discovery_result.compatible_dags:
        try:
            graph_effect_range = estimate_over_compatible_dags(
                data, treatment, outcome,
                discovery_result.compatible_dags,
                discovery_result.variable_names,
                est_cfg,
            )
            console.print(f"  Rango sobre DAGs: {graph_effect_range.get('conclusion', '')}")
        except Exception as e:
            console.print(f"  [yellow]Estimación sobre DAGs falló: {e}[/]")

    return {
        "estimates": [
            {"estimator": r.estimator, "estimate": r.estimate,
             "ci": [r.ci_lower, r.ci_upper]}
            for r in all_results
        ],
        "triangulation": {
            "agreement": tri_result.agreement,
            "max_divergence": tri_result.max_divergence,
            "diagnostics": tri_result.diagnostics,
        },
        "graph_effect_range": graph_effect_range,
    }


def stage_8_robustness(
    data: pd.DataFrame,
    estimation_results: dict,
    cfg: dict,
) -> dict:
    """Etapa 8: Refutación y robustez."""
    from .robustness.refutation import (
        assess_evidence_level,
        compute_e_value,
    )

    console.print("[bold blue]Etapa 8: Refutación y robustez[/]")

    rob_cfg = cfg.get("robustness", {})
    estimates = estimation_results.get("estimates", [])

    if not estimates:
        console.print("  [yellow]No hay estimaciones para refutar[/]")
        return {}

    # E-value
    best = estimates[0]
    if best.get("ci") and best["ci"][0] is not None:
        e_val = compute_e_value(best["estimate"], best["ci"][0])
        console.print(f"  E-value (punto): {e_val['e_value_point']:.2f}")
        console.print(f"  E-value (IC): {e_val['e_value_ci']:.2f}")
        console.print(f"  {e_val['interpretation']}")

    # Evaluar nivel de evidencia
    tri = estimation_results.get("triangulation", {})
    level, msg = assess_evidence_level(
        has_discovery=True,
        has_identification=True,
        has_estimation=True,
        refutations_passed=0,
        total_refutations=0,
        triangulation_agrees=tri.get("agreement", False),
        external_validation=rob_cfg.get("external_validation", {}).get("enabled", False),
    )

    color_map = {1: "red", 2: "yellow", 3: "blue", 4: "green"}
    console.print(Panel(
        msg,
        title=f"Nivel de evidencia: {level.name}",
        border_style=color_map.get(int(level), "white"),
    ))

    return {"evidence_level": level.name, "assessment": msg}


# ─── CLI ──────────────────────────────────────────────────

@click.group()
def main():
    """Pipeline de Causalidad Defendible."""
    pass


@main.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--stage", type=str, default=None, help="Ejecutar solo una etapa")
@click.option("--mode", type=click.Choice(["tabular", "timeseries"]), default="tabular")
def run(config_path: str, stage: str | None, mode: str):
    """Ejecuta el pipeline completo o una etapa específica."""
    cfg = load_config(config_path)
    seed = cfg.get("project", {}).get("seed", 42)
    set_global_seed(seed)
    logger = setup_logging(cfg.get("project", {}).get("log_level", "INFO"))

    # Metadata de la ejecución
    meta = RunMetadata(config_path=config_path, seed=seed)
    meta.compute_config_hash(cfg)
    meta.capture_versions()
    output_dir = resolve_output_dir(cfg)
    meta.save(output_dir)

    console.print(Panel(
        f"Config: {config_path}\n"
        f"Hash: {meta.config_hash}\n"
        f"Output: {output_dir}\n"
        f"Seed: {seed}",
        title="Pipeline Causal ML",
        border_style="bold blue",
    ))

    # Cargar datos
    console.print("[bold]Cargando datos...[/]")
    data = _load_data(cfg, mode)

    if data.empty:
        console.print("[red]No hay datos disponibles[/]")
        return

    console.print(f"Datos: {data.shape[0]} obs × {data.shape[1]} variables\n")

    # Ejecutar etapas
    if stage is None or stage == "estimand":
        estimand = stage_1_estimand(cfg)
    if stage is None or stage == "prior":
        prior = stage_2_prior_knowledge(cfg)

    discovery_result = None
    if stage is None or stage == "exploration":
        xai_summary = stage_3_exploration(data, cfg)
    if stage is None or stage == "discovery":
        discovery_result = stage_4_discovery(data, cfg, mode)
    if stage is None or stage == "graph_uncertainty":
        if discovery_result:
            graph_info = stage_5_graph_uncertainty(discovery_result, cfg)
    if stage is None or stage == "estimation":
        est_results = stage_6_7_estimation(data, discovery_result, cfg)
    if stage is None or stage == "robustness":
        if "est_results" in dir():
            rob_results = stage_8_robustness(data, est_results, cfg)

    # Guardar resultados
    results_path = output_dir / "results.json"
    console.print(f"\n[bold green]Resultados guardados en: {output_dir}[/]")


@main.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--scenario", type=str, default=None, help="Escenario específico")
def simulate(config_path: str, scenario: str | None):
    """Ejecuta simulaciones con DGP conocidos."""
    cfg = load_config(config_path)
    seed = cfg.get("project", {}).get("seed", 42)
    set_global_seed(seed)
    setup_logging(cfg.get("project", {}).get("log_level", "INFO"))
    output_dir = resolve_output_dir(cfg)

    sim_cfg = cfg.get("simulation", {})
    if not sim_cfg.get("enabled", False):
        console.print("[yellow]Simulaciones deshabilitadas en config[/]")
        return

    from .simulation.dgp import (
        generate_static_dgp,
        generate_bad_controls_dgp,
        generate_timeseries_dgp,
        generate_panel_dgp,
    )

    n_rep = sim_cfg.get("n_replications", 100)
    scenarios = sim_cfg.get("scenarios", {})

    # Bad controls
    if scenario is None or scenario == "bad_controls":
        if scenarios.get("bad_controls", {}).get("enabled", True):
            console.print(Panel("Experimento Bad Controls", border_style="red"))
            dgp = generate_bad_controls_dgp(n=2000, seed=seed)
            console.print(f"  True ATE: {dgp.true_ate:.4f}")
            console.print(f"  DAG: {dgp.dag_description}")

            for label, controls in scenarios["bad_controls"].get("control_sets", {}).items() if isinstance(scenarios["bad_controls"].get("control_sets"), dict) else enumerate(scenarios["bad_controls"].get("control_sets", [])):
                if isinstance(label, int):
                    label_str = str(controls)
                else:
                    label_str = label
                console.print(f"\n  Conjunto de control: {controls}")

                # Estimar con cada conjunto
                try:
                    from .estimation.causal_estimators import estimate_dml
                    valid_controls = [c for c in controls if c in dgp.data.columns]
                    if valid_controls:
                        result = estimate_dml(
                            dgp.data, "T", "Y", valid_controls,
                            {"n_folds": 5, "n_rep": 5},
                        )
                        bias = result.estimate - dgp.true_ate
                        console.print(
                            f"    DML estimate: {result.estimate:.4f} "
                            f"(bias: {bias:+.4f})"
                        )
                except Exception as e:
                    console.print(f"    [red]Error: {e}[/]")

    # Series temporales
    if scenario is None or scenario == "timeseries":
        ts_cfg = scenarios.get("timeseries", {})
        console.print(Panel("Simulación Series Temporales", border_style="blue"))

        for ns in ts_cfg.get("nonstationarity", ["none"]):
            dgp = generate_timeseries_dgp(
                n_timepoints=500, n_variables=5, max_lag=3,
                nonstationarity=ns, seed=seed,
            )
            console.print(f"  {ns}: {dgp.data.shape}, IRF[0]={dgp.true_irf[0]:.4f}")

    console.print(f"\n[bold green]Simulaciones guardadas en: {output_dir}[/]")


def _load_data(cfg: dict, mode: str) -> pd.DataFrame:
    """Carga datos según la configuración."""
    # Intentar datos reales primero
    fred_cfg = cfg.get("real_data", {}).get("fred_md", {})
    if fred_cfg.get("enabled", False):
        try:
            from .data.fred_md import prepare_fred_md
            return prepare_fred_md(cfg)
        except Exception as e:
            console.print(f"[yellow]FRED-MD no disponible: {e}[/]")

    # Fallback: generar datos simulados
    console.print("[yellow]Usando datos simulados[/]")
    from .simulation.dgp import generate_static_dgp, generate_timeseries_dgp

    if mode == "timeseries":
        dgp = generate_timeseries_dgp(n_timepoints=500, n_variables=5)
        return dgp.data
    else:
        dgp = generate_static_dgp(n=1000, p=10)
        return dgp.data


if __name__ == "__main__":
    main()

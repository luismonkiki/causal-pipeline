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

from .config import (load_config, set_global_seed, setup_logging, RunMetadata,
                     resolve_output_dir, validate as validate_config)

console = Console()


# ─── Etapas del pipeline ──────────────────────────────────

def stage_1_estimand(cfg: dict) -> dict:
    """Etapa 1: Definir el estimando."""
    est = cfg.get("estimand", {})
    console.print(Panel(
        f"[bold]Tratamiento:[/] {est.get('treatment')}\n"
        f"[bold]Outcome:[/] {est.get('outcome')}\n"
        f"[bold]Descripción:[/] {(est.get('description') or '').strip()}",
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
    """Etapa 4: descubrimiento por ensamble con remuestreo (``discover``)."""
    from .discovery.ensemble import run_discovery_ensemble

    console.print("[bold blue]Etapa 4: Causal Discovery[/]")
    result = run_discovery_ensemble(data, cfg, mode=mode)
    n_cons = int(result.edges["in_consensus"].sum())
    console.print(f"  Algoritmos ejecutados: {', '.join(result.config['algorithms_run'])}")
    console.print(f"  Aristas en consenso (estabilidad ≥ {result.config['min_stability']}): {n_cons}")
    for a, g in result.per_algorithm.items():
        console.print(f"    {a}: {len(g)} aristas (pares/rezagos)")
    for a, msg in result.failures.items():
        console.print(f"    [yellow]{a}: {msg}[/]")
    for w in result.warnings:
        console.print(f"  [yellow]⚠ {w}[/]")
    return result


def _contemporaneous(graph):
    from .graph import CausalGraph

    return CausalGraph(graph.nodes, [e for e in graph.edges() if e.lag == 0])


def stage_5_graph_uncertainty(discovery_result, cfg: dict) -> dict:
    """Etapa 5: enumera la clase de equivalencia del CONSENSO (R8)."""
    from .discovery.ensemble import max_dags_from_config
    from .graph import enumerate_mec

    console.print("[bold blue]Etapa 5: Incertidumbre del grafo[/]")
    gu = cfg.get("graph_uncertainty", {}) or {}
    G0 = _contemporaneous(discovery_result.consensus)
    out: dict[str, Any] = {"n_dags": 0, "compatible_dags": [], "warnings": []}
    if discovery_result.mode == "timeseries":
        out["warnings"].append("Modo series: se usa solo la parte contemporánea del consenso; "
                               "la confusión rezagada no se ajusta en la estimación.")
    if not G0.is_cpdag_like():
        out["warnings"].append("El consenso contiene marcas de PAG (o-o, o->, <->, x-x): "
                               "no se enumeran DAGs (usar criterios de ajuste para PAG).")
    elif G0.is_dag():
        out["compatible_dags"] = [G0]
    elif gu.get("enumerate_dags", True):
        try:
            out["compatible_dags"] = enumerate_mec(G0, max_dags=max_dags_from_config(cfg))
        except Exception as e:
            out["warnings"].append(f"Enumeración de la MEC falló: {type(e).__name__}: {e}")
        if not out["compatible_dags"]:
            out["warnings"].append("El consenso no es un CPDAG válido: ningún DAG compatible.")
    out["n_dags"] = len(out["compatible_dags"])
    console.print(f"  DAGs compatibles con el consenso: {out['n_dags']}")
    for w in out["warnings"]:
        console.print(f"  [yellow]⚠ {w}[/]")
    return out


def stage_6_7_estimation(
    data: pd.DataFrame,
    compatible_dags: list,
    cfg: dict,
) -> dict:
    """Etapa 6-7: identificación (DoWhy) + estimación + triangulación.

    Si la identificación falla NO se usan todas las variables como controles:
    se aborta la estimación con un aviso explícito [Aud#4].
    """
    from .estimation import causal_estimators as ce

    estimand = cfg.get("estimand", {})
    treatment = estimand.get("treatment", "T")
    outcome = estimand.get("outcome", "Y")
    est_cfg = cfg.get("estimation", {}) or {}
    all_results = []
    warns: list[str] = []
    out: dict[str, Any] = {"estimates": [], "warnings": warns, "has_identification": False,
                           "adjustment_set": None, "graph_effect_range": None}

    console.print("[bold blue]Etapa 6-7: Identificación + Estimación[/]")
    if not compatible_dags:
        warns.append("Sin DAG compatible: no se identifica ni se estima.")
        console.print(f"  [yellow]{warns[-1]}[/]")
        return out

    controls = None
    for k, dag in enumerate(compatible_dags):
        try:
            id_result = ce.identify_with_dowhy(data, treatment, outcome, graph=dag)
            controls = [v for v in (id_result.get("backdoor_vars") or []) if v in data.columns]
            break
        except Exception as e:
            warns.append(f"Identificación DoWhy falló en el DAG {k}: {type(e).__name__}: {e}")
    if controls is None:
        warns.append("Identificación fallida en todos los DAGs: la estimación se ABORTA "
                     "(no se usan todas las variables como controles).")
        for w in warns:
            console.print(f"  [yellow]⚠ {w}[/]")
        return out
    out["has_identification"] = True
    out["adjustment_set"] = controls
    console.print(f"  Conjunto de ajuste (DoWhy, DAG 0): {controls or '∅ (vacío, válido)'}")

    if controls:
        if est_cfg.get("dml"):
            try:
                r = ce.estimate_dml(data, treatment, outcome, controls, est_cfg["dml"])
                all_results.append(r)
                console.print(f"  DML: θ̂={r.estimate:.4f} [{r.ci_lower:.4f}, {r.ci_upper:.4f}]")
            except Exception as e:
                warns.append(f"DML falló: {type(e).__name__}: {e}")
        if (est_cfg.get("causal_forest") or {}).get("enabled", False):
            try:
                r = ce.estimate_causal_forest(data, treatment, outcome, controls, est_cfg["causal_forest"])
                all_results.append(r)
                console.print(f"  Causal Forest: ATE={r.estimate:.4f}")
            except Exception as e:
                warns.append(f"Causal Forest falló: {type(e).__name__}: {e}")
        if (est_cfg.get("tmle") or {}).get("enabled", False):
            r = ce.estimate_tmle_r(data, treatment, outcome, controls, est_cfg.get("tmle", {}))
            if not np.isnan(r.estimate):
                all_results.append(r)
            else:
                warns.append("TMLE: R/rpy2 no disponible; omitido")
    r = ce.estimate_ols_adjusted(data, treatment, outcome, controls)
    all_results.append(r)
    console.print(f"  MCO ajustado: θ̂={r.estimate:.4f} [{r.ci_lower:.4f}, {r.ci_upper:.4f}]")

    tri = ce.triangulate(all_results, (est_cfg.get("triangulation") or {}).get("divergence_threshold", 0.5))
    for d in tri.diagnostics:
        console.print(f"  {d}")
    if (cfg.get("graph_uncertainty") or {}).get("report_effect_range", True) and len(compatible_dags) > 1:
        rng_ = ce.estimate_over_compatible_dags(data, treatment, outcome, compatible_dags,
                                                list(data.columns), est_cfg)
        out["graph_effect_range"] = rng_
        console.print(f"  Rango sobre DAGs: {rng_.get('conclusion', rng_.get('error', ''))}")
    for w in warns:
        console.print(f"  [yellow]⚠ {w}[/]")
    out["estimates"] = [{"estimator": x.estimator, "estimate": x.estimate,
                         "ci": [x.ci_lower, x.ci_upper]} for x in all_results]
    out["triangulation"] = {"agreement": tri.agreement, "max_divergence": tri.max_divergence,
                            "diagnostics": tri.diagnostics}
    return out


def stage_8_robustness(
    data: pd.DataFrame,
    estimation_results: dict,
    cfg: dict,
    has_discovery: bool = True,
) -> dict:
    """Etapa 8: E-value y nivel de evidencia con flags reales [Aud#11]."""
    from .robustness.refutation import assess_evidence_level, compute_e_value

    console.print("[bold blue]Etapa 8: Refutación y robustez[/]")
    rob_cfg = cfg.get("robustness", {}) or {}
    estimates = estimation_results.get("estimates", [])
    out: dict[str, Any] = {}
    if estimates and estimates[0].get("ci") and estimates[0]["ci"][0] is not None:
        out["e_value"] = compute_e_value(estimates[0]["estimate"], estimates[0]["ci"][0])
    refutations = estimation_results.get("refutations", [])
    level, msg = assess_evidence_level(
        has_discovery=has_discovery,
        has_identification=bool(estimation_results.get("has_identification")),
        has_estimation=bool(estimates),
        refutations_passed=sum(1 for r in refutations if r.get("passed")),
        total_refutations=len(refutations),
        triangulation_agrees=bool((estimation_results.get("triangulation") or {}).get("agreement")),
        external_validation=bool((rob_cfg.get("external_validation") or {}).get("enabled", False)),
    )
    console.print(Panel(msg, title=f"Nivel de evidencia: {level.label}"))
    out.update({"evidence_level": level.label, "assessment": msg})
    return out


# ─── CLI ──────────────────────────────────────────────────

def _utf8_streams() -> None:
    """IT8b-2: en Windows, con la salida redirigida, stdout/stderr usan cp1252 y los acentos del
    texto en español rompen la línea de comandos (p. ej. ``--help``). Se fuerzan a UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # flujo ya cerrado o no reconfigurable: se deja igual
                pass


_utf8_streams()


@click.group()
def main():
    """Pipeline de Causalidad Defendible."""
    pass


def _check_estimand(cfg: dict, data: pd.DataFrame) -> str | None:
    """Mensaje de error si el estimando no está en los datos (R26a)."""
    est = cfg.get("estimand", {}) or {}
    cols = list(map(str, data.columns))
    for key in ("treatment", "outcome"):
        v = est.get(key)
        if v is None or str(v) not in cols:
            return f"estimand.{key} '{v}' no está en las columnas: {cols}"
    return None


@main.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--stage", type=str, default=None, help="Ejecutar solo una etapa")
@click.option("--mode", type=click.Choice(["tabular", "timeseries"]), default="tabular")
def run(config_path: str, stage: str | None, mode: str):
    """Ejecuta el pipeline completo o una etapa específica."""
    cfg = load_config(config_path)
    unknown = validate_config(cfg)
    if unknown:
        console.print(f"[yellow]Claves de configuración sin efecto (ignoradas): {unknown}[/]")
    seed = cfg.get("project", {}).get("seed", 42)
    set_global_seed(seed)
    setup_logging(cfg.get("project", {}).get("log_level", "INFO"))

    console.print("[bold]Cargando datos...[/]")
    data = _load_data(cfg, mode)
    if data.empty:
        click.echo("No hay datos disponibles", err=True)
        sys.exit(2)
    err = _check_estimand(cfg, data)
    if err:
        click.echo(err, err=True)
        sys.exit(2)

    meta = RunMetadata(config_path=config_path, seed=seed)
    meta.compute_config_hash(cfg)
    meta.capture_versions()
    output_dir = resolve_output_dir(cfg)
    meta.save(output_dir)
    console.print(Panel(f"Config: {config_path}\nHash: {meta.config_hash}\nOutput: {output_dir}\n"
                        f"Seed: {seed}\nDatos: {data.shape[0]} obs × {data.shape[1]} variables",
                        title="Pipeline Causal", border_style="bold blue"))

    results: dict[str, Any] = {}
    if stage in (None, "estimand"):
        stage_1_estimand(cfg)
    if stage in (None, "prior"):
        stage_2_prior_knowledge(cfg)
    if stage in (None, "exploration") and (cfg.get("exploration") or {}).get("enabled", True):
        try:
            results["exploration"] = stage_3_exploration(data, cfg)
        except Exception as e:
            console.print(f"[yellow]XAI exploratorio falló: {type(e).__name__}: {e}[/]")
            results["exploration_error"] = f"{type(e).__name__}: {e}"
    discovery_result = None
    if stage in (None, "discovery", "graph_uncertainty", "estimation", "robustness"):
        discovery_result = stage_4_discovery(data, cfg, mode)
        discovery_result.to_csv(output_dir / "edges.csv")
        discovery_result.to_json(output_dir / "result.json")
    if discovery_result is not None and stage in (None, "graph_uncertainty", "estimation", "robustness"):
        gu = stage_5_graph_uncertainty(discovery_result, cfg)
        results["graph_uncertainty"] = {"n_dags": gu["n_dags"], "warnings": gu["warnings"]}
        if stage in (None, "estimation", "robustness"):
            est = stage_6_7_estimation(data, gu["compatible_dags"], cfg)
            results["estimation"] = est
            if stage in (None, "robustness"):
                results["robustness"] = stage_8_robustness(data, est, cfg)

    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)
    console.print(f"\n[bold green]Resultados guardados en: {output_dir}[/]")


@main.command("discover")
@click.argument("data_path", type=click.Path(exists=True))
@click.option("--mode", type=click.Choice(["auto", "tabular", "timeseries"]), default="auto")
@click.option("--out", "out_dir", type=click.Path(), required=True, help="Directorio de salida")
@click.option("--config", "config_path", type=click.Path(exists=True), default=None,
              help="YAML opcional (prior_knowledge, discovery.*)")
@click.option("--algorithms", type=str, default=None, help="Lista separada por comas")
@click.option("--n-bootstrap", type=int, default=None)
@click.option("--alpha", type=float, default=None)
@click.option("--tau-max", type=int, default=None)
@click.option("--transform", type=click.Choice(["none", "diff", "auto"]), default=None)
@click.option("--date-col", type=str, default=None, help="Columna de fechas → índice temporal")
@click.option("--seed", type=int, default=None)
def discover_cmd(data_path, mode, out_dir, config_path, algorithms, n_bootstrap, alpha, tau_max,
                 transform, date_col, seed):
    """Descubre el grafo de DATA.csv y escribe edges.csv y result.json en --out."""
    from . import api
    from .discovery.ensemble import discover_kwargs_from_config

    df = pd.read_csv(data_path)
    if date_col:
        df = df.set_index(pd.to_datetime(df.pop(date_col)))
    eff_mode = mode if mode != "auto" else (
        "timeseries" if isinstance(df.index, (pd.DatetimeIndex, pd.PeriodIndex)) else "tabular")
    cfg = load_config(config_path) if config_path else {}
    kw = discover_kwargs_from_config(cfg, eff_mode)
    for k, v in {"algorithms": algorithms.split(",") if algorithms else None,
                 "n_bootstrap": n_bootstrap, "alpha": alpha, "tau_max": tau_max,
                 "transform": transform, "seed": seed}.items():
        if v is not None:
            kw[k] = v
    try:
        res = api.discover(df, **kw)
    except (ValueError, api.DiscoveryError) as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "edges.csv")
    res.to_json(out / "result.json")
    click.echo(f"{int(res.edges['in_consensus'].sum())} aristas en consenso; "
               f"escrito {out / 'edges.csv'} y {out / 'result.json'}")
    for w in res.warnings:
        click.echo(f"aviso: {w}")
    for a, m in res.failures.items():
        click.echo(f"{a}: {m}")


@main.command("hypotheses")
@click.argument("data_path", type=click.Path(exists=True))
@click.option("--mode", type=click.Choice(["auto", "tabular", "timeseries"]), default="auto")
@click.option("--env", "env_col", type=str, default=None, help="Columna categórica de entornos")
@click.option("--confirm-frac", type=float, default=0.5)
@click.option("--confirm-method", type=click.Choice(["parcorr", "dml"]), default="parcorr")
@click.option("--out", "out_dir", type=click.Path(), required=True)
@click.option("--config", "config_path", type=click.Path(exists=True), default=None)
@click.option("--n-bootstrap", type=int, default=None)
@click.option("--n-placebo", type=int, default=99)
@click.option("--date-col", type=str, default=None)
@click.option("--seed", type=int, default=0)
def hypotheses_cmd(data_path, mode, env_col, confirm_frac, confirm_method, out_dir, config_path,
                   n_bootstrap, n_placebo, date_col, seed):
    """Hipótesis con ejes A/B/C y clase 1–5.

    Escribe hypotheses.csv (todas), hypotheses_causales.csv (clases 1 y 3), factores_comunes.csv
    (una fila por factor), asociaciones.csv (clase 4), plan.json (qué medir después),
    self_loops.csv y result.json (con el mapa de identificabilidad)."""
    from .discovery.ensemble import discover_kwargs_from_config
    from .hypotheses import generate_hypotheses

    df = pd.read_csv(data_path)
    if date_col:
        df = df.set_index(pd.to_datetime(df.pop(date_col)))
    eff_mode = mode if mode != "auto" else (
        "timeseries" if isinstance(df.index, (pd.DatetimeIndex, pd.PeriodIndex)) else "tabular")
    kw = discover_kwargs_from_config(load_config(config_path) if config_path else {}, eff_mode)
    kw.pop("mode", None)
    kw.pop("seed", None)
    if n_bootstrap is not None:
        kw["n_bootstrap"] = n_bootstrap
    try:
        res = generate_hypotheses(df, mode=eff_mode, environments=env_col or "auto",
                                  confirm_frac=confirm_frac, confirm_method=confirm_method,
                                  n_placebo=n_placebo, seed=seed, **kw)
    except (ValueError, KeyError) as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)
    res.write_outputs(Path(out_dir))
    click.echo(res.summary())
    for w in res.warnings:
        click.echo(f"aviso: {w}")


@main.command("analizar")
@click.argument("data_path", type=click.Path(exists=True), required=False)
@click.option("--out", "out_dir", type=click.Path(), default=None,
              help="Carpeta de salida (por defecto <archivo>_resultados)")
@click.option("--hoja", type=str, default=None, help="Hoja de Excel (por defecto la primera)")
@click.option("--tiempo", "col_tiempo", type=str, default=None,
              help="Columna de tiempo (por defecto se detecta sola)")
@click.option("--entornos", type=str, default=None, help="Columna categórica de entornos")
@click.option("--sql", "consulta", type=str, default=None,
              help="Consulta SQL o nombre de tabla (con una base .db o con --conexion / CAUSAL_DB_URL)")
@click.option("--conexion", type=str, default=None,
              help="URL de SQLAlchemy; mejor defina CAUSAL_DB_URL para no dejar la contraseña en el historial")
@click.option("--seed", type=int, default=0)
def analizar_cmd(data_path, out_dir, hoja, col_tiempo, entornos, consulta, conexion, seed):
    """Analiza datos con solo su fuente: un archivo (CSV, Excel, parquet o SQLite) o una consulta
    SQL. Variables en la primera fila y, si son series, una columna de años o fechas. Escribe
    reporte.md y las tablas de hipótesis."""
    from .simple import analizar
    try:
        analizar(data_path, out=out_dir, hoja=hoja, col_tiempo=col_tiempo, entornos=entornos,
                 seed=seed, consulta=consulta, conexion=conexion)
    except (ValueError, KeyError, ImportError) as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)
    from pathlib import Path as _P
    if out_dir:
        out = _P(out_dir)
    elif data_path:
        out = _P(data_path).with_name(_P(data_path).stem + "_resultados")
    else:
        out = _P("resultados_causal")
    click.echo((out / "reporte.md").read_text(encoding="utf-8"))
    click.echo(f"Resultados en: {out}")


@main.command()
@click.option("--level", type=click.Choice(["A", "B", "H", "H2", "all"]), default="A")
@click.option("--out", "out_dir", type=click.Path(), required=True)
@click.option("--seeds", type=int, default=None, help="Número de semillas (por defecto, el del caso)")
@click.option("--cases", type=str, default=None, help="Casos separados por coma (p. ej. A1,A13)")
@click.option("--strict", is_flag=True, help="Código ≠ 0 si algún caso P0 queda en FAIL o ERROR")
@click.option("--save-snapshot", is_flag=True, help="Guarda métricas principales como snapshot")
def bench(level, out_dir, seeds, cases, strict, save_snapshot):
    """Banco de validación (A sintético, B datasets embebidos, H escalera deprecada, H2 clases)."""
    from .benchmarks.report import run_bench

    code = run_bench(level=level, out_dir=Path(out_dir), seeds=seeds,
                     cases=cases.split(",") if cases else None, strict=strict,
                     save_snapshot=save_snapshot)
    sys.exit(code)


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
    """Carga datos según la configuración (FRED-MD o datos simulados)."""
    fred_cfg = cfg.get("real_data", {}).get("fred_md", {}) or {}
    if fred_cfg.get("enabled", False):
        try:
            from .data.fred_md import prepare_fred_md
            return prepare_fred_md(cfg)
        except Exception as e:
            console.print(f"[yellow]FRED-MD no disponible: {e}[/]")

    console.print("[yellow]Usando datos simulados[/]")
    from .simulation.dgp import generate_static_dgp, generate_timeseries_dgp

    sd = (cfg.get("simulation") or {}).get("data") or {}
    seed = (cfg.get("project") or {}).get("seed", 42)
    if mode == "timeseries":
        return generate_timeseries_dgp(n_timepoints=sd.get("n_timepoints", 500),
                                       n_variables=sd.get("n_variables", 5), seed=seed).data
    return generate_static_dgp(n=sd.get("n", 1000), p=sd.get("p", 10),
                               noise=sd.get("noise", "gaussian"), seed=seed).data


if __name__ == "__main__":
    main()

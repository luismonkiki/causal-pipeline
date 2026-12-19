"""
Etapa 6–7: Identificación y estimación causal con triangulación.

Integra DoWhy (identificación + refutación), DoubleML, EconML/Causal Forest
y prepara la interfaz para TMLE (R). Triangula estimadores sobre el
mismo estimando para diagnosticar, no para promediar.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

logger = logging.getLogger("causal_pipeline.estimation")


@dataclass
class EstimationResult:
    """Resultado de un estimador causal."""
    estimator: str
    estimate: float
    std_error: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    p_value: float | None = None
    cate: NDArray | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class TriangulationResult:
    """Resultado de triangulación entre estimadores."""
    individual: list[EstimationResult]
    agreement: bool           # ¿los estimadores concuerdan?
    max_divergence: float     # máxima diferencia estandarizada
    diagnostics: list[str]


# ─── DoWhy: Identificación ───────────────────────────────

def identify_with_dowhy(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    graph: NDArray | None = None,
    common_causes: list[str] | None = None,
    instruments: list[str] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Usa DoWhy para identificación formal del estimando.

    Separa identificación de estimación: DoWhy determina
    el adjustment set y la estrategia antes de estimar.
    """
    import dowhy

    variable_names = list(data.columns)

    # Construir modelo causal
    if graph is not None:
        # CausalGraph (convención canónica) o matriz heredada (adj[i,j] ⇒ j→i)
        dot_str = _graph_to_dot(graph) if hasattr(graph, "is_dag") else \
            _adj_matrix_to_dot(graph, variable_names)
        model = dowhy.CausalModel(
            data=data,
            treatment=treatment,
            outcome=outcome,
            graph=dot_str,
        )
    elif common_causes is not None:
        model = dowhy.CausalModel(
            data=data,
            treatment=treatment,
            outcome=outcome,
            common_causes=common_causes,
            instruments=instruments,
        )
    else:
        raise ValueError("Necesitas graph o common_causes para identificar")

    # Identificar
    identified = model.identify_effect(proceed_when_unidentifiable=True)

    logger.info(f"Estrategia de identificación: {identified.get_backdoor_variables()}")

    return {
        "model": model,
        "identified_estimand": identified,
        "backdoor_vars": identified.get_backdoor_variables(),
        "iv_vars": identified.get_instrumental_variables() if instruments else [],
    }


def _graph_to_dot(graph) -> str:
    """CausalGraph (DAG en lag 0) → DOT para DoWhy; ValueError si no es DAG."""
    if not graph.is_dag():
        raise ValueError("DoWhy necesita un DAG; enumere la clase de equivalencia primero (R8)")
    lines = ["digraph {"]
    lines += [f'  "{n}";' for n in graph.nodes]
    lines += [f'  "{e.source}" -> "{e.target}";' for e in graph.edges() if e.lag == 0]
    lines.append("}")
    return "\n".join(lines)


def estimate_ols_adjusted(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    controls: list[str],
) -> EstimationResult:
    """MCO de Y sobre T (+ controles) con errores HC1. Válido con conjunto de ajuste vacío."""
    import statsmodels.api as sm

    Xd = sm.add_constant(data[[treatment] + list(controls)].astype(float))
    fit = sm.OLS(data[outcome].astype(float), Xd).fit(cov_type="HC1")
    ci = fit.conf_int().loc[treatment]
    return EstimationResult(
        estimator="OLS-ajuste",
        estimate=float(fit.params[treatment]),
        std_error=float(fit.bse[treatment]),
        ci_lower=float(ci.iloc[0]),
        ci_upper=float(ci.iloc[1]),
        p_value=float(fit.pvalues[treatment]),
        metadata={"controls": list(controls)},
    )


def _adj_matrix_to_dot(adj: NDArray, names: list[str]) -> str:
    """Convierte matriz de adyacencia a formato DOT para DoWhy."""
    lines = ["digraph {"]
    p = adj.shape[0]
    for i in range(p):
        for j in range(p):
            if abs(adj[i, j]) > 1e-10:
                lines.append(f'  "{names[j]}" -> "{names[i]}";')
    lines.append("}")
    return "\n".join(lines)


# ─── DML via DoubleML ────────────────────────────────────

def estimate_dml(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    controls: list[str],
    cfg: dict[str, Any],
) -> EstimationResult:
    """
    Double Machine Learning via DoubleML.

    Usa Neyman orthogonality + cross-fitting para combinar
    ML flexible con inferencia sobre el parámetro causal.
    """
    import doubleml as dml
    from sklearn.ensemble import (
        RandomForestRegressor,
        GradientBoostingRegressor,
    )
    from sklearn.linear_model import ElasticNet

    n_folds = cfg.get("n_folds", 5)
    n_rep = cfg.get("n_rep", 10)
    model_class = cfg.get("model_class", "PLR")

    # Preparar datos DoubleML
    dml_data = dml.DoubleMLData(
        data,
        y_col=outcome,
        d_cols=treatment,
        x_cols=controls,
    )

    # Configurar learners
    learner_map = {
        "elastic_net": ElasticNet(alpha=0.1, l1_ratio=0.5),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
        ),
    }

    learner_names = cfg.get("learners", {})
    ml_l_name = learner_names.get("ml_l", ["random_forest"])[0]
    ml_m_name = learner_names.get("ml_m", ["random_forest"])[0]

    ml_l = learner_map.get(ml_l_name, RandomForestRegressor(n_estimators=200))
    ml_m = learner_map.get(ml_m_name, RandomForestRegressor(n_estimators=200))

    logger.info(
        f"Estimando DML ({model_class}): "
        f"ml_l={ml_l_name}, ml_m={ml_m_name}, "
        f"folds={n_folds}, rep={n_rep}"
    )

    # IT8b-8: DoubleML parte las muestras con el estado global de np.random; sin semilla
    # explícita el resultado dependía de lo que se consumió antes (y de PYTHONHASHSEED).
    np.random.seed(int(cfg.get("seed", 0)))
    # Crear modelo DML
    if model_class == "PLR":
        dml_model = dml.DoubleMLPLR(
            dml_data, ml_l=ml_l, ml_m=ml_m,
            n_folds=n_folds, n_rep=n_rep,
        )
    elif model_class == "IRM":
        dml_model = dml.DoubleMLIRM(
            dml_data, ml_g=ml_l, ml_m=ml_m,
            n_folds=n_folds, n_rep=n_rep,
        )
    else:
        dml_model = dml.DoubleMLPLR(
            dml_data, ml_l=ml_l, ml_m=ml_m,
            n_folds=n_folds, n_rep=n_rep,
        )

    dml_model.fit()
    summary = dml_model.summary

    estimate = float(dml_model.coef[0])
    se = float(dml_model.se[0])
    ci = dml_model.confint(level=0.95)

    logger.info(f"  DML ATE: {estimate:.4f} (SE={se:.4f})")

    return EstimationResult(
        estimator=f"DML-{model_class}",
        estimate=estimate,
        std_error=se,
        ci_lower=float(ci.iloc[0, 0]),
        ci_upper=float(ci.iloc[0, 1]),
        p_value=float(dml_model.pval[0]),
        metadata={
            "model_class": model_class,
            "n_folds": n_folds,
            "n_rep": n_rep,
            "controls": controls,
        },
    )


# ─── Causal Forest via EconML ────────────────────────────

def estimate_causal_forest(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    controls: list[str],
    cfg: dict[str, Any],
) -> EstimationResult:
    """
    Causal Forest via EconML para ATE y CATE.

    El objetivo: ¿para qué individuos/regiones/estados
    el efecto es diferente?
    """
    from econml.dml import CausalForestDML
    from sklearn.ensemble import GradientBoostingRegressor

    n_trees = cfg.get("n_trees", 2000)

    X = data[controls].values
    T = data[treatment].values.reshape(-1, 1)
    Y = data[outcome].values

    logger.info(f"Estimando Causal Forest (n_trees={n_trees})")

    cf = CausalForestDML(
        model_y=GradientBoostingRegressor(n_estimators=200, max_depth=5),
        model_t=GradientBoostingRegressor(n_estimators=200, max_depth=5),
        n_estimators=n_trees,
        random_state=42,
    )
    cf.fit(Y, T, X=X)

    # ATE
    ate = cf.ate(X)
    ate_ci = cf.ate_interval(X, alpha=0.05)

    # CATE
    cate = cf.effect(X).flatten()

    logger.info(f"  Causal Forest ATE: {ate:.4f} [{ate_ci[0]:.4f}, {ate_ci[1]:.4f}]")

    return EstimationResult(
        estimator="CausalForest",
        estimate=float(ate),
        std_error=None,
        ci_lower=float(ate_ci[0]),
        ci_upper=float(ate_ci[1]),
        cate=cate,
        metadata={
            "n_trees": n_trees,
            "cate_mean": float(np.mean(cate)),
            "cate_std": float(np.std(cate)),
            "cate_q25": float(np.percentile(cate, 25)),
            "cate_q75": float(np.percentile(cate, 75)),
        },
    )


# ─── TMLE (interfaz para R) ──────────────────────────────

def estimate_tmle_r(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    controls: list[str],
    cfg: dict[str, Any],
) -> EstimationResult:
    """
    TMLE via tmle3/sl3 en R (requiere rpy2).

    Si R no está disponible, retorna un placeholder con instrucciones.
    """
    try:
        import rpy2.robjects as ro
        from rpy2.robjects import pandas2ri
        from rpy2.robjects.packages import importr

        pandas2ri.activate()

        # Pasar datos a R
        r_data = pandas2ri.py2rpy(data)
        ro.globalenv["df"] = r_data

        # Script R para TMLE
        r_script = f"""
        library(tmle3)
        library(sl3)

        node_list <- list(
            W = c({', '.join(f'"{c}"' for c in controls)}),
            A = "{treatment}",
            Y = "{outcome}"
        )

        # Super Learner
        lrnr_stack <- make_learner(Stack,
            make_learner(Lrnr_glmnet),
            make_learner(Lrnr_ranger),
            make_learner(Lrnr_xgboost)
        )

        # TMLE spec
        tmle_spec <- tmle_ATE(
            treatment_level = 1,
            control_level = 0
        )

        tmle_fit <- tmle3(tmle_spec, df, node_list, lrnr_stack)
        summary(tmle_fit)
        """

        result = ro.r(r_script)
        # Parsear resultado... (simplificado)
        estimate = float(result.rx2("estimates")[0])
        se = float(result.rx2("se")[0])
        ci = result.rx2("confint")

        return EstimationResult(
            estimator="TMLE",
            estimate=estimate,
            std_error=se,
            ci_lower=float(ci[0]),
            ci_upper=float(ci[1]),
            metadata={"via": "rpy2/tmle3"},
        )

    except ImportError:
        logger.warning(
            "rpy2 no disponible. Para TMLE, instala R + tmle3 + sl3. "
            "Ver: https://tlverse.org/tlverse-handbook/tmle3.html"
        )
        return EstimationResult(
            estimator="TMLE",
            estimate=float("nan"),
            metadata={
                "error": "rpy2 no disponible",
                "instrucciones": (
                    "Instalar R, luego: "
                    "install.packages('remotes'); "
                    "remotes::install_github('tlverse/tmle3'); "
                    "remotes::install_github('tlverse/sl3')"
                ),
            },
        )


# ─── Triangulación ───────────────────────────────────────

def triangulate(
    results: list[EstimationResult],
    divergence_threshold: float = 0.5,
) -> TriangulationResult:
    """
    Compara estimadores sobre el mismo estimando.

    No para votar → para diagnosticar.
    Gran divergencia = alarma de overlap, nuisance fits, o especificación.
    """
    valid = [r for r in results if not np.isnan(r.estimate)]

    if len(valid) < 2:
        return TriangulationResult(
            individual=results,
            agreement=True,
            max_divergence=0.0,
            diagnostics=["Menos de 2 estimadores válidos, no se puede triangular"],
        )

    estimates = np.array([r.estimate for r in valid])
    ses = np.array([
        r.std_error if r.std_error is not None else abs(r.estimate) * 0.1
        for r in valid
    ])

    # Divergencia máxima estandarizada
    max_div = 0.0
    diagnostics = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            pooled_se = np.sqrt(ses[i]**2 + ses[j]**2)
            if pooled_se > 0:
                div = abs(estimates[i] - estimates[j]) / pooled_se
            else:
                div = abs(estimates[i] - estimates[j])
            max_div = max(max_div, div)

            if div > divergence_threshold:
                diagnostics.append(
                    f"DIVERGENCIA: {valid[i].estimator} ({estimates[i]:.4f}) vs "
                    f"{valid[j].estimator} ({estimates[j]:.4f}), "
                    f"z={div:.2f}. Investigar overlap, nuisance fits o especificación."
                )

    agreement = max_div <= divergence_threshold

    if agreement:
        diagnostics.append(
            f"Estimadores concuerdan (max divergencia z={max_div:.2f}). "
            f"Rango: [{min(estimates):.4f}, {max(estimates):.4f}]"
        )

    # Signos
    signs = np.sign(estimates)
    if len(set(signs)) > 1:
        diagnostics.append(
            "ALERTA: Los estimadores NO concuerdan en el SIGNO del efecto. "
            "No promediar — investigar la fuente de la discrepancia."
        )
        agreement = False

    return TriangulationResult(
        individual=results,
        agreement=agreement,
        max_divergence=float(max_div),
        diagnostics=diagnostics,
    )


# ─── Estimación con propagación de incertidumbre del grafo ─

def estimate_over_compatible_dags(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    compatible_dags: list,
    variable_names: list[str],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Estima el efecto causal sobre múltiples DAGs compatibles.

    Componente más original del pipeline:
    No elegir un DAG arbitrario → propagar la incertidumbre.
    """
    all_estimates = []
    all_adjustment_sets = []
    errors: list[str] = []
    failed = 0

    for dag_idx, dag in enumerate(compatible_dags):
        try:
            # Identificar adjustment set para este DAG
            id_result = identify_with_dowhy(
                data, treatment, outcome,
                graph=dag,
            )

            backdoor_vars = id_result.get("backdoor_vars", []) or []
            # El conjunto de ajuste VACÍO es válido (p. ej. T sin padres) [Aud#7]
            # sorted: dowhy devuelve el conjunto en un orden que depende de PYTHONHASHSEED
            controls = sorted(v for v in backdoor_vars if v in data.columns)
            all_adjustment_sets.append(sorted(controls))

            if controls:
                result = estimate_dml(data, treatment, outcome, controls, cfg.get("dml", {}))
            else:
                result = estimate_ols_adjusted(data, treatment, outcome, [])
            all_estimates.append(result.estimate)

        except Exception as e:
            logger.warning(f"DAG {dag_idx} falló: {type(e).__name__}: {e}")
            errors.append(f"DAG {dag_idx}: {type(e).__name__}: {e}")
            failed += 1

    if not all_estimates:
        return {
            "error": "Ningún DAG compatible produjo una estimación",
            "n_dags_tried": len(compatible_dags),
            "n_failed": failed,
            "errors": errors,
        }

    estimates = np.array(all_estimates)

    summary = {
        "n_dags_evaluated": len(all_estimates),
        "n_dags_failed": failed,
        "effect_min": float(np.min(estimates)),
        "effect_max": float(np.max(estimates)),
        "effect_mean": float(np.mean(estimates)),
        "effect_std": float(np.std(estimates)),
        "all_same_sign": bool(len(set(np.sign(estimates))) == 1),
        "unique_adjustment_sets": len(set(map(tuple, all_adjustment_sets))),
        "adjustment_sets": sorted(set(map(tuple, all_adjustment_sets))),
        "errors": errors,
    }

    if summary["all_same_sign"]:
        summary["conclusion"] = (
            f"Efecto robusto a incertidumbre del grafo: "
            f"[{summary['effect_min']:.4f}, {summary['effect_max']:.4f}]"
        )
    else:
        summary["conclusion"] = (
            "La dirección del efecto DEPENDE de orientaciones causales "
            "no identificadas por los datos. Se requiere información adicional."
        )

    logger.info(f"Estimación sobre {len(all_estimates)} DAGs: {summary['conclusion']}")
    return summary

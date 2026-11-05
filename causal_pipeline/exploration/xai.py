"""
Etapa 3: XAI como exploración, no como juez causal.

Entrena modelos ML y calcula SHAP/ALE para descubrir
patrones predictivos. Los resultados son hipótesis a
validar, NO conclusiones causales.

Advertencia central: SHAP importance ≠ causa.
Un predictor excelente puede ser mediador, collider o
descendiente del tratamiento.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("causal_pipeline.exploration")


@dataclass
class XAIResult:
    """Resultado de la exploración XAI."""
    model_name: str
    predictive_score: float       # R² o similar
    feature_importances: dict[str, float]
    shap_values: np.ndarray | None = None
    shap_interaction: np.ndarray | None = None
    nonlinearities_detected: list[str] = field(default_factory=list)
    interactions_detected: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def train_exploratory_models(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    cfg: dict[str, Any],
) -> list[XAIResult]:
    """
    Entrena modelos ML exploratorios y calcula SHAP.

    Parameters
    ----------
    data : DataFrame con todas las variables observables
    outcome : nombre de la variable outcome
    treatment : nombre de la variable tratamiento
    cfg : sección 'exploration' de la configuración
    """
    from sklearn.model_selection import cross_val_score
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import ElasticNet
    import xgboost as xgb

    features = [c for c in data.columns if c != outcome]
    X = data[features].values
    y = data[outcome].values

    models_cfg = cfg.get("models", ["xgboost", "random_forest", "elastic_net"])
    xai_methods = cfg.get("xai_methods", ["shap"])
    n_top = cfg.get("n_top_features", 30)

    model_map = {
        "xgboost": xgb.XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, verbosity=0,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42,
        ),
        "elastic_net": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
    }

    results = []

    for model_name in models_cfg:
        if model_name not in model_map:
            logger.warning(f"Modelo '{model_name}' no disponible, saltando")
            continue

        logger.info(f"Entrenando {model_name}...")
        model = model_map[model_name]

        # Cross-validation score
        cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
        r2 = float(np.mean(cv_scores))
        logger.info(f"  R² (CV=5): {r2:.4f}")

        # Entrenar en todos los datos para SHAP
        model.fit(X, y)

        # Feature importances nativas
        if hasattr(model, "feature_importances_"):
            imp = dict(zip(features, model.feature_importances_))
        elif hasattr(model, "coef_"):
            imp = dict(zip(features, np.abs(model.coef_)))
        else:
            imp = {}

        # SHAP
        shap_vals = None
        shap_inter = None
        nonlinearities = []
        interactions = []
        warnings_list = []

        if "shap" in xai_methods:
            try:
                import shap

                if model_name in ("xgboost", "random_forest", "gradient_boosting"):
                    explainer = shap.TreeExplainer(model)
                else:
                    # Muestrear para modelos lineales (más rápido)
                    background = shap.sample(pd.DataFrame(X, columns=features), 100)
                    explainer = shap.Explainer(model.predict, background)

                shap_vals = explainer.shap_values(X)

                # Importancia SHAP global
                shap_imp = np.abs(shap_vals).mean(axis=0)
                imp = dict(zip(features, shap_imp))

                # Detectar no linealidades: correlación no lineal entre feature y SHAP
                for idx, feat in enumerate(features):
                    if feat == treatment:
                        continue
                    corr_linear = abs(np.corrcoef(X[:, idx], shap_vals[:, idx])[0, 1])
                    if corr_linear < 0.7 and shap_imp[idx] > np.median(shap_imp):
                        nonlinearities.append(feat)

                # Detectar interacciones (top pares)
                if hasattr(explainer, "shap_interaction_values"):
                    try:
                        shap_inter = explainer.shap_interaction_values(X[:200])
                        inter_strength = np.abs(shap_inter).mean(axis=0)
                        for i in range(len(features)):
                            for j in range(i + 1, len(features)):
                                if inter_strength[i, j] > np.percentile(inter_strength, 90):
                                    interactions.append((features[i], features[j]))
                    except Exception:
                        pass

                logger.info(f"  SHAP calculado. No-linealidades: {len(nonlinearities)}")

            except Exception as e:
                logger.warning(f"  SHAP falló para {model_name}: {e}")
                warnings_list.append(f"SHAP falló: {e}")

        # ── ADVERTENCIA CENTRAL ──
        # Verificar si treatment aparece como top feature (señal, no causa)
        sorted_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)
        top_features = [f for f, _ in sorted_imp[:n_top]]

        if treatment in top_features[:5]:
            warnings_list.append(
                f"'{treatment}' aparece en top-5 predictores de '{outcome}'. "
                f"Esto NO implica causalidad — puede ser correlación, "
                f"mediación inversa, o confusión compartida."
            )

        # Soft prior: no eliminar variables teóricas
        if cfg.get("shap_as_soft_prior", True):
            warnings_list.append(
                "SHAP se usa como prior BLANDO. Variables con baja importancia "
                "predictiva NO se eliminan si la teoría indica que son confounders."
            )

        results.append(XAIResult(
            model_name=model_name,
            predictive_score=r2,
            feature_importances=dict(sorted_imp),
            shap_values=shap_vals,
            shap_interaction=shap_inter,
            nonlinearities_detected=nonlinearities,
            interactions_detected=interactions,
            warnings=warnings_list,
        ))

    return results


def summarize_xai_exploration(results: list[XAIResult]) -> dict[str, Any]:
    """
    Resume los hallazgos XAI en un diccionario para pasar a Causal Discovery.

    Output: variables candidatas, no linealidades, interacciones,
    todo etiquetado como HIPÓTESIS a validar causalmente.
    """
    all_features = set()
    all_nonlinear = set()
    all_interactions = set()

    for r in results:
        for feat in list(r.feature_importances.keys())[:30]:
            all_features.add(feat)
        all_nonlinear.update(r.nonlinearities_detected)
        for pair in r.interactions_detected:
            all_interactions.add(pair)

    return {
        "candidate_variables": sorted(all_features),
        "hypothesized_nonlinearities": sorted(all_nonlinear),
        "hypothesized_interactions": sorted(all_interactions),
        "n_models": len(results),
        "best_r2": max(r.predictive_score for r in results),
        "status": "EXPLORATORY — estas son hipótesis, no conclusiones causales",
    }

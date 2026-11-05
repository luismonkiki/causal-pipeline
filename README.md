# Causal Pipeline

Pipeline reproducible de **causalidad defendible** para economía y series temporales: combina XAI exploratorio, *causal discovery* en ensemble, propagación de la incertidumbre del grafo, estimación causal con triangulación (DML, Causal Forest, TMLE) y pruebas de refutación.

La idea central: no confiar en un solo grafo ni en un solo estimador. El efecto se estima sobre **todos los DAGs compatibles** con lo que los datos pueden identificar, y se reporta un rango junto con un nivel de evidencia.

## Etapas

| # | Etapa | Módulo | Qué hace |
|---|-------|--------|----------|
| 1 | Estimando | `cli.py` | Define tratamiento, outcome, horizonte y target (ATE/ATT/CATE/IRF) |
| 2 | Conocimiento previo | `cli.py` | Aristas prohibidas/requeridas y orden temporal por niveles |
| 3 | Exploración XAI | `exploration/xai.py` | XGBoost, Random Forest, Elastic Net + SHAP/ALE como *prior* suave |
| 4 | Causal discovery | `discovery/ensemble.py` | PC, FCI, GES, LiNGAM (tabular); PCMCI+, VAR-LiNGAM (series) |
| 5 | Incertidumbre del grafo | `discovery/ensemble.py` | Enumera DAGs compatibles con el CPDAG/PAG |
| 6–7 | Identificación y estimación | `estimation/causal_estimators.py` | DoWhy (backdoor), DoubleML, Causal Forest (EconML), TMLE vía R, triangulación |
| 8 | Robustez | `robustness/refutation.py` | E-values, refutaciones y nivel de evidencia |

Además, `simulation/` incluye procesos generadores de datos (DGP) con efecto verdadero conocido para validar el pipeline: alta dimensión estática, *bad controls* (mediadores y colliders), series temporales con no estacionariedad y panel con adopción escalonada.

## Estructura

```
.
├── causal_pipeline/
│   ├── cli.py                 # CLI y orquestador de las 8 etapas
│   ├── config.py              # Carga de config, semillas, logging, metadata de ejecución
│   ├── data/fred_md.py        # Descarga y transformación de FRED-MD
│   ├── exploration/xai.py
│   ├── discovery/ensemble.py
│   ├── estimation/causal_estimators.py
│   ├── robustness/refutation.py
│   └── simulation/
│       ├── dgp.py             # Generadores de datos sintéticos
│       └── metrics.py         # SHD, F1 de esqueleto/orientación, etc.
├── configs/default.yaml       # Configuración completa del experimento
├── scripts/
├── correr.ipynb               # Notebook de ejecución
└── pyproject.toml
```

## Instalación

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e .
# Herramientas de desarrollo (pytest, ruff)
pip install -e ".[dev]"
```

**TMLE (opcional):** requiere R con `tmle3` y `sl3`, además de `rpy2`. Si no están disponibles, el pipeline omite TMLE y continúa con los demás estimadores.

## Uso

```bash
# Pipeline completo (datos tabulares)
causal-pipeline run configs/default.yaml

# Modo series temporales
causal-pipeline run configs/default.yaml --mode timeseries

# Una sola etapa
causal-pipeline run configs/default.yaml --stage discovery

# Simulaciones con DGP conocido
causal-pipeline simulate configs/default.yaml
causal-pipeline simulate configs/default.yaml --scenario bad_controls
```

Etapas válidas para `--stage`: `estimand`, `prior`, `exploration`, `discovery`, `graph_uncertainty`, `estimation`, `robustness`.

Escenarios válidos para `--scenario`: `bad_controls`, `timeseries`.

## Datos

Por defecto el pipeline intenta descargar **FRED-MD** (base macro mensual de la Fed de St. Louis) y aplica las transformaciones de estacionariedad de McCracken & Ng. Tratamiento: `FEDFUNDS`; outcome: `PAYEMS`. Si la descarga falla, usa datos simulados.

## Configuración

Todo el experimento se controla desde `configs/default.yaml`: estimando, restricciones causales, algoritmos de discovery y sus hiperparámetros, estimadores, umbral de divergencia para la triangulación, pruebas de robustez y escenarios de simulación. Cada ejecución guarda un hash de la configuración, la semilla y las versiones de las librerías en el directorio de resultados (`results/` por defecto).

## Reproducibilidad

- Semilla global fija (`project.seed`)
- Hash de la configuración por ejecución
- Registro de versiones de dependencias
- Cross-fitting repetido en DML (`n_rep`)

## Autor

Luis David Sandoval Gamiño — Facultad de Economía y Relaciones Internacionales, UABC

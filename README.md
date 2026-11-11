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

Requiere Python 3.10–3.12.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e . -c constraints.txt
# Desarrollo y banco de validación (pytest, gadjid, CausalDisco, pgmpy<1.3)
pip install -e ".[dev,bench]" -c constraints.txt
# Opcionales: XAI (xgboost, shap) y datos (polars, pyarrow)
pip install -e ".[xai,data]"
```

**TMLE (opcional):** requiere R con `tmle3` y `sl3`, además de `rpy2`. Si no están disponibles, el pipeline omite TMLE y continúa con los demás estimadores.

## Uso rápido

### Descubrimiento desde Python

```python
import pandas as pd
from causal_pipeline import discover, evaluate, PriorKnowledge

df = pd.read_csv("datos.csv")                       # columnas numéricas
res = discover(df, n_bootstrap=50, seed=0)           # tabular: PC, BOSS, GES, DirectLiNGAM
res.edges.head()                                     # tabla de aristas (esquema abajo)
res.consensus                                        # CausalGraph con las aristas en consenso
res.warnings, res.failures                           # avisos y algoritmos omitidos/fallidos
res.to_csv("edges.csv"); res.to_json("result.json")

# Series de tiempo (índice DatetimeIndex/PeriodIndex ⇒ modo automático): PCMCI+ y VARLiNGAM
res_ts = discover(df_ts, mode="timeseries", transform="auto", tau_max=3)

# Conocimiento previo: (a, b) significa a-->b
prior = PriorKnowledge(forbidden=[("empleo", "tasa")], tiers=[["tasa"], ["credito"], ["pib"]])
res = discover(df, prior=prior)

# Evaluación contra una verdad conocida (CausalGraph)
evaluate(res, verdad)   # skeleton_f1, orient_f1, shd, auprc_*, parent_aid, …
```

**Importante:** `adjacency_freq` es **estabilidad bajo remuestreo** (submuestreo sin
reemplazo en tabular; Bagged-PCMCI+ por bloques y bootstrap de residuos de VARLiNGAM en
series), no una probabilidad de que la relación sea causal.

### Esquema de `DiscoveryResult.edges` (versión 1.0)

Convención: arista `i → j` ⇔ `source = i`, `target = j`; `(i, j, lag)` = x_i(t−lag) → x_j(t).

| Columna | Significado |
|---|---|
| `source`, `target`, `lag` | arista canónica (tipos simétricos con `source` = menor índice de columna) |
| `edge_type` | `-->`, `---`, `<->`, `o->`, `o-o`, `x-x` (marca de consenso; con lag>0 siempre `-->`) |
| `adjacency_freq` | estabilidad: media por algoritmo de la fracción de remuestreos con el par adyacente |
| `dir_freq`, `rev_freq`, `nondir_freq`, `bidir_freq` | entre corridas con adyacencia: fracción `source-->target`, `target-->source`, no direccional, `<->` |
| `directed_stability` | `adjacency_freq · dir_freq` |
| `freq_<ALG>` | estabilidad por algoritmo |
| `n_algorithms`, `algo_support`, `families_run`, `families_support`, `algorithms` | apoyo por algoritmo y familia (umbral 0.5) |
| `strength`, `strength_method` | coeficiente MCO estandarizado (`ols_std`) o correlación parcial (`partial_corr`) |
| `p_value` | p-valor nativo de PCMCI+ (NaN si no aplica) |
| `in_consensus` | `adjacency_freq ≥ min_stability` y compatible con el prior, o requerida |
| `prior_status` | `""`, `required`, `forbidden`, `tier_violation` |
| `flags` | `deterministic`, `unit_root_source`, `oriented_by_prior` |
| `llm_prior`, `novelty` | hook para puntuadores externos (`edge_scorers`); NaN por defecto |

### CLI

```bash
# Descubrimiento sobre un CSV (escribe edges.csv y result.json)
causal-pipeline discover datos.csv --mode tabular --out salida/ [--config configs/default.yaml]

# Demo de extremo a extremo con datos simulados
causal-pipeline run configs/demo_synthetic.yaml

# Banco de validación: results.csv + report.md (empieza por «Dónde falla»)
causal-pipeline bench --level A --out /tmp/benchA --strict
causal-pipeline bench --level B --out /tmp/benchB
```

### Tests

```bash
pytest -q                 # unitarios (excluye slow y bench), < 3 min, sin red
pytest -m bench -q        # Nivel A del banco
pytest -m slow -q         # escala (p=100 tabular, p=50 series)
```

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

Los resultados se escriben en `project.output_dir` **relativo al directorio de trabajo** desde el que se invoca el CLI.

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

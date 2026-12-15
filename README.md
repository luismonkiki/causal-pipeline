# Causal Pipeline

Pipeline reproducible de **causalidad defendible** para economía y series temporales: combina XAI exploratorio, *causal discovery* en ensemble, propagación de la incertidumbre del grafo, estimación causal con triangulación (DML, Causal Forest, TMLE) y pruebas de refutación.

La idea central: no confiar en un solo grafo ni en un solo estimador. El efecto se estima sobre **todos los DAGs compatibles** con lo que los datos pueden identificar, y se reporta un rango junto con un nivel de evidencia.

## Etapas

| # | Etapa | Módulo | Qué hace |
|---|-------|--------|----------|
| 1 | Estimando | `cli.py` | Tratamiento y outcome (`estimand.treatment/outcome`); el CLI termina con código 2 si no existen en los datos |
| 2 | Conocimiento previo | `discovery/prior.py` | Aristas prohibidas/requeridas y niveles; llegan a PC/FCI, PCMCI+, DirectLiNGAM y al consenso |
| 3 | Exploración XAI | `exploration/xai.py` | XGBoost, Random Forest, Elastic Net + SHAP como *prior* suave (extra `xai`) |
| 4 | Causal discovery | `api.py` (`discover`), `discovery/{algorithms,resampling,aggregate,diagnostics,adapters}.py` | PC, BOSS, GES, DirectLiNGAM (FCI, GRaSP opcionales) en tabular; PCMCI+ y VARLiNGAM en series; remuestreo, consenso y diagnósticos |
| 5 | Incertidumbre del grafo | `graph.py` (`enumerate_mec`), `cli.py` | Enumera la clase de equivalencia del **consenso** (CPDAG); con marcas de PAG no se enumera y se avisa |
| 6–7 | Identificación y estimación | `estimation/causal_estimators.py` | DoWhy (backdoor), DoubleML, Causal Forest (EconML), TMLE vía R, MCO ajustado, triangulación |
| 8 | Robustez | `robustness/refutation.py` | E-value y nivel de evidencia con los flags reales de la ejecución |

Además, `simulation/` incluye procesos generadores de datos (DGP) con efecto verdadero conocido (efecto total, IRF analítica), y `benchmarks/` el banco de validación (Nivel A sintético, Nivel B datasets embebidos).

## Estructura

```
.
├── causal_pipeline/
│   ├── api.py                 # discover(), DiscoveryResult, Budget
│   ├── graph.py               # CausalGraph, Edge, DAG→CPDAG, enumerate_mec
│   ├── cli.py                 # CLI: run, discover, bench, simulate
│   ├── config.py              # Carga y validación de config, semillas, metadata
│   ├── data/fred_md.py        # Descarga y transformación de FRED-MD
│   ├── discovery/
│   │   ├── adapters.py        # causal-learn / lingam / tigramite → CausalGraph
│   │   ├── algorithms.py      # ejecutores por algoritmo
│   │   ├── resampling.py      # submuestreo tabular
│   │   ├── aggregate.py       # tabla de aristas, consenso, fuerza
│   │   ├── diagnostics.py     # constantes, determinismo, gaussianidad, ADF
│   │   ├── prior.py           # PriorKnowledge
│   │   └── ensemble.py        # compatibilidad y traducción del YAML
│   ├── evaluation/            # metrics.py (evaluate), baselines.py
│   ├── benchmarks/            # level_a.py, level_b.py, datasets.py, report.py, data/
│   ├── exploration/xai.py
│   ├── estimation/causal_estimators.py
│   ├── robustness/refutation.py
│   └── simulation/            # dgp.py, metrics.py (redirige a evaluate)
├── configs/default.yaml       # Configuración principal (estimando de ejemplo macro)
├── configs/demo_synthetic.yaml# Demo de extremo a extremo con datos simulados
├── docs/DESVIACIONES.md
├── tests/                     # pytest (marcas slow y bench)
├── constraints.txt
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

**Escala:** con `standardize=True` (por defecto) los datos se estandarizan y redondean a 10
decimales, con lo que reescalar columnas no cambia la tabla. Esta invariancia es
**probabilística, no exacta** (ver `docs/DESVIACIONES.md`, R11).

**Importante:** `adjacency_freq` es **estabilidad bajo remuestreo** (submuestreo sin
reemplazo en tabular; Bagged-PCMCI+ por bloques y bootstrap de residuos de VARLiNGAM en
series), no una probabilidad de que la relación sea causal.

### Esquema de `DiscoveryResult.edges` (versión 1.2)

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
| `p_value` | p-valor nativo de PCMCI+ (NaN si no aplica); `config["p_value_kind"] == "p"` |
| `q_value` | q-valor BH sobre todos los enlaces probados, solo con `fdr=True` (`config["q_value_kind"] == "q_bh"`); NaN en otro caso |
| `in_consensus` | `adjacency_freq ≥ min_stability` y compatible con el prior, o requerida |
| `prior_status` | `""`, `required`, `forbidden`, `tier_violation` |
| `flags` | `deterministic`, `unit_root_source`, `oriented_by_prior` |
| `pag_mark` | marca del PAG de FCI (tabular) o LPCMCI (series; con p > 30, LPCMCI local sobre las aristas del consenso) para el par, en el sentido `source→target`; `""` = no adyacente en el PAG; `n/a` = diagnóstico no ejecutado |
| `confusor_check` | `descartado` (FCI/LPCMCI pone cola: `-->`/`<--`), `indicado` (`<->`), `no_descartado` (`o->`, `<-o`, `o-o`…) o `no_evaluado` (par no adyacente en el PAG o diagnóstico no ejecutado). **La ausencia de bandera no descarta confusores** |
| `half_agreement` | series: 1 − \|h₁ − h₂\|, con h_k la fracción de algoritmos que ven el par en la mitad k de la muestra (bajo ⇒ posible cambio de régimen, o solo poca potencia en una mitad) |
| `llm_prior`, `novelty` | hook para puntuadores externos (`edge_scorers`); NaN por defecto |

### Limitaciones y cómo leer la salida

Resultados de una validación independiente con verdad conocida (`work/validation`,
~200 corridas). **La estabilidad ordena bien las aristas, pero no es una probabilidad.**
Fracción de aristas correctas según la franja de `adjacency_freq`:

| Escenario | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1.0 |
|---|---|---|---|---|---|
| Tabular, supuestos cumplidos (lineal, sin ocultos) | 0.96 | 0.94 | 1.00 | 1.00 | 1.00 |
| Tabular con no linealidad u ocultos | 0.56 | 0.54 | 0.75 | 0.72 | 0.90 |
| Series sin violaciones | 0.45 | 0.73 | 0.78 | 1.00 | 1.00 |
| Series difíciles (quiebres, agregación, latentes) | 0.32 | 0.35 | 0.43 | 0.55 | 0.78 |
| Economía construida a mano | 0.07 | 0.10 | 0.24 | 0.57 | 0.88 |

Recomendaciones:

- **Tabular:** `min_stability=0.5` (por defecto) es adecuado; con ruido puro y p = 60 no
  apareció ninguna arista falsa.
- **Series:** filtre `adjacency_freq ≥ 0.8`. En los casos base, 146 de 146 aristas verdaderas
  superaron ese umbral, y solo 1 de 13 en la franja 0.5–0.6 era correcta.
- **Series con muchas variables (p ≳ 30): use `fdr=True`**, que poda las aristas de PCMCI+ con
  q-valor BH > `alpha`. Medido por el validador final con 60 series AR(1) independientes
  (T = 500): **16 aristas falsas en el consenso con los valores por defecto y 1 con
  `fdr=True`** (la que queda tiene estabilidad 0.50); con un VAR desfasado, 23 con los valores
  por defecto. **Los valores por defecto no se cambiaron** (`fdr=False`).
- **Confusores ocultos:** el consenso asume suficiencia causal; ningún algoritmo del consenso
  distingue un confusor de un efecto. `confusor_check` resume el diagnóstico FCI (tabular) o
  LPCMCI (series). **`descartado` NO es una garantía** de que no haya confusor: solo dice que
  FCI/LPCMCI puso una cola en esa arista bajo sus supuestos (fidelidad, sin sesgo de
  selección, tests correctos), y esos supuestos fallan con frecuencia. Tasas medidas por el
  validador final (30 corridas tabulares con latentes; series con latente rezagado):

  | Clase de arista | n | `descartado` | `indicado` (`<->`) | `no_descartado` | `no_evaluado` |
  |---|---|---|---|---|---|
  | Tabular, espuria por latente | 112 | **5/112 (4 %)** | 27 % | 40 % | 29 % |
  | Tabular, verdadera | 548 | 98/548 (18 %) | 15 % | 55 % | 11 % |
  | Series, espuria por latente con rezago | 4 corridas | **3 de 4** | — | — | — |

  En tabular, `descartado` es raro en las espurias por latente, pero **no imposible** (≈ 4 %; en
  hipótesis, 2 de 14 pares latentes con `descartado` llegaron al nivel 3). En series **no confíe
  en `descartado`**: la espuria de un latente con rezago lo recibió en 3 de 4 corridas.
  `indicado` y `no_descartado` apenas discriminan. Que no haya bandera **no** significa que no
  haya confusor. Con p > 30 en series, LPCMCI se corre de forma **local** (solo sobre las
  variables con aristas en el consenso, o por vecindario de cada arista) y se avisa; las
  variables excluidas no cuentan como posibles confusores. En ese modo `no_descartado` (incluida
  la marca `x-x`) solo informa (`posible_confusor_local`): en el caso realista con p = 32
  apareció en 15/39 hipótesis correctas frente a 11/23 incorrectas. Los autorrezagos
  (`source == target`) quedan `no_evaluado`.
- **Estacionalidad:** con índice mensual o trimestral se avisa si hay picos en la
  autocorrelación estacional; `deseasonalize=True` resta las medias por estación.
- **Quiebres de régimen:** en series se compara la primera mitad de la muestra con la segunda
  (`half_agreement`, aviso «posible cambio de régimen»). Ante el aviso, corra por subperiodos.
- **Datos multiplicativos** (producción, precios, razones): use logaritmos; hay un aviso para
  columnas positivas y muy asimétricas.
- **Agregación temporal** (trimestral de un proceso mensual): el rezago no es fiable; solo el
  grafo resumen (la dirección) lo es.
- Revise siempre `res.warnings`, `res.failures` y `res.config["mode_reason"]`: los cambios
  automáticos a modo series (índice de fechas) o a modo discreto (enteros con ≤ 10 niveles)
  se avisan. Con p ≥ n el problema está sub-identificado y se avisa.
- Las autodependencias X(t−1)→X(t) son filas de la tabla (`source == target`); excluya esas
  filas si solo le interesan las relaciones cruzadas.

### Hipótesis y niveles de evidencia

Para buscar relaciones no estudiadas sin marco teórico, `generate_hypotheses` produce
**hipótesis causales rankeadas** con un nivel de evidencia ordinal (0–4). Es una escala de
**supervivencia a pruebas**, no una probabilidad de causalidad.

```python
from causal_pipeline import generate_hypotheses

res = generate_hypotheses(df, confirm_frac=0.5, seed=0)   # tabular o series (índice de fechas)
res.hypotheses.head(20)        # una fila por arista (sin autolazos), ordenada por evidencia
print(res.summary())           # texto en español, una línea por hipótesis
res.self_loops                 # autodependencias X(t−k)→X(t), aparte
```

Procedimiento:

1. Se divide la muestra en D (descubrimiento) y C (confirmación). `discover` ve solo D.
   En series, D es el primer bloque, luego hay un hueco de `tau_max + block_length` y C es el
   resto.
2. Cada arista se confirma en C con una correlación parcial, ajustando por los padres de
   D (estilo MCI en series). Los p-valores se corrigen todos juntos con Benjamini–Yekutieli.
3. Placebos:
   - nula de desfase circular de la fuente, en múltiplos del periodo estacional si se conoce;
     en tabular, permutación de la fuente;
   - adelanto tipo Sims, condicionado en el pasado y el presente de la fuente.
4. Invarianza entre entornos, con la prueba de Chow y Levene, y con ICP completo si
   `causalicp` está instalado. Los entornos son una columna exógena dada por el usuario
   (`environments="region"`) o, en series, bloques contiguos de C.

| Nivel | Etiqueta | Requisito acumulado |
|---|---|---|
| 0 | `asociacion` | Aparece, pero no cumple el nivel 1 o tiene un tope de 0 |
| 1 | `estable` | En el consenso de D (`adjacency_freq ≥ min_stability`; en series se recomienda 0.8) |
| 2 | `replicada` | q_BY ≤ 0.05 en C con el mismo signo y placebo de desfase con p ≤ 0.05 |
| 3 | `sobrevive_controles` | Además, el placebo de adelanto no falla; las banderas de penalización restan 1 cada una |
| 4 | `invariante` | Además, es invariante entre entornos informativos (e ICP no la excluye) |

Topes: `deterministic` y `prior_violation` → 0; `bidireccional_pag` (`confusor_check == "indicado"`)
y `confirmacion_insuficiente` → 1; `no_invariante` → 2. Penalizaciones de −1:
`posible_confusor` (`confusor_check == "no_descartado"`, solo con el diagnóstico completo),
`estacionalidad_comun` y `entornos_estimados`. Solo informan, sin restar: `desacuerdo_mitades`
(VALF-2), `posible_confusor_local` (`no_descartado` del LPCMCI local con p > 30; REV7-3),
`retroalimentacion_o_confusor`, `agregacion_temporal_posible` e `icp_rechaza_todo`.

**Sin entornos el máximo es 3.** En tabular no se crean entornos automáticos.

**Lo que cada nivel no garantiza:**

- **Ningún nivel garantiza causalidad**, porque la confusión por una variable oculta
  estacionaria no se elimina. En el piloto de placebos (SPEC_ADDENDUM_01 §2), la arista
  espuria creada por un **confusor oculto con rezago** (L(t−1)→Xa, L(t−2)→Xb) sobrevivió a la
  prueba base, al placebo de adelanto y al desfase circular en el **92 %** de los casos. Solo
  la invarianza con entornos que perturben al latente, o medir la variable, puede resolverla
  (banco H5/H6).
- **En datos tabulares, el nivel de evidencia NO distingue la confusión oculta.** Cuando dos
  variables se mueven juntas porque las causa una tercera que no está en los datos, el
  pipeline puede presentarlas como una relación causal. En el banco (caso H4, tabular sin
  entornos), solo el 13 % de esas asociaciones falsas quedó en nivel ≤ 1, y el nivel no las
  separa de las relaciones verdaderas (AUC 0.50, igual que tirar una moneda).
- **Una relación falsa creada por una variable oculta puede llegar incluso al nivel 4**, aun
  con entornos válidos e informativos, si la muestra es pequeña: la prueba de invarianza
  tiene poca potencia. En el banco (H6), con T = 500 la invarianza detectó la relación falsa en
  3 de 5 casos, y en uno de ellos llegó al nivel 4. Con T = 1000 la detectó en 5 de 5 (H6b).
- **Regla práctica:** lea el nivel 4 como «sobrevivió a todas las pruebas disponibles», no
  como «es causal». Con T < 1000 la invarianza detecta cambios grandes, no sutiles.
- **Qué ayuda contra la confusión oculta:**
  - medir más variables, para que la posible causa común entre en los datos;
  - dar entornos distintos y exógenos (regiones, periodos de política, experimentos) que
    cambien cómo se comportan las variables;
  - usar más datos, porque la prueba de invarianza gana potencia con el tamaño de la muestra.
- El nivel 2 no garantiza que no haya un confusor: la replicación también reproduce
  asociaciones espurias.
- El nivel 3 no garantiza la ausencia de retroalimentación lenta ni de confusores lentos.
- El nivel 4 no garantiza nada si los entornos no son exógenos. Nunca defina entornos con el
  objetivo ni con sus descendientes; el código lo impide para las variables analizadas.
- `no_invariante` **no** significa «relación falsa»: significa mecanismo inestable entre
  entornos (cambio de régimen). Y `invariante` con entornos no informativos no es evidencia:
  ese caso se reporta como `no_informativo`.
- **Coste:** en series, `latent_check` (LPCMCI) y `split_halves` están activos por defecto y su
  tiempo aparece en `timings`; se desactivan con `latent_check=False` y `split_halves=False`.
- La evidencia y la novedad son ejes separados: `novelty`/`rank_novelty` solo se rellenan con
  `edge_scorers` y nunca se combinan con el nivel.

### CLI

```bash
# Descubrimiento sobre un CSV (escribe edges.csv y result.json)
causal-pipeline discover datos.csv --mode tabular --out salida/ [--config configs/default.yaml]

# Demo de extremo a extremo con datos simulados
causal-pipeline run configs/demo_synthetic.yaml

# Hipótesis rankeadas por nivel de evidencia (hypotheses.csv, self_loops.csv, result.json)
causal-pipeline hypotheses datos.csv --mode tabular --env region --confirm-frac 0.5 --out salida/

# Banco de validación: results.csv + report.md (empieza por «Dónde falla»)
causal-pipeline bench --level A --out /tmp/benchA --strict
causal-pipeline bench --level B --out /tmp/benchB
causal-pipeline bench --level H --out /tmp/benchH --strict   # escala de evidencia
```

### Tests

```bash
pytest -q                 # unitarios (excluye slow y bench), < 3 min, sin red
pytest -m bench -q        # Nivel A del banco
pytest -m slow -q         # escala (p=100 tabular, p=50 series)
```

## Uso

```bash
# Demo de extremo a extremo (datos simulados con columnas T, Y)         → código 0
causal-pipeline run configs/demo_synthetic.yaml

# Configuración principal: el estimando (policy_rate_shock → employment) debe existir en
# los datos. Sin FRED-MD (o con otros nombres) termina con código 2 y un mensaje claro.
causal-pipeline run configs/default.yaml

# Una sola etapa (con un config cuyo estimando exista en los datos)
causal-pipeline run configs/demo_synthetic.yaml --stage discovery

# Simulaciones con DGP conocido                                         → código 0
causal-pipeline simulate configs/default.yaml --scenario bad_controls
```

Etapas válidas para `--stage`: `estimand`, `prior`, `exploration`, `discovery`, `graph_uncertainty`, `estimation`, `robustness`.

Escenarios válidos para `--scenario`: `bad_controls`, `timeseries`.

La ejecución es secuencial: `n_jobs` se registra en la configuración pero no paraleliza.

## Datos

Los resultados se escriben en `project.output_dir` **relativo al directorio de trabajo** desde el que se invoca el CLI.

Con `real_data.fred_md.enabled: true`, el pipeline intenta descargar **FRED-MD** (base macro mensual de la Fed de St. Louis) y aplica las transformaciones de McCracken & Ng; `variables_of_interest.treatment/outcome` (`FEDFUNDS`, `PAYEMS`) solo se usan para no filtrar esas columnas. El estimando que se estima es `estimand.treatment/outcome` (en `default.yaml`, `policy_rate_shock`/`employment`, nombres de ejemplo que hay que adaptar a los datos). Si la descarga falla se usan datos simulados (`T`, `Y`, `X*`), por lo que `default.yaml` termina con código 2 por diseño.

## Configuración

Todo el experimento se controla desde `configs/default.yaml`: estimando, restricciones causales, algoritmos de discovery y sus hiperparámetros, estimadores, umbral de divergencia para la triangulación, pruebas de robustez y escenarios de simulación. Cada ejecución guarda un hash de la configuración, la semilla y las versiones de las librerías en el directorio de resultados (`results/` por defecto).

## Reproducibilidad

- Semilla global fija (`project.seed`)
- Hash de la configuración por ejecución
- Registro de versiones de dependencias
- Cross-fitting repetido en DML (`n_rep`)

## Autor

Luis David Sandoval Gamiño — Facultad de Economía y Relaciones Internacionales, UABC

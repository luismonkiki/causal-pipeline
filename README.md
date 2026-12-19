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

### Con solo la ruta del archivo (IT11-8)

El archivo (CSV o Excel) trae las variables en la primera fila. Si son series, una columna trae los años o las fechas; se detecta sola, por nombre (año, year, fecha, date, periodo…) o por contenido.

```
causal-pipeline analizar datos.xlsx
```

```python
import causal_pipeline as cp
res = cp.analizar("datos.xlsx")      # o .csv
```

- **Salida:** la carpeta `datos_resultados/` con `reporte.md` (en español: hipótesis por clase, supuestos, avisos y la fuerza mínima de relación que ese tamaño de muestra puede detectar) y las tablas completas (`hypotheses.csv`, etc.).
- **Detección automática:**
  - con columna de tiempo, el modo es series, con las opciones recomendadas del banco (`transform="auto"`, `fdr=True` y desestacionalización si los datos son mensuales, trimestrales o semanales);
  - sin columna de tiempo, el modo es tabular.
- **Limpieza:** las columnas de texto, las constantes y las filas incompletas se descartan, con aviso.
- **Opciones:** `--hoja`, `--tiempo <columna>` (si la detección falla) y `--entornos <columna>` (grupos declarados por el usuario).

#### Desde una base SQL

```
# SQLite: el archivo y la tabla (o una consulta)
causal-pipeline analizar ventas.db --sql "SELECT fecha, precio, demanda FROM mensual"

# PostgreSQL, MySQL o SQL Server: la conexión va en una variable de entorno, no en el comando
set CAUSAL_DB_URL=postgresql://usuario:contraseña@servidor/base
causal-pipeline analizar --sql "SELECT * FROM indicadores"
```

```python
cp.analizar(consulta="SELECT * FROM indicadores")            # usa CAUSAL_DB_URL
cp.analizar(df)                                              # o un DataFrame que ya tengas
```

- **Conexión:** es una URL de SQLAlchemy. Cada motor necesita su conector: `psycopg2` (PostgreSQL), `pymysql` (MySQL) o `pyodbc` (SQL Server).
- **Contraseña:** nunca se imprime; en los errores aparece oculta.
- **Volumen:** para tablas muy grandes, conviene agregar o filtrar en la consulta (por ejemplo, por mes o por unidad) y no traer millones de filas crudas. La consulta define qué es una observación.

#### Desde Power BI

En Power BI Desktop: **Transformar datos → Transformar → Ejecutar script de Python**, con el Python donde está instalado `causal_pipeline` (Archivo → Opciones → Scripting de Python):

```python
import causal_pipeline as cp
hipotesis = cp.tabla_powerbi(dataset)
```

- **Resultado:** Power BI recibe la tabla `hipotesis` (clase, ejes, efecto con su IC, texto, supuestos y diagnósticos fallidos), lista para filtrar y graficar.
- **Tiempo:** cada actualización del informe vuelve a correr el análisis. Con muchas variables conviene correrlo aparte (`causal-pipeline analizar`) y cargar `hypotheses.csv` en Power BI.
- **Límite de Power BI:** sus scripts de Python tienen un tiempo máximo. Para publicar en el servicio en línea hace falta una puerta de enlace personal.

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

### Qué promete y qué no

`generate_hypotheses` no demuestra causalidad. Ordena relaciones candidatas según **qué parte
está identificada y bajo qué supuesto**, y para cada una dice qué haría falta medir para
resolverla. Cada clase es una afirmación **condicional**: si el supuesto que lleva escrito en su
fila (columna `supuestos`) es falso, la afirmación cae.

| Clase | Cuándo sale | Qué le permite decir | Qué NO le permite decir |
|---|---|---|---|
| **1. Causal bajo un supuesto nombrado** | La dependencia se replica en datos nuevos, hay una base para la dirección (rezago, no gaussianidad, v-estructura o conocimiento previo) **y** no se detecta confusor bajo los supuestos y diagnósticos declarados (no significa que todos los confusores posibles se hayan descartado). En esta versión la única prueba disponible es el ajuste por factores pervasivos (F1) | «*Si* el confusor es un factor estático que mueve a muchas series (≥ 4) y los factores lo capturan, *entonces* s causa t con este efecto» | Que el supuesto se cumpla. El pipeline solo lo comprueba en parte: no verifica cuántas series carga el confusor ni que actúe sin rezagos. Con un confusor que carga en pocas series, con cargas rezagadas o con una cadena de series observadas que la guardia no detecta, una relación espuria **puede** quedar en la clase 1. Tampoco garantiza el rezago exacto si los datos están agregados en el tiempo |
| **2. Factor común descubierto** | La dependencia se replica sin factores y desaparece al ajustar por ellos | «s y t comparten una causa común no medida; esa causa también mueve a {series}; sus choques grandes fueron en {fechas}» (ver `factores_comunes.csv`) | Qué es el factor (eso lo interpreta usted). Tampoco descarta del todo otras explicaciones: una no linealidad, un hub observado no detectado o una selección de la muestra pueden imitar la señal (la fila las lista en `alternativas`) |
| **3. Candidata, no distinguible de confusión** | La dependencia dirigida se replica, pero ninguna prueba disponible descarta un confusor | «Hay dependencia dirigida replicada; un confusor que explique ≥ RV de la varianza residual de s y de t la anularía; para resolverla, mida {plan}» | Nada causal. Es la clase esperable para la mayoría de las relaciones reales cuando no hay muchas series afectadas por el mismo confusor |
| **4. Asociación sin dirección** | La dependencia se replica pero no hay base para la dirección | «s y t dependen una vez descontados los controles» | Dirección ni causa. El orden `source`/`target` de estas filas es arbitrario |
| **5. Artefacto o no replicada** | No se replica, o es determinista, estacional o contradice el conocimiento previo | Nada | — |

**Lo que sigue siendo imposible.** Ningún método distingue, solo con datos observacionales, una
causa directa de un confusor que (i) es estacionario, (ii) tiene ruido gaussiano, (iii) afecta a
pocas variables (2 o 3) y (iv) no cambia de régimen: existe un modelo sin confusor que produce
exactamente los mismos datos. El pipeline no lo resuelve; lo **declara**: esas relaciones quedan
en la clase 3 con su valor de robustez y un plan de medición. En simulación, con un confusor que
carga en 2 series el factor no se puede estimar y la espuria sobrevive; con 4 o más, sí.

Qué más entrega para leer las clases:

- `res.id_map` (mapa de identificabilidad, E0): para cada fuente de identificación F1–F9, si
  está *disponible*, *no disponible* o *no evaluada* en estos datos, y por qué (factor
  pervasivo y k̂; no gaussianidad de los residuos con IC bootstrap; quiebres de varianza con el
  CUSUM de cuadrados corregido por curtosis, con su fecha; entornos o unidades declarados).
  Es descriptivo: no cambia ninguna clase.
- `supuestos` (por fila): los supuestos que usa esa fila según su clase y su base de dirección,
  con su estado: `ok`, `aviso(...)` (una comprobación barata encontró un problema: Ljung–Box,
  RESET, quiebre en los residuos, R² de s dado los controles, |ρ| de innovaciones), `falla(...)`
  o `nv` (no verificable con los datos: Markov, fidelidad, ausencia de selección, error de
  medición).
- **Compuertas de clase (§8.5).** Una fila que los ejes ponen en la clase 1 baja si alguno de sus
  supuestos verificables da `aviso` o `falla`: a la clase 4 si es `ruido_blanco`,
  `estacionariedad` o `sin_seleccion` (amenazan la dependencia misma), a la 3 en el resto. Queda
  la bandera `clase1_bloqueada[...]`. Todavía no hay triangulación con otra fuente, así que ningún
  aviso se exime. La clase 2 («factor común») exige además que no avise ninguna alternativa
  comprobable: no linealidad (RESET o HSIC entre s y el residuo de t) y cambio del mecanismo de t
  (CUSUM-κ). Si alguna avisa, `eje_C` queda como `indicada[factores;alternativa=...]`, la fila cae
  a la clase 3 o 4 y el texto dice «causa común no medida o {alternativa}».
- `subestado_clase5` (esquema `hyp-2.4`): en la clase 5 toma uno de estos valores:
  - `artifact_suspected`;
  - `not_evaluable`;
  - `invalid_test` (residuos no blancos);
  - `unstable_mechanism` (la dependencia condicional cambia entre entornos o épocas; no afirma que la relación exista);
  - `designs_disagree` (replica con el ajuste por los padres del destino, pero no con la intersección-unión; es ambigua entre un efecto directo enmascarado y una dependencia inducida por un colisionador o un latente);
  - `insufficient_power` (potencia < 0.80 con el límite inferior al 80% del efecto visto en D);
  - `not_replicated` (potencia suficiente y no se replica). La falta de potencia no se lee como inexistencia de la relación.
- `supuestos_requeridos` y `diagnosticos_fallidos` (por fila, desde `hyp-2.1`): salen de
  `supuestos`. La primera lista los nombres de todos los supuestos que la fila usa; la segunda,
  los tokens cuyo diagnóstico da `aviso(...)` o `falla(...)` y las advertencias de hub observado.
  Vacías en la clase 5.
- `plan_medicion` y `plan.json` («qué medir después»; clases 1–4, la 4 marcada «sin dirección»): perfil del confusor que anularía la
  relación (RV y cuántas veces más fuerte que la covariable observada más fuerte), huella del
  factor (series cargadas, fechas de los choques grandes, dominio más correlacionado), cuántas
  observaciones haría falta en un régimen con otra volatilidad de s, y qué daría un panel.

Cifras medidas en el banco H2 (5 semillas, `causal-pipeline bench --level H2`):
{H2_CIFRAS}

### Hipótesis: ejes A/B/C y clases 1–5 (esquema `hyp-2.4`)

Para buscar relaciones no estudiadas sin marco teórico, `generate_hypotheses` produce
**hipótesis** con un mapa de identificación: tres ejes independientes y una clase derivada
(REDISENO_PIPELINE §1). La clase dice **qué está identificado y bajo qué supuesto**; no es una
probabilidad de causalidad.

```python
from causal_pipeline import generate_hypotheses

res = generate_hypotheses(df, confirm_frac=0.5, seed=0)   # tabular o series (índice de fechas)
res.hypotheses.head(20)        # una fila por arista (sin autolazos), ordenada por clase
print(res.summary())           # texto en español, una línea por hipótesis
res.self_loops                 # autodependencias X(t−k)→X(t), aparte
res.config["factors"]          # etapa E2: factores pervasivos (k, guardia, motivo)
res.id_map["fuentes"]          # E0: F1–F9 disponible / no disponible / no evaluada
res.causales()                 # clases 1 y 3   (hypotheses_causales.csv)
res.factores_comunes()         # un factor por fila (factores_comunes.csv)
res.asociaciones()             # clase 4        (asociaciones.csv)
res.plan                       # «qué medir después» (plan.json)
res.write_outputs("salida/")   # escribe todas las tablas anteriores
# dominios opcionales (solo descriptivos: correlación de cada factor con cada dominio)
res = generate_hypotheses(df, domains={"clima": ["lluvia", "enso"], "precios": ["maiz", "frijol"]})
```

Procedimiento:

1. Se divide la muestra en D (descubrimiento) y C (confirmación). `discover` ve solo D.
   En series, D es el primer bloque, luego hay un hueco de `tau_max + block_length` y C es el
   resto.
2. **E2, factores pervasivos (R65):** el factor se valida y se estima en las **innovaciones**
   de un VAR(τ) de D (en tabular, en los datos): razón de autovalores de Ahn–Horenstein > 1.3
   (k_max = 8; solo con p ≥ 10; además debe haber factor en los niveles). **Guardia de
   generador observado**, factor por factor: se **salta** el factor que es casi la innovación
   de una sola serie (|corr| ≥ 0.75 con el resto de las innovaciones cargadas esférico,
   Bartlett p > 0.001: hub) o cuyos pares de series cargadas separa una sola serie observada
   (≥ 40 % de los pares con |ρ_ab·m|/|ρ_ab| ≤ 0.25: cadena o red observada). Los puntajes en D
   y C usan las cargas de los factores que pasan, solo en sus series cargadas; para la arista
   →t, F(t) quita las filas de t y de todos sus descendientes contemporáneos en D. Umbrales y
   simulación: `docs/DESVIACIONES.md`, «Iteración 8a» y «Correcciones tras la revisión de 8a».
3. **Eje A, dependencia:** correlación parcial en C ajustando por los padres de D (MCI en
   series), p **unilateral** con el signo de D, **intersección-unión** (R57: también con los
   padres de s en tabular; sin los padres contemporáneos de t en series) y BY sobre las
   candidatas no artefacto. Con F1, la arista se prueba con y sin factores en Z y el eje A
   usa `dep_p_A` = min(1, 2·min(`dep_p`, `dep_p_factores`)) (Bonferroni entre los dos
   diseños); sin F1, `dep_p_A` = `dep_p`. `dep_q` es el q de BY de `dep_p_A`. Valores:
   `replicada`, `no_replicada`, `artefacto[determinista | prior | estacional]`. Garantía: FDR
   ≤ q para la nula «sin dependencia condicional dado Z (con y sin factores), con el signo de
   D».
4. **Eje B, dirección (R51):** `direction_basis` ∈ {`tiempo` (rezago > 0), `lingam` (un
   algoritmo LiNGAM apoya la arista con la misma orientación que la tabla agregada), `cpdag`
   (v-estructura o Meek), `prior`, `ninguna`}; `eje_B` usa el vocabulario de §1.1 (`tiempo`,
   `no_gaussianidad`, `v_estructura`, `prior`, `ninguna`). Las aristas `---`, `o-o`, `x-x`,
   `<->` y `o->` tienen base `ninguna`: su texto es «s — t (dirección no identificada)», nunca
   usa flecha, y **el orden `source`/`target` de esas filas es arbitrario**.
5. **Eje C, confusión:** en esta versión solo la fuente F1. Con factores disponibles, entre las
   replicadas: si rechaza el diseño con F(t)…F(t−τ) (solo o junto con el diseño sin
   factores), `descartada[factores]`; si solo rechaza el diseño sin factores (el ajuste
   absorbe la relación), `indicada[factores]`. Un diseño «rechaza» si min(1, 2·p) no supera
   el umbral de BY del eje A. Sin F1, todo es `no_distinguible`.
   Testigo de estructura Y (IT10-6/6c, rezago 0; IT10-8: en series se calcula sobre las innovaciones del VAR en D). `descartada[factores]` solo excluye
   factores pervasivos; un confusor local (2 o 3 hijos) no lo ve. Para la clase 1 se exige además, en D,
   un testigo Y (Mani, Cooper y Spirtes 2006): w y w2 independientes entre sí y dependientes dado s
   (flechas hacia s), w ⫫̸ t dado Z₁ = pa_D(t)∖{s}, y w ⟂ t dado {s} ∪ Z₁. Usa el test GCM; los
   rechazos van con Bonferroni y las aceptaciones piden p > 0.20. Sin testigo, el eje C queda en
   `no_distinguible[sin_testigo_y]` (clase 3) con la bandera informativa `sin_testigo_y`.
   Límites: es sensible a casi-violaciones de fidelidad, con datos discretos el GCM con OLS es
   aproximado, y su costo crece con p².
   Umbral propio de la clase 1 (IT10-7): además, q_BY ≤ q/5 (0.01 con q = 0.05). BY no controla la
   FDR dentro del subconjunto de la clase 1 (Benjamini y Bogomolov 2014); si q queda entre q/5 y q,
   la fila baja a la clase 3 con la bandera informativa `evidencia_clase1_insuficiente`.
   Markov local en series (IT10-10): para rezago ℓ ≥ 1, si el pasado de la fuente s(t−k) (k > ℓ, fuera
   de Z) predice t(t) dado Z ∪ {s(t−ℓ)} con p < 0.05 (GCM en D), el eje C queda en
   `no_distinguible[markov_local]` (clase 3) con la bandera `markov_local_rechazado`: un confusor
   persistente o un padre omitido. Potencia parcial.
   Ajuste no lineal por Z (IT10-11): una fila `descartada[factores]` también debe rechazar con un
   GCM cuya regresión sobre Z usa B-splines cúbicos aditivos por columna, al mismo umbral BY
   (intersección-unión). Si no, el eje C queda en `no_distinguible[no_lineal]` (clase 3) con la
   bandera `ajuste_no_lineal_no_rechaza`: un confusor observado que entra de forma no lineal.
   Z sin posibles colisionadores (IT10-12, tabular): por cada nodo de Z adyacente a s y a t a la vez,
   la fila también debe rechazar con Z sin ese nodo (GCM lineal y no lineal). Si alguno no rechaza, el
   eje C queda en `no_distinguible[z_sin_colisionadores]` (clase 3) con la bandera
   `z_sin_colisionadores_no_rechaza`: un hijo o colisionador mal orientado como padre en D.

6. **Sensibilidad (R54, Cinelli y Hazlett 2020):** `rv` (valor de robustez), `rv_a05`,
   `bench_var` (la covariable **observada** de Z, sin los rezagos propios de s y t ni los
   puntajes de factor, con mayor R² parcial con s) y `effect_adj_k1`/`t_adj_k1`/`robust_k1` (estimación ajustada por un confusor tan
   fuerte como `bench_var`).
7. **Granger inversa (R53):** `reverse_granger_p` (= `placebo_lead_p`, adelanto tipo Sims).
   Solo informa (`retroalimentacion`); con |ρ de innovaciones| > 0.3 se marca
   `firma_simetrica` y la fila baja un puesto dentro de su clase.

| Clase | Regla (la primera que se cumple) | Qué se puede afirmar |
|---|---|---|
| 1 `causal_bajo_supuesto` | A = replicada, B ≠ ninguna, C = descartada[X] | «Si X se cumple, s causa t»; X se imprime en el texto |
| 2 `factor_comun` | A = replicada, C = indicada | s y t comparten una causa común no medida |
| 3 `candidata_no_distinguible` | A = replicada, B ≠ ninguna, C = no_distinguible | Dependencia dirigida replicada; un confusor con R² parcial ≥ RV la anularía |
| 4 `asociacion_sin_direccion` | A = replicada, B = ninguna | s y t dependen dado Z |
| 5 `artefacto_o_no_replicada` | A ≠ replicada | Nada |

Orden (§4): por clase; dentro de las clases 1 y 3, por |`effect_adj_k1`|. Una relación
espuria por un latente pervasivo solo puede quedar en la clase 2 o 3, salvo que el supuesto
nombrado («el confusor es un factor estático pervasivo y queda capturado por los factores; el
factor no es una cadena de series observadas») sea falso. **Sin F1
no hay clase 1**: en datos con pocas series o con un confusor que carga en ≤ 2–3 variables,
lo máximo es la clase 3.

#### Columna deprecada `evidence_level` (0–4, hyp-1.0)

`evidence_level`, `evidence_label` y `evidence_reasons` se conservan **un ciclo** con la
definición de hyp-1.0 congelada (p bilateral del diseño de R37, sin intersección-unión ni
factores; el adelanto sigue siendo puerta del nivel 3 **solo** en esta columna). No intervienen
en la clase ni en el orden.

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
`retroalimentacion`, `firma_simetrica`, `agregacion_temporal_posible` e `icp_rechaza_todo`.

En la columna deprecada, **sin entornos el máximo es 3**. En tabular no se crean entornos automáticos.

**Lo que los niveles de la columna deprecada no garantizan** (la invarianza aún no entra en el eje C; R69–R70 son P1):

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
  `edge_scorers` y nunca se combinan con la clase ni con el nivel.

### CLI

```bash
# Descubrimiento sobre un CSV (escribe edges.csv y result.json)
causal-pipeline discover datos.csv --mode tabular --out salida/ [--config configs/default.yaml]

# Demo de extremo a extremo con datos simulados
causal-pipeline run configs/demo_synthetic.yaml

# Hipótesis por clase 1–5 con ejes A/B/C: hypotheses.csv, hypotheses_causales.csv (clases 1 y 3),
# factores_comunes.csv, asociaciones.csv (clase 4), plan.json, self_loops.csv, result.json
causal-pipeline hypotheses datos.csv --mode tabular --env region --confirm-frac 0.5 --out salida/

# Banco de validación: results.csv + report.md (empieza por «Dónde falla»)
causal-pipeline bench --level A --out /tmp/benchA --strict
causal-pipeline bench --level B --out /tmp/benchB
causal-pipeline bench --level H --out /tmp/benchH --strict   # escala de evidencia (deprecada)
causal-pipeline bench --level H2 --out /tmp/benchH2 --strict # clases 1–5 (H10′ bloquea si la
                                                             # clase 1 tiene < 5 relaciones)
```

H10′ (IT10-5) se evalúa con las semillas del banco **más** un bloque de semillas nuevas
(`CAUSAL_BENCH_HOLDOUT`, por defecto `100`). El bloque corre en un subproceso con
`CAUSAL_BENCH_SEED_OFFSET=100`. El piso se mide con las aristas de todos los bloques juntos, y
la precisión de cada bloque es informativa. Si un bloque falla, H10′ queda NO EVALUABLE.
`CAUSAL_BENCH_HOLDOUT=""` apaga los bloques, pero así H10′ deja de ser el piso acordado.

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

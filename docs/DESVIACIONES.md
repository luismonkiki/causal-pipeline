# Desviaciones respecto a SPEC.md (iteración "mejoras-descubrimiento")

Cada entrada indica el requisito, qué se hizo distinto, la causa y la evidencia.
Ningún umbral de R31/R32 se bajó: los casos que no cumplen quedan en FAIL/ROJO en el
reporte del banco con su diagnóstico.

## 1. Decisiones de implementación que la SPEC dejaba abiertas

| Req. | Decisión | Motivo / evidencia |
|---|---|---|
| R2 | Opción **(a)**: `dowhy>=0.14,<0.15` con `networkx 3.6.1` y `pydot 4.0.1` | `tests/test_dowhy_integration.py` pasa (backdoor `{'C'}`, efecto 1.62 ± 0.1). |
| R13 | PC con `uc_rule=1` | Regla conservadora de causal-learn: un triple no protegido solo se orienta como colisor si ningún separador contiene al nodo central. Registrado en `config["pc_uc_rule"]`. |
| R15 | DirectLiNGAM: prohibir `a-->b` se traduce en `pk[b, a] = 0` | En lingam `0` significa «no hay camino dirigido a ⇝ b», más fuerte que «no hay arista». Documentado en `PriorKnowledge.to_lingam_matrix`. |
| R15 | Aristas no dirigidas entre niveles distintos se orientan según el prior | Si solo un sentido viola el prior, la arista no dirigida se orienta en el sentido permitido y lleva `flags=oriented_by_prior`. |
| R16 | Gaussianidad en series: residuos de cada variable sobre las demás **y** sus rezagos 1..τ | Con solo regresión contemporánea los residuos conservan la autocorrelación. |
| R21 | `shd_normalized = shd / n_true_edges`; `evaluate` devuelve además la clave `notes` (str) | La SPEC no definía la normalización; `notes` es donde la SPEC pide el motivo de AID = NaN. |
| R21 | `summary_f1` cuenta las aristas no dirigidas contemporáneas en ambos sentidos | Grafo resumen dirigido. |
| R25 | Nuevo nivel `EvidenceLevel.ESTIMATED_UNREFUTED` ("ESTIMADA SIN REFUTAR"); los valores enteros de los niveles se renumeraron (1..5) | Requerido por R25. |
| R25 | En modo series la estimación usa solo la parte contemporánea del consenso, con aviso explícito | La estimación de IRF queda fuera de alcance. |

## 2. Desviaciones con evidencia

### R18 — regla de VARLiNGAM con p·(lags+1)

La SPEC dice «VARLiNGAM solo si `p·lags ≤ varlingam_param_ratio·T`», pero su propio test
(`test_budget_rules`: p=100, T=500) exige que VARLiNGAM quede omitido con `tau_max=1`, y
100·1 = 100 ≤ 150. Se usa **p·(lags+1)**, que cuenta también los p coeficientes
contemporáneos de cada ecuación (200 > 150 ⇒ omitido). El mensaje conserva el prefijo
`"omitido: presupuesto (p·lags > ratio·T)"`.

### R22 — `test_varsort_high_on_raw`

Con una cadena de 10 nodos y |w| ~ U(0.5, 2), la var-sortability de **una** semilla no siempre
supera 0.9: los pesos < 1 reducen la varianza aguas abajo. Medido con `CausalDisco 0.3.0`:

| semilla | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| medida `edges` (s=0..4) | 0.667 | 0.667 | 0.778 | 0.778 | 1.0 | | | | | |
| medida `path_lengths` | 0.889 | 0.822 | 0.933 | 0.911 | 1.0 | 0.978 | 0.911 | 0.978 | 0.800 | 0.867 |

`var_sortability` usa `measure="path_lengths"` (la definición de Reisach et al. 2021) y el test
exige que la **media sobre 10 semillas** supere 0.9 (0.909), además de comprobar que estandarizar
la reduce. El umbral 0.9 no se cambió.

### R24 — reescalado de la DGP de series

La SPEC pide reescalar los coeficientes rezagados por 0.9/ρ. Multiplicar todos los A_k por la
misma constante **no** escala el radio espectral de la compañera cuando hay más de un rezago
(con p=20, lag=12 quedaban ρ ≈ 1.0–1.06 y series de 1e12). Se usa A_k ← A_k·c^k con c = 0.9/ρ,
que escala exactamente todas las raíces por c (ρ final = 0.900). `scale` (no estacionariedad)
multiplica ahora solo el **ruido** (regímenes de volatilidad); ni los coeficientes rezagados ni
B0 cambian, con lo que la estabilidad está garantizada. Evidencia: `test_ts_dgp_stable`.

### R12/R11 — BOSS y GRaSP usaban el estado global de `random`

`causallearn.search.PermutationBased.{BOSS,GRaSP}` llaman `random.shuffle` del módulo global.
El caso A6 (invariancia a la escala) fallaba en 3/5 semillas por esa aleatoriedad, no por la
escala. Ahora cada llamada fija `random.seed(seed)` y restaura el estado después. Tras el cambio,
A6 pasa 5/5.

### Extensión de `Budget`: `max_vars_discrete_permutation = 10`

Con datos discretos, BOSS con BDeu (Python puro en causal-learn) tarda ~59 s por corrida en
CHILD (p=20, n=5000), frente a 1.1 s de PC y 9.1 s de GES. Con 10 submuestras el Nivel B no
cabía en 25 min (la primera ejecución se canceló a los 16 min dentro de B3/child). BOSS y GRaSP
se omiten en modo discreto si p > 10, con `failures[alg] = "omitido: presupuesto (BDeu …)"`.

### R31 A12 — DGP propio

A12 usa un SCM lineal explícito C→T, C→Y, T→M→Y, T→Y (pesos de `generate_bad_controls_dgp`
sin U ni K) para que el efecto total (1.2 + 0.7·0.6 = 1.62) sea conocido de antemano.

### R32 B2 — exactitud no ponderada

Los CSV de `cdt` no traen los pesos de `pairmeta`; la exactitud de Tübingen es no ponderada
sobre los 99 pares. La dirección se toma de `causal_order_` de DirectLiNGAM (siempre decide).

## 3. Claves eliminadas de `configs/default.yaml` por no implementadas (R26b)

- `estimand.horizon`, `estimand.target`, `estimand.population` (solo se mostraban).
- `identification.*`: estrategias `instrumental_variable` y `frontdoor`,
  `dowhy.test_all_valid_adjustment_sets`.
- `discovery.ensemble.method`, `discovery.ensemble.propagate_graph_uncertainty`; los
  hiperparámetros por algoritmo (`alpha`, `indep_test`, `score_func`, `lingam.method`,
  `pcmciplus.tau_max/pc_alpha/cond_ind_test`, `var_lingam.lags`) se sustituyen por
  `discovery.alpha` y `discovery.tau_max` (el test de independencia es fijo: Fisher-z/ParCorr;
  G² en discreto). `tau_max: 12` dejó de ser valor por defecto (ahora 3).
- `graph_uncertainty.metrics` (las métricas viven en `evaluate`).
- `estimation.causal_forest.honesty`, `estimation.causal_forest.estimate_ate`,
  `estimation.tmle.superlearner_libs`, `estimation.dml_irf`, `estimation.triangulation.compare`.
- `robustness.placebo_treatment`, `placebo_outcome`, `random_common_cause`,
  `subset_refutation`, `bootstrap_graph`, `sensitivity`, `alternative_adjustment_sets`,
  `external_validation.strategy`.
- `simulation.n_replications`, `simulation.scenarios.static_highdim`,
  `simulation.scenarios.panel` y las rejillas de `simulation.scenarios.timeseries` salvo
  `nonstationarity`.
- `exploration.xai_methods: ale` (queda solo `shap`).
- `project.n_jobs: -1` pasa a `1`: se registra, la ejecución es secuencial.

## 4. Resultados del banco que no cumplen (no se bajó ningún umbral)

Ver `report.md` del banco (sección «Dónde falla»). Resumen en `work/iter/coder_01.md`.

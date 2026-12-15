# Desviaciones respecto a SPEC.md (iteración "mejoras-descubrimiento")

Cada entrada indica el requisito, qué se hizo distinto, la causa y la evidencia.
Ningún umbral de R31/R32 se bajó: los casos que no cumplen quedan en FAIL/ROJO en el
reporte del banco con su diagnóstico.

## 1. Decisiones de implementación que la SPEC dejaba abiertas

| Req. | Decisión | Motivo / evidencia |
|---|---|---|
| R2 | Opción **(a)**: `dowhy>=0.14,<0.15` con `networkx 3.6.1` y `pydot 4.0.1` | `tests/test_dowhy_integration.py` pasa (backdoor `{'C'}`, efecto 1.62 ± 0.1). |
| R13 | PC con `uc_rule=1` = **maxP** (Ramsey 2016) | Corregido en REV1-9: en causal-learn `uc_rule=1` es maxP (orienta X–Z–Y como colisor si el separador de p-valor máximo no contiene Z); `pc()` no ofrece la regla «conservadora». Se mantiene maxP, como pedía la SPEC. Registrado en `config["pc_uc_rule"]`. |
| R11 | Tras el z-score los datos se redondean a **10 decimales** (`config["standardize"]["round_decimals"]`); la invariancia de escala es **probabilística, no exacta** | Ver la sección «R11 — invariancia de escala por redondeo». |
| R12 | Las llamadas a lingam se ejecutan con el `np.random` global sembrado y restaurado | REV1-2: `VARLiNGAM.bootstrap` remuestrea con `sklearn.utils.resample` sin `random_state`. |
| R15 | DirectLiNGAM: prohibir `a-->b` se traduce en `pk[b, a] = 0` | En lingam `0` significa «no hay camino dirigido a ⇝ b», más fuerte que «no hay arista». Documentado en `PriorKnowledge.to_lingam_matrix`. |
| R15 | Aristas no dirigidas entre niveles distintos se orientan según el prior | Si solo un sentido viola el prior, la arista no dirigida se orienta en el sentido permitido y lleva `flags=oriented_by_prior`. |
| R16 | Gaussianidad en series: residuos de cada variable sobre las demás **y** sus rezagos 1..τ | Con solo regresión contemporánea los residuos conservan la autocorrelación. |
| R21 | `shd_normalized = shd / n_true_edges`; `evaluate` devuelve además la clave `notes` (str) | La SPEC no definía la normalización; `notes` es donde la SPEC pide el motivo de AID = NaN. |
| R21 | `summary_f1` cuenta las aristas no dirigidas contemporáneas en ambos sentidos | Grafo resumen dirigido. |
| R25 | Nuevo nivel `EvidenceLevel.ESTIMATED_UNREFUTED` ("ESTIMADA SIN REFUTAR"); los valores enteros de los niveles se renumeraron (1..5) | Requerido por R25. |
| R25 | En modo series la estimación usa solo la parte contemporánea del consenso, con aviso explícito | La estimación de IRF queda fuera de alcance. |

## 2. Desviaciones con evidencia

### R11 — invariancia de escala por redondeo (REV1-1, REV2-1)

El z-score tiene un error de coma flotante de ~1e-15, y BOSS y GES rompen empates de forma
distinta ante perturbaciones de ese tamaño (contraejemplo del REVISOR: `generate_static_dgp(
n=1000, p=8, seed=1, noise="laplace")` con escala `10**default_rng(1).uniform(-2, 2, 8)`).
Tras estandarizar se redondea a `STANDARDIZE_DECIMALS` decimales. Medición del REVISOR
(review_02 §3) en 200 configuraciones Laplace (datos × escala), comparando la entrada a los
algoritmos:

| Redondeo | Valores distintos (total) | Configuraciones con algún valor distinto |
|---|---|---|
| sin redondeo | todos | 200/200 |
| 12 decimales | 121 | 95/200 (47 %) |
| **10 decimales (elegido)** | 0 | **0/200** |
| 8 decimales | 0 | 0/200 |

Se eligen 10 decimales porque es el redondeo más fino con 0/200. Una perturbación de 1e-10 está
muchos órdenes por debajo del error de muestreo (~1/√n). **La garantía es probabilística:**
ningún redondeo asegura invariancia exacta con un factor arbitrario. Queda una probabilidad de
orden n·p·1e-15/1e-10 de que algún valor caiga en una frontera de la rejilla. Tests que lo
protegen: `test_scale_invariance_reviewer_counterexample` y `test_standardize_rounding_input_identical`
(las mismas 200 configuraciones). Ambos fallan sin redondeo y el segundo falla con 12 decimales
(comprobado con mutantes en una copia del repo).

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

### R32-B1 — criterio SHD recalibrado (decisión del REVISOR, revisión 01 §4)

El criterio «SHD de esqueleto ≤ 20» se aplica ahora como **P0 sobre las 853 filas
observacionales** (protocolo comparable con el SHD 11–26 publicado; se asume, como en
lit/03 §1.2, que son las primeras 853 filas). Sobre los datos agrupados de 7466 filas, el
F1 ≥ 0.45 y la comparación con el aleatorio siguen siendo P0, y el SHD ≤ 20 queda como fila
**informativa** (`p0=False`, sigue visible en `report.md`). **No se cambió ningún valor por
defecto** (`min_stability` sigue en 0.5). Evidencia del REVISOR (`review/r_sachs.log`, verdad
bnlearn de 17 aristas, antes del redondeo de REV1-1):

| Estimador | Aristas | TP | SHD esqueleto | F1 |
|---|---|---|---|---|
| PC solo (datos completos) | 21 | 10 | 18 | 0.53 |
| BOSS solo | 30 | 12 | 23 | 0.51 |
| GES solo | 39 | 15 | 26 | 0.54 |
| DirectLiNGAM solo | 42 | 15 | 29 | 0.51 |
| Consenso, `min_stability` 0.5 (por defecto) | 32 | 13 | 23 | 0.53 |
| Consenso, 0.7 | 19 | 8 | 20 | 0.44 |
| Consenso, 0.8 | 18 | 8 | 19 | 0.46 |
| Consenso por defecto, 853 filas observacionales | 6 | 6 | 11 | 0.52 |

Con el redondeo a 12 decimales (REV1-1) el consenso agrupado daba SHD 21 y F1 0.57. Con 10
decimales (REV2-1) da SHD 23 y F1 0.53, igual que sin redondeo. En ambos casos, con 853 filas
el SHD es 11. Que el resultado cambie con perturbaciones de 1e-12 confirma la sensibilidad de
BOSS a empates (sugerencia S1 del REVISOR).

### Validación independiente (VAL-1..6): extensiones del contrato

- **Esquema de la tabla 1.0 → 1.1.** Se añaden `pag_mark`, `posible_confusor` y
  `half_agreement`, después de `flags`. Por eso `test_discover_tabular_schema` comprueba ahora
  `schema_version == "1.1"`. Las columnas de §1.3 no cambian de significado.
- **`fdr=True`** (R14) pasa a podar el grafo: se eliminan las celdas de PCMCI+ con q-valor BH
  > `alpha`, en la corrida completa y en cada réplica. Antes solo cambiaba la columna
  `p_value`, porque tigramite no re-umbraliza el grafo. En tabular no aplica y se avisa.
- **Nuevos parámetros de `discover`** (no cambian ningún valor estadístico por defecto):
  - `latent_check=True`: FCI en tabular (p ≤ 100) o LPCMCI en series (p ≤ 30), sin voto.
  - `split_halves`: por defecto `True` en series. Repite las corridas completas en cada mitad.
  - `deseasonalize=False` y `season_period`.
  - Su coste añadido en series es de ~2 corridas completas por algoritmo, más LPCMCI.
- **Determinismo:** solo se evalúa si n − p ≥ 10. Con p ≥ n se avisa de la sub-identificación.
- **Diagnóstico de confusores (medido, 34 corridas tabulares con 15 % de ocultos, p de 10 a 60;
  `/tmp/eval_latent.csv`):**

  | Aristas del consenso | Total | Con `-->` | Señaladas | Señaladas entre las `-->` |
  |---|---|---|---|---|
  | Espurias por latente | 110 | 84 | 57 (52 %) | 47 de 84 (56 %) |
  | Verdaderas | 596 | 454 | 285 (48 %) | 270 de 454 (59 %) |

  En series (LPCMCI, caso `hidden` de 02_timeseries, 8 corridas): 4 de 11 aristas espurias por
  latente señaladas, frente a 32 de 79 verdaderas (41 %).

  La señal **no discrimina** entre espurias y verdaderas. FCI con muestras finitas marca `o->`
  en la mayoría de las aristas verdaderas, lo que es correcto: no puede descartar el confusor.
  Por eso se presenta como «no se puede descartar un confusor» y no como detección. En series
  (LPCMCI) la señal tampoco discrimina (cifras arriba).
- **FDR (VAL-8).** `fdr_method="fdr_bh"` de tigramite excluye los enlaces contemporáneos de la
  corrección. Por eso los q-valores se calculan con un BH propio sobre todos los enlaces
  probados (un representante por par contemporáneo; `bh_qvalues`, contrastado con
  `statsmodels.multipletests`). Con p = 60 y ruido AR(1) independiente
  (`08_repro_falsos_series.py`, `fdr=True`) las aristas falsas en consenso pasan de 16 a 1, y la
  que queda tiene estabilidad 0.50.
- **Propuesta de valor por defecto, no aplicada.** `fdr=True` en series conserva el 4 de 4 de
  la cadena tasa→crédito→inversión→producto (E5 y E6, 3 semillas cada uno) y elimina el atajo
  espurio. A8, A9 y A10 siguen en PASS (A10: de 2 a 1 arista cruzada). No se cambió el valor
  por defecto: falta medir la pérdida de potencia en series débiles (`strong_ac_moderado`) y
  en el Nivel B. Queda como propuesta para la SPEC v1.1.
- **Aviso de cambio de régimen.** Se emite si hay al menos max(2, ⌈0.2·p⌉) aristas que aparecen
  en ambas mitades pero no en el consenso completo. Calibrado con las 80 corridas de
  `02_timeseries.py`:

  | Caso | Corridas con aviso |
  |---|---|
  | `break_flip` | 8/8 |
  | `break_level` | 3/8 |
  | casos base | 0/16 |

  El criterio inicial, que usaba también `half_agreement < 0.5`, avisaba en 2–3 de 8 corridas
  de los casos base.

### REV4 (revisión de la iteración 4)

- **`posible_confusor` (booleano) se sustituye por `confusor_check`**, con los valores
  `descartado`, `indicado`, `no_descartado` y `no_evaluado`. El esquema pasa a la versión 1.2.
  Medición del revisor en tabular: la cola de FCI aparece en 0 de 66 aristas espurias por
  latente y en 47 de 267 verdaderas; `<->` en el 23 % de las espurias frente al 16 % de las
  verdaderas. En series no es fiable: LPCMCI marcó `-->` en 4 de 12 espurias. Si FCI no evaluó
  el par, el valor es `no_evaluado` y nunca se lee como «sin confusor». Siempre se emite un
  aviso general de suficiencia causal.
- **`q_value` es ahora una columna aparte.** `p_value` conserva el p nativo
  (`config["p_value_kind"]="p"`); con `fdr=True`, `q_value` lleva el q BH
  (`config["q_value_kind"]="q_bh"`).
- **Salvedad sobre el BH.** El BH sobre la `p_matrix` de PCMCI+ es un control **heurístico**:
  - esos p-valores no son válidos después de la selección;
  - la poda se hace después de orientar, así que una orientación puede apoyarse en aristas
    ya podadas.
- **Periodo estacional** decidido por el tipo de offset: minutos, horas, días y semanas dan
  None.
- **Identidades:** si una forma de la identidad tiene todos los coeficientes positivos pero no
  es una suma simple, se describe como «posible agregado» y se listan las otras formas.
- Los fallos del descubrimiento en una de las mitades se anotan en `warnings`.

### Addendum 01 (R36–R50): hipótesis rankeadas

- **Base y penalizaciones (R42).** El nivel base se calcula solo con las pruebas. Las
  penalizaciones de R43 se aplican una sola vez, como resta, y no bloquean además el nivel 3.
  Es la única lectura compatible con `test_flags_apply`, que inyecta cada bandera en una fila
  de nivel base 4.
- **Nula estacional (R40a).** Si se conoce el periodo estacional (índice mensual o trimestral,
  o `season_period`), la nula de la fuente no es un desfase circular arbitrario sino una
  **permutación de ciclos completos**, alineados en fase. El desfase arbitrario rompe la fase
  estacional y daba p = 0.01 a las aristas espurias contemporáneas de E4 (6 de 10 semillas con
  alguna arista replicada). Restringirlo a múltiplos del periodo deja solo unos 6 desfases
  posibles con T_C ≈ 110, una nula demasiado gruesa. Las aristas verdaderas rezagadas se
  conservan: H7 da el 100 % con nivel ≥ 2.
- **Informatividad del entorno en series (R39).** ANOVA y Levene se calculan sobre las
  innovaciones AR(τ) de la fuente (pre-blanqueo). Sobre la serie cruda, los bloques de una
  serie persistente «parecían informativos». Por eso la espuria de H5 llegaba al nivel 4 en
  3 de 5 semillas; con el pre-blanqueo, en 0 de 5 (`test_informative_prewhitened_ts`).
- **Entornos.** `environments="detect"` (ruptures, P1) no se implementó y da `ValueError`.
  Un str continuo con más de 20 niveles, o una Serie con el nombre de una variable analizada,
  da `ValueError` salvo que la variable esté en el tier 0. También se rechazan las etiquetas
  con más de n/20 niveles.
- **ICP completo (R41, P1).** Solo en tabular, con `causalicp` 0.1.1 (extra `[icp]`). En series
  `icp_parent` queda en NaN: no está definido cómo tratar los rezagos propios.
- **Generadores del banco H.**
  - **H6 y H9 usan `confirm_frac=0.7`.** Con 0.5, C empieza después del cambio de régimen
    (T/2), así que C no lo contiene y la invarianza no puede verlo por construcción.
  - **H8** usa una estructura fija con fuentes raíz (X0 y X1) cuyo ruido cambia por tercios.
    Con estructuras aleatorias casi todo objetivo es también fuente, y su mecanismo queda
    intervenido: ICP rechaza correctamente, y el 60 % de las aristas salía `no_invariante`.
  - El nivel H usa `n_bootstrap=20` para caber en 30 min.
  - H10 junta 8 celdas tabulares del validador (no el factorial completo).
  - La monotonía de H10 se evalúa por escenario.
- **R48 H4/H6: decisión del REVISOR (review_05 §2).** Son límites del método, no defectos.
  - **H4.** Los pisos originales (i) ≥ 0.50 y (iii) AUC ≥ 0.65 quedan como filas de **límite
    conocido**: son visibles en `report.md` («Límites conocidos») y no bloquean. El piso
    (ii) ≥ 0.70 sigue siendo P0. Guardianes P0 de no-empeoramiento: (i) ≥ 0.05,
    (ii) ≥ 0.65 y AUC ≥ 0.40. Medido: 0.13, 0.71 y 0.50.
  - **Contrafactual del revisor con `lingam.RCD`:** marca como confundidos el 59 % de los pares
    latentes frente al 33 % de las verdaderas (lift ≈ 1.8). Usarlo como tope bajaría (ii) por
    debajo de 0.70, así que queda como propuesta P2.
  - **H6.** El piso de 4/5 (≥ 80 %) queda como límite conocido.
    - **REV6-1: guardián recalibrado.** El guardián ≥ 3/5 no tenía margen: el revisor obtuvo
      2/5 y 2/5 con otras semillas.
    - Distribución medida (T = 500, `confirm_frac=0.7`, 20 semillas): éxito en las semillas
      0, 1, 3, 6, 7, 12, 14 y 19. Es decir, 8/20 (tasa ≈ 0.40) y 5/10 en las semillas 0–9.
    - Por bloques de 5 semillas: 3, 2, 2 y 1 (2 de los éxitos son vacíos, porque la espuria no
      fue candidata).
    - Con 5 semillas, el guardián ≥ 2/5 fallaría por azar con probabilidad ≈ 0.34, sin margen.
      Por eso H6 corre ahora **10 semillas** y su guardián P0 es **≥ 2/10**: con una tasa de
      0.4, P(X < 2) ≈ 0.05, y lo medido en las semillas fijas (5/10) deja un margen de 3.
    - El piso original sigue siendo ceil(0.8·n) = 8/10, como límite conocido.

    | Configuración | Resultado |
    |---|---|
    | `confirm_frac` 0.7, quiebre en T/2 | 3/5 |
    | `confirm_frac` 0.5, quiebre en 0.75·T | 3/5 (así que 0.7 no es ad hoc) |
    | **T = 1000** | **5/5** → caso positivo **H6b** (P0, ≥ 4/5) |

    La prueba focal (solo entorno × fuente) sube la potencia (de 3/8 a 5/8), pero rompe el
    tamaño: 5 de 40 verdaderas de H8 salen `no_invariante` y el tamaño pasa del 4 % al 8 %.
    Por eso se descartó y se mantiene la prueba completa, que es conservadora.
  - **Hallazgo.** En H6, semilla 2, la espuria llegó al **nivel 4** con bloques informativos
    (p = 0.008) por falta de potencia. Está documentado en el README.
- **Pisos de R48 que NO se cumplen (no se bajó ninguno):**
  - **H4 (confusor oculto tabular):**
    - (i) pares latentes con nivel ≤ 1: 0.13, piso 0.50;
    - (iii) AUC: 0.50, piso 0.65;
    - (ii) aristas verdaderas con nivel ≥ 2: 0.71, cumple.

    El diagnóstico FCI no discrimina: `indicado` es raro en los pares latentes y la marca
    `o->` aparece igual en las verdaderas. El piso venía de `logs_07`, que contaba `<->` **u**
    `o->` con FCI dentro del ensamble. No se reproduce con FCI de una sola corrida en
    `latent_check`.
  - **H6 (latente con cambio de varianza):** la espuria queda `no_invariante` con nivel ≤ 2 en
    3 de 5 semillas, con piso 4. Cuando la varianza del latente domina a la del ruido, el
    coeficiente de la regresión espuria apenas cambia entre entornos y la prueba de Chow y
    Levene no tiene potencia. Es una limitación de la invarianza por arista.
  - Ninguno de los dos se ajustó: requieren decisión del REVISOR.
- **Lo que el piloto ya mostraba y se confirma (R50).** El confusor oculto con rezago sobrevive
  a la replicación y a los placebos en el 92 % de los casos (piloto) y en 3 de 5 semillas de
  H5. El nivel de evidencia no lo resuelve sin entornos que perturben al latente o sin medir
  la variable.

### VALF (iteración 7): respuesta al informe de validación final

- **VALF-1 (F13).** `generate_hypotheses` aplica el presupuesto de rezagos con el T total
  (`lag_budget_T`), no con el de D. Si `tau_max` pedido se reduce, se avisa con el valor pedido
  y el aplicado.
- **VALF-2 (F14). `desacuerdo_mitades` pasa de penalización a información.** Medido sobre los
  escenarios de series del validador (`iter/val7/mitades_wip.csv`,
  `iter/val7/tools/analiza_mitades.py`), con `half_agreement < 0.5`:

  | Grupo | Correctas marcadas | Incorrectas marcadas |
  |---|---|---|
  | Todos sin quiebre | 21/107 (20 %) | 20/49 (41 %) |
  | Caso realista p = 32 (R_*) | 17/39 (44 %) | 14/23 (61 %) |
  | Escenarios del validador 10 (S_base, S_ocultos, E_*) | 4/68 (6 %) | 6/26 (23 %) |

  Restar un nivel castigaba a una de cada cinco hipótesis correctas (casi la mitad en el caso
  realista) por poca potencia en una mitad. La variante que exigía además una prueba de
  heterogeneidad entre mitades (`half_het_p < 0.05`) no discrimina: 2/107 (2 %) frente a 1/49
  (2 %), y no se incorporó. La bandera se conserva en `flags` y en el texto («informativo, no
  resta nivel»).
- **VALF-3 (F15). LPCMCI local con p > `max_vars_full` en series.** Antes el diagnóstico se
  omitía y todas las aristas quedaban `no_evaluado`. Ahora se corre LPCMCI solo sobre las
  variables con aristas en el consenso (una corrida si son ≤ `max_vars_full`; si no, una por
  vecindario de cada arista: {s, t} y sus adyacentes de mayor `adjacency_freq`). Limitación
  declarada en el aviso: las variables excluidas no cuentan como posibles confusores. Coste
  medido por el revisor: 21 s con p = 40.
- **REV7-3. `no_descartado` del LPCMCI local solo informa.** VALF-3 activaba, sin declararlo, la
  penalización `posible_confusor` con p > 30. En el caso realista (R_*) marcaba 15/39 correctas
  frente a 11/23 incorrectas, peor que `desacuerdo_mitades`. Decisión del gerente (opción (b) del
  revisor): en modo `lpcmci_local` la bandera es `posible_confusor_local`, informativa. Con el
  diagnóstico completo (p ≤ 30) la penalización no cambia. `x-x` cuenta como `no_descartado`.
- **F1b (`descartado` engañoso en series): solo documentación.** El README ya no da la cifra
  0/66 y reporta las tasas del validador final (tabular 5/112; series 3 de 4). `descartado` no
  sube el nivel de evidencia (con el diagnóstico completo solo `no_descartado` resta; con el diagnóstico local ninguna marca resta, REV7-3), así que el riesgo es de lectura. La
  corrección de fondo es el eje C del rediseño (iteración 8), que sustituye a `confusor_check`.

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

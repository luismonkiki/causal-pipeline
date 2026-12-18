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

### Iteración 8a (rediseño: R51, R57, R53, R54, R65, R52′)

Especificación: `work/theory/REDISENO_PIPELINE.md` §1, §4, §5.1 e INFORME_TEORICO addendum 02.
`work/theory/VERIFICACION_IT8.md` **no existía** al fijar los umbrales de la guardia: se
eligieron con simulación propia (`runs/it8a/sim_guard*.py`, `sim_confirm.py`).

**Qué cambió (esquema `hyp-2.0`).**

- **R52′.** La escalera 0–4 deja de ordenar y clasificar. Nuevas columnas: `clase` (1–5),
  `clase_label`, `eje_A`, `eje_B`, `eje_C`, `dep_p`/`dep_q` (eje A), `dep_p_factores`/
  `dep_q_factores`, `effect_factores`. `rank_evidence` ordena por clase (§4).
  `evidence_level`/`evidence_label`/`evidence_reasons` quedan **un ciclo** como columnas
  deprecadas con la definición de hyp-1.0 congelada (p bilateral del diseño de R37, sin
  intersección-unión ni factores, y el adelanto como puerta del nivel 3). Motivo: los P0 del
  banco H se definen sobre esa columna; congelarla los mantiene comparables hasta el banco H2.
- **Eje A.** p unilateral Φ̄(σ·z) con σ = signo del coeficiente en D (mismo diseño, D con la
  misma transformación que C); intersección-unión (R57); BY sobre la familia de candidatas que
  no son artefacto. `artefacto[...]` = `deterministic`, `prior_violation` o
  `estacionalidad_comun` (§1.1: «determinista, estacional, prior»). **Desviación:** el placebo
  de desfase no entra en el eje A (§1.1 no lo lista; R52 antiguo lo metía en un max dentro de
  BY, y con `n_placebo = 99` su p mínimo 0.01 haría el eje A casi inalcanzable con ≥ 20
  candidatas). Sigue en `placebo_shift_p` y en la columna deprecada.
- **Eje C (solo P0).** Con F1: `descartada[factores]` si la arista replicada sobrevive al
  ajuste (BY sobre `dep_p_factores` en la misma familia), `indicada[factores]` si no; sin F1,
  `no_distinguible`. No hay otras fuentes (R68–R71 son P1). Las banderas de D
  (`bidireccional_pag`, `posible_confusor`) no entran en el eje C.
- **Clases.** Primera regla que se cumple en el orden 5 (A ≠ replicada) → 2 (C = indicada) →
  4 (B = ninguna) → 1 (C = descartada) → 3. Con A = replicada, B = ninguna y C = indicada gana
  la clase 2 (las reglas de §1.2 se solapan ahí). `test_classes_table` tiene las 18
  combinaciones 3 (A) × 2 (B con/sin base) × 3 (C) más 4 filas con otras bases de B: la
  especificación dice «16 combinaciones», que no corresponde a ningún producto de los
  cardinales de los ejes.
- **R51.** `direction_basis`: `lingam` si algún algoritmo de la familia LiNGAM apoya la
  arista (`algorithms`), `cpdag` en el resto de las `-->` contemporáneas, `prior` con
  `required`/`oriented_by_prior`. Para `o->` el texto no usa la flecha (R51 pedía «s → t o
  causa común», incompatible con su propio test, que prohíbe «→» en toda fila no `-->`); dice
  «dirección no identificada; o bien una causa la otra, o bien hay causa común».
- **R57.** `test_collider_misoriented` usa 20 semillas y ≥ 17/20 en vez de 10 y ≥ 9/10: bajo
  la lógica correcta p_conf es el p de una nula verdadera, P(p ≥ 0.05) = 0.95 por semilla, y
  «≥ 9/10» falla por azar con probabilidad 0.09 (medido con las semillas 0–29: 26/30).
- **R53.** `reverse_granger_p` (= `placebo_lead_p`); la bandera `retroalimentacion_o_confusor`
  pasa a `retroalimentacion` (solo informa). `firma_simetrica` (§4.2c): Granger inversa con
  p < 0.05 y |ρ| > 0.3 entre las innovaciones VAR(τ) de s y t en D; baja un puesto dentro de
  la clase.
- **R54.** Fórmulas cerradas de Cinelli y Hazlett en `causal_pipeline/sensitivity.py`; los 7
  valores de referencia de PySensemakr 0.0.8 se reproducen a < 1e-6 (`test_sensitivity_golden`).
  La rama f_q > 1/f_c de RV_{q,α}, que ninguna referencia toca, se verifica con un caso
  calculado a mano (t = 60, gl = 100) y la referencia del confusor con statsmodels. La
  sensibilidad usa el diseño final (con factores si F1 está disponible). `p_R54` no se calcula
  (servía a la escalera R52 antigua).
- **R65.** `causal_pipeline/factors.py`. Desviaciones respecto de §5.1:
  1. **Ahn–Horenstein sin el autovalor ficticio μ₀** (k ≥ 1 siempre en niveles): con μ₀, k = 4
     cargadas en p = 30 casi nunca se detecta; la existencia del factor la decide la guardia.
     Bai–Ng IC_p2 se calcula y se usa si la razón de AH no es finita. F1 exige p ≥ 10.
  2. **Guardia corregida** (la de §5.1, «VAR(1), razón > 1.5», no protege al hub con rezago 2:
     1.0 de falsos factores en la tabla siguiente, columna VAR(1)). Se usa VAR(τ) con
     τ = `tau_max` efectivo (≥ 1), razón ER > **1.3** y la **serie dominante**: si
     |corr(factor de innovaciones, u_j)| ≥ **0.75** y las innovaciones de las demás series
     cargadas (|corr| ≥ 0.3) quedan esféricas tras quitarles u_j (Bartlett, p > **0.001**),
     el factor es un hub observado. Ni la correlación sola ni la esfericidad sola bastan: un
     latente con cargas fuertes tiene |corr| 0.90–0.95 con alguna serie (como el hub), y la
     esfericidad «cruda» rechaza en ~45 % de las nulas por la selección de series cargadas.
  3. **Puntajes por arista:** F(t) se calcula sin t ni sus hijos contemporáneos de D (si no,
     Z contiene una combinación del propio objetivo: con k = 4 la arista verdadera X25 → X3 se
     atenúa a 0.64–0.72 de su valor, `test_factor_scores_exclude_target`); F(t−1)…F(t−τ) con
     todas las cargas (t(t−k) ya está en Z). Incluir a s en F(t) es lo que permite k = 4:
     excluir s y t de todo el factor dejaba 0.36 de espurias replicadas con k = 4.
  4. **`discover` no recibe los factores como tier 0.** El mecanismo existe
     (`PriorKnowledge.tiers`, por defecto solo en rezago 0), pero (a) la clase 2 se define
     como «se replica sin factores y no con ellos», que exige que la espuria siga siendo
     candidata; con factores en E3 desaparecería antes de C y el «factor común descubierto»
     no se vería nunca; (b) habría que añadir columnas F a `res.variables` y a C antes de
     confirmar. Los factores están solo en la confirmación. Pendiente de decisión del teórico.

**Simulación de la guardia** (`runs/it8a/sim_guard.py 60`, `sim_guard2.py`; p = 30, T = 1000,
D = primeras 500, τ = 2, ruido t5; 60 réplicas por fila; hub X0 → X1..X9 con ±U(0.4, 0.8);
latente AR(0.8) con cargas ±U(0.5, 1.0), «fuerte» ±U(1.5, 2.5)):

| Caso | ER innovaciones (mediana; q10–q90) | máx \|corr\| (mediana) | Esfericidad p ≤ 0.001 | k > 0 con la guardia | k > 0 con VAR(1) |
|---|---|---|---|---|---|
| AR(1) independientes | 1.07 (1.05–1.10) | 0.49 | 0.03 | 0/60 | 0/60 |
| Hub, rezago 0 | 2.75 (2.43–3.04) | 0.92 | 0.00 | **0/60** | 0/60 |
| Hub débil ±U(0.2, 0.4), rezago 0 | mín 1.37 | mín 0.80 | 0.00 | — (dominado) | — |
| Hub, rezago 1 | 1.07 (1.05–1.11) | 0.48 | 0.02 | **0/60** | 0/60 |
| Hub, rezago 2 | 1.07 (1.05–1.11) | 0.48 | 0.03 | **0/60** | **60/60** |
| Latente k = 2 | 1.10 (1.06–1.17) | 0.69 | 0.05 | 0/60 | 0/60 |
| Latente k = 4 | 1.57 (1.40–1.69); mín 1.36 | 0.78 | 1.00 | **60/60** | 60/60 |
| Latente k = 4, cargas fuertes | 2.37 | 0.93 | 1.00 | 60/60 | 60/60 |
| Latente k = 10 | 3.11 (2.75–3.44) | 0.76 | 1.00 | 60/60 | 60/60 |
| Latente k = 10, cargas fuertes | 5.86 | 0.93 | 1.00 | 60/60 | 60/60 |
| Latente k = 20 | 5.94 | 0.75 | — | 60/60 | 60/60 |

Lectura: con la razón de §5.1 (1.5) el latente k = 4 solo se detecta en ~60 % (mediana 1.57);
el máximo de las nulas es 1.14 y el del latente k = 2 1.22, de ahí 1.3.

**Tasas en la confirmación** (`runs/it8a/sim_confirm.py 20`; MCI con padres observados
oráculo, BY sobre las aristas probadas; «replicada» = clase 1 o 3):

| Caso | Sin factores | Factores con guardia | Factores sin guardia |
|---|---|---|---|
| Latente k = 10: espurias entre cargadas (90 por réplica) | 0.956 | **0.001** | 0.001 |
| Latente k = 10: verdaderas (X21 → X20, X0 → X22) | 1.00 | **1.00** | 1.00 |
| Latente k = 4: espurias (12 por réplica) | 0.975 | **0.050** | 0.050 |
| Latente k = 4: verdaderas | 1.00 | **1.00** | 1.00 |
| Hub rezago 0: aristas del hub | 1.00 | **1.00** (clase 3) | 0.98 (mín 0.89; clase 1 bajo un latente falso) |
| Hub rezago 1 | 1.00 | **1.00** (clase 3) | 0.99 (mín 0.89) |
| Hub rezago 2 | 1.00 | **1.00** (clase 3) | 1.00 (clase 1) |

Con los puntajes por arista (punto 3) el hub sobrevive casi siempre aun sin guardia; lo que
la guardia evita es declarar `descartada[factores]` (clase 1) por un factor que no existe. Por
eso `test_factor_hub_guard` exige además k = 0 y clase 3. Las cifras de §2.1 (0.12 y 0.09 con
factor; 0.08 del hub sin guardia) no se reproducen exactamente porque los scripts r02b/r03b no
se recuperaron y aquí F(t) excluye al objetivo.

**Mutantes** (`runs/it8a/mutants.py`, `tests/test_redesign.py`): 21 de 22 mueren. Sobrevive
M20 (quitar F(t−1)…F(t−τ) y dejar solo F(t)): con los DGP de §2.1 el confusor de
s(t−ℓ) → t(t) queda bloqueado por F(t) y los rezagos propios, y los factores rezagados no
cambian ninguna tasa medible. Se conservan porque §5.1 los pide.

### Correcciones tras la revisión de 8a (`work/iter/review_08a.md`)

Scripts y salidas: `runs/it8a_fix/`. Los escenarios «teo» son el DGP del teórico
(`r_factor_common.simulate`, portado a `hgen.factor_mixed`), corridos con el script del revisor
`r8a_guard_theorist_dgp.py` sobre el paquete (padres oráculo, q = 0.05, τ = 2, R = 40).

- **B1 (factor usado = factor validado).** Las cargas salen de los factores de las
  **innovaciones** VAR(τ) que pasan la guardia (antes: PC de niveles `V[:, :k]`), y un factor
  observado se **salta** (`continue`) en lugar de cortar (`k = j; break`). La exclusión por
  arista quita filas de esas cargas, sin reestimar. **Desviación respecto del prototipo del
  revisor:** las cargas se restringen a las series *cargadas* en el factor (|corr| ≥ 0.3; el
  resto vale 0). Con todas las filas, una fuente s no cargada recibe carga de ruido a través de
  su hijo contemporáneo t cargado y F(t) la contiene: el efecto verdadero X25(t) → X3 se
  atenuaba a 0.73 (8 semillas; `test_factor_scores_exclude_target` exige ≥ 0.85); con la
  restricción, 0.93 (rezago 1: 0.94).

  | Escenario (teo, R = 40) | Antes: espurias 1/3 (clase 1) | Prototipo | Ahora |
  |---|---|---|---|
  | Mixto ℓ=2, b=.8, k=4 | 0.89 (0.89) | 0.10 | **0.06 (0.02)** |
  | Mixto ℓ=0, b=.8, k=10 | 0.58 (F1 usado 0.38) | 0.03 | **0.06 (0.04)**, F1 usado 0.98 |
  | Mixto ℓ=0, b=.5, k=10 | 0.13 | 0.02 | 0.00 |
  | Mixto ℓ=2, b=.5, k=10 | 0.04 | 0.00 | 0.00 |
  | Latente k=4 | 0.18 | 0.08 | 0.02 |
  | Latente k=10, cargas dinámicas | 0.24 | 0.12 | 0.12 |
  | Proxy λ=1.5, k=4 | 0.23 | 0.19 | 0.18 (clase 1: 0.16) |
  | Proxy λ=2, k=10 | 0.04 | — | 0.14 (clase 1: 0.03; F1 usado 0.88, ver M2) |

  Hubs (rezago 0/1/2, b = .3/.5/.8, 4 o 9 hijos): F1 usado 0.00 y aristas del hub en
  clases 1/3: 1.00. Verdaderas E1–E5: 1.00 en todos los escenarios. DGP del programador
  (`--coder`, R = 20): k = 4: 0.02; k = 10: 0.00; hubs sin cambio. `r8a_mixed_diag.py 40`:
  mixto ℓ=2, b=.8, k=4 ⇒ espurias en clase 1 **0.02** (antes 0.89).
- **M1 (decisión del gerente, pendiente de confirmación del teórico).** Con F1, el eje A usa
  `dep_p_A` = min(1, 2·min(p_sin, p_con)) antes de BY (columna nueva `dep_p_A`; `dep_q` es su
  q). Un diseño «rechaza» si min(1, 2·p) ≤ q·R/(m·c_m), el umbral de BY del eje A. Rechaza el
  diseño con factores (solo o con el otro) ⇒ `descartada[factores]`; solo el diseño sin
  factores ⇒ `indicada[factores]`. Sin F1 nada cambia (`dep_p_A` = `dep_p`). Latente k = 20
  (`r8a_masked_true.py`): verdaderas en clase 5 **0/200** (antes 32/200). FDR:
  `test_fdr_axis_A_two_designs` (500 réplicas, z de los dos diseños con correlación 0.8) y
  pares nulos en clases 1/3 ≤ 0.03 en todos los escenarios teo. `dep_q_factores` queda como
  información (BY del diseño con factores solo).
- **M2 (cadenas observadas).** La decisión del gerente («selección hacia delante de hasta 3
  innovaciones observadas; R² ≥ 0.75 del factor ⇒ observado») **no separa** cadenas de
  latentes (`runs/it8a_fix/sim_obsset.py 20`):
  - leída literalmente (R² del factor completo), mata a todos los latentes: R² mediano 0.80–0.97
    en k = 4, 10, 20 (un componente principal es casi una combinación de pocas series cuando el
    latente carga en pocas);
  - con el factor calculado sin S, los latentes llegan a 0.76 (k = 20, proxy, cargas fuertes)
    y la cadena c = 0.7 baja a 0.53: ningún umbral deja F1 usado ≤ 0.10 en la cadena sin
    quitar el latente k = 10 (máx 0.71).

  Se implementó en su lugar un criterio de **conjunto observado** con el mismo propósito:
  entre las series cargadas del factor, fracción de pares (|ρ_ab| ≥ 0.2) cuya correlación
  anula una sola serie observada m (min_m |ρ_ab·m|/|ρ_ab| ≤ 0.25). Un latente con indicadores
  ruidosos no anula ningún par (ρ_ab·m/ρ_ab ≈ 1 − l_m² > 0.5); una cadena o un hub anulan casi
  todos los no adyacentes. Fracción (`sim_sep.py 20`): latentes k = 4/10/20, dinámicos y
  fuertes ≤ 0.17 (k = 4 solo tiene 6 pares); proxy λ = 2: 0.04–0.42; cadenas c = 0.7:
  0.43–0.74; c = 0.9: ≥ 0.78; c = 0.5: 0.00–0.47. Umbral **0.40** (≥ 3 pares), elegido con
  `sim_used.py 40` (F1 usado):

  | Escenario | sin criterio | 0.30 | **0.40** | 0.50 |
  |---|---|---|---|---|
  | Cadena c=.7, L=12, tabular / series ℓ=0 | 1.00 / 1.00 | 0.00 / 0.00 | **0.00 / 0.00** | 0.12 / 0.05 |
  | Cadena c=.7, L=20, tabular | 1.00 | 0.07 | 0.12 | 0.28 |
  | Cadena c=.5, L=12, tabular / series | 0.95 / 0.93 | 0.30 / 0.28 | 0.70 / 0.55 | 0.95 / 0.93 |
  | Latente k=4 / 10 / 20 / dinámico (teo y programador) | 1.00 | 1.00 | 1.00 | 1.00 |
  | Proxy λ=2, k=10 | 1.00 | 0.57 | 0.85 | 0.97 |
  | Mixto ℓ=0, b=.8, k=10 | 1.00 | 0.78 | 0.97 | 1.00 |
  | Hubs y AR(1) independientes | 0.00 | 0.00 | 0.00 | 0.00 |

  `test_factor_chain_no_f1` (tabular y series, 10 semillas): F1 usado 0/10. **Riesgo que
  queda:** cadenas débiles (c = 0.5) siguen produciendo F1 en 0.55–0.70 y sus aristas pueden
  llegar a la clase 1; por eso el supuesto de la clase 1 por factores dice ahora «el latente es
  pervasivo y queda capturado por los factores; el factor no es una cadena de series
  observadas». Con el proxy λ = 2 se pierde F1 en 0.15 de las corridas (las espurias van a la
  clase 3, no a la 1: pérdida de potencia, no de seguridad). Necesita confirmación del gerente
  y del teórico (cambia el método decidido).
- **M3.** `test_axis_A_sign_from_D`: efecto +0.5 en D y −0.5 en C ⇒ `no_replicada`, clase 5.
- **L1.** Tests nuevos: `test_sphericity_alpha_weak_hub` (hub ±U(0.2, 0.4), ℓ = 0, 20
  semillas: k = 0 en 20/20 con α = 0.001 y 18/20 con 0.05; es rápido, no lento),
  `test_adjusted_estimate_negative_beta`, `test_symmetric_signature_negative_rho` (ρ = −0.5),
  `test_symmetric_signature_needs_reverse_granger` (ρ = 0.5 sin retroalimentación) y
  `test_deprecated_ladder_frozen` (`confirm_q` = BY de `confirm_p` bilateral y niveles y q de
  un caso fijo, ejecutado sobre HEAD 144f260: idénticos).
- **L2.** Docstrings de `factors.py` alineadas: Bartlett «no se rechaza a 0.001»; F(t) sin t
  ni sus descendientes contemporáneos (s sí entra); cargas de innovaciones.
- **L3.** Las columnas de factor se llaman `F{m}*` / `F{m}*(t−ℓ)`; los puntajes de factor no
  son candidatos a `bench_var` (R54: covariable observada).
- **L4.** `factor_exclusion` excluye el cierre transitivo de los descendientes
  contemporáneos de t.
- **L5.** `test_column_order_invariance` (series con PCMCI+ y tabular con PC + DirectLiNGAM) y
  `test_reverse_granger_equivalence`. En este último, el paquete expresa los p con Fisher-z
  (no con la F de Wald); el test comprueba la identidad de Sims con esa misma transformación:
  el p de t(t) en la regresión inversa de s(t+1) es igual a `reverse_granger_p` (< 1e-8).
- **L6.** `direction_basis = lingam` solo si el grafo de algún LiNGAM en D orienta la arista
  como la tabla agregada (`lingam_orientation_agrees`); sin grafos por algoritmo (D falso de
  los tests) se conserva el criterio por apoyo.
- **L7 (pendiente, P1).** El mutante M20 (quitar F(t−1)…F(t−τ)) sigue vivo; debe probarse con
  cargas dinámicas cuando se aborde la alineación por rezago del teórico. Con k = 10 dinámico
  el paquete deja ahora 0.12 de espurias en clases 1/3.

### Iteración 8b (rediseño: R66, R67, R64′, banco H2)

Especificación: `work/theory/REDISENO_PIPELINE.md` §1.2–1.3, §3, §4.4–4.5, §5 (E0, E7, E8),
§5.1 (R64′, R66, R67), §6 (H2) y `REDISENO_SECCION8.md` (auditoría de supuestos).

**Qué cambió.**

- **R66 (E0, `causal_pipeline/idmap.py`).** `result.id_map` (esquema `id_map-1.0`) y un bloque
  en `summary()`: F1–F9 con estado `disponible` / `no disponible` / `no evaluada` y razón.
  F1 = factor (k̂ de R65 y su guardia); F2 = no gaussianidad; F3 = quiebre; F4 = entornos
  (solo `disponible` si el usuario dio columna de entorno o de unidad; los entornos
  automáticos por tiempo no cuentan); F5 = anclas: **no evaluada** («P1, R71»; la API no
  admite anclas exógenas declaradas; se menciona el tier 0 del prior si existe); F6–F9 =
  no evaluada (P2). Raíz unitaria y estacionalidad se copian de los diagnósticos existentes.
  - **F2.** Residuos de cada variable sobre las demás y τ rezagos (mismo instante y pasado),
    calculados a la vez con la inversa de la matriz de Gram (idéntico a 30 `lstsq`, 10× más
    rápido). IC bootstrap **normal** (B = 200) de asimetría y curtosis en exceso, nivel
    1 − 0.05/(2p) (Bonferroni sobre variables y los dos momentos). `disponible` si algún IC
    excluye 0. Medido: gaussiano, falsa detección 0.02 por corrida; Laplace n = 500, 0.64 por
    variable.
  - **F3.** CUSUM de cuadrados de Inclán–Tiao con la corrección por curtosis κ₁
    (Sansó, Aragó y Carrión 2004): B_k = (C_k − (k/T)C_T)/√(T(η̂₄ − σ̂⁴)), p de la
    distribución de Kolmogorov (`kstwobign`), sobre residuos AR(τ) de cada serie, con un recorte
    del 5 % en cada extremo para la fecha y Bonferroni entre series. Tamaño medido (Laplace,
    sin quiebre): 0.014 (T = 300) y 0.032 (T = 500) frente a 0.31/0.39 sin corrección;
    gaussiano 0.052. Potencia (varianza ×3 en t = 300): 0.965; fecha a ±50 en 0.945. En modo
    tabular F3 es `no evaluada`.
  - **Desviación:** el mapa se calcula sobre la muestra completa transformada (D ∪ C), no solo
    sobre D. Es descriptivo: no entra en ninguna prueba ni en la clase.
- **R67 (E7, `causal_pipeline/plan.py`).** Columna `plan_medicion` (clases 1–3; desde 8b también la 4, ver «Guardia de factores (8b)») y `plan.json`
  (esquema `plan-1.0`, escrito por la CLI junto a `hypotheses.csv`). Puntos implementados:
  (1) perfil del confusor con RV y comparación con la covariable de referencia (nueva
  columna `k_bench`: cuántas veces más fuerte que la referencia tendría que ser el confusor
  para anular el efecto; bisección sobre las cotas de Cinelli–Hazlett; sin puntajes de
  factor); (2) huella del factor: series con |carga| > 0.3 (correlación entre puntaje e
  innovación), fechas de los 5 mayores choques |f_t| > 3σ y, si se pasa `domains`,
  correlación media con cada dominio; (4) entorno con
  n_r = 2(z₀.₉₇₅ + z₀.₈)² σ²_β/Δβ², Δβ = |β|(1 − 1/ρ_v), ρ_v = 2, σ²_β = n·se²;
  (6) panel. Los puntos 3 y 5 solo como texto cuando aplican (5: si hay tier 0). Las aristas
  de clase 2 se asignan al factor que más carga en ambos extremos (`aristas_explicadas`).
- **R64′.** Columnas nuevas `ejes`, `k_bench`, `supuestos`, `plan_medicion`. Salidas
  separadas `hypotheses_causales.csv` (clases 1 y 3), `factores_comunes.csv` (una fila por
  factor), `asociaciones.csv` (clase 4) mediante `HypothesisResult.write_outputs()`; lista corta
  de §4.5 en `summary()`. README: sección «Qué promete y qué no».
  - **`supuestos`.** Fichas por fila según §8.4 (`markov`, `fidelidad`, `aciclico_contemp`,
    `sin_confusor_dado[…]`, `ruido_blanco` (Ljung–Box), `linealidad` (RESET),
    `estacionariedad`, `mecanismo_estable` (clase 1, series), `solapamiento`, `sin_seleccion`
    (> 20 % de ceros), `sin_error_medicion`, `escala_muestreo`, `alternativas`). **Desviación:**
    los avisos (`ruido_blanco=falla`, `linealidad=falla`…) **no cambian la clase** (§8.5 punto
    1 queda pendiente para el teórico); solo se imprimen.
- **Guardia de positividad (nueva, §8.3.8).** Si el R² de s sobre Z ∪ F(t) es ≥ 0.99,
  `dep_p_factores` = NaN y bandera `sin_solapamiento_factores`: el diseño con factores no
  informa. Motivo: en HF1 la exclusión de t y sus descendientes contemporáneos podía dejar
  F(t) igual a una combinación de s y otra columna de Z; su p era ruido numérico y daba clase 1
  espuria (X8 → X5). `test_factor_positivity_guard`.
- `sensitivity.partial_r2_bounds` devuelve NaN cuando el R² parcial de la referencia es ≥ 1
  (antes `ZeroDivisionError` en HF1).
- `generate_hypotheses(..., domains=None)`: solo descriptivo (huella del factor por dominio).

**Banco H2 (`causal-pipeline bench --level H2`, `benchmarks/level_h2.py`).**

- P0: HF1, HF2, HF3, HN2, HR1 y H10′. Registrados como `SKIP` con su motivo: HN1 (R68), HB1 y
  HB2 (R69), HP1 (R70), HA1 (R71).
- **H10′ (regla de Luis).** Agrupa las aristas de H2 y las de H1–H9 (las corre si no están en
  memoria). Si la clase 1 tiene < 5 relaciones en total ⇒ `NO_EVALUABLE`, que es estado
  bloqueante: `--strict` sale con código ≠ 0 e imprime «BLOQUEA (--strict)». Con ≥ 5:
  precisión de la clase 1 ≥ 0.90 y fracción de espurias por latente que caen en la clase 1
  ≤ 0.10. Nunca un NaN que pase (`test_h10p_no_evaluable_blocks_strict`).
- **Desviaciones de ejecución (para caber en ~25 min con 2 núcleos):** `latent_check=False` y
  `split_halves=False` (solo afectan columnas informativas o deprecadas); `n_bootstrap` = 20
  (5 con p ≥ 30); 2 procesos (`CAUSAL_H2_WORKERS`).
- **IT8b-1/2 (Windows).** Todas las lecturas y escrituras de texto llevan `encoding="utf-8"` (regla
  ruff PLW1514, preview explícito) y la CLI fuerza stdout/stderr a UTF-8: sin esto, 11 pruebas y
  `--help` fallaban en Windows sin `PYTHONUTF8=1`.
- **IT8b-3 (H10′, decisiones de Luis).** NO_EVALUABLE si falla o no corre cualquier caso de origen,
  si la clase 1 tiene < 5 relaciones o si no hay espurias por latente. Correcta = existe y con la
  dirección (y el rezago, en series) correctos; H4 contaba pares adyacentes sin dirección y se
  corrigió. La precisión por solo existencia se reporta como INFO (no P0). Una espuria por latente
  nunca es un par conectado en la verdad.
- **IT8b-4 (`hyp-2.1`).** Columnas `supuestos_requeridos` y `diagnosticos_fallidos`, derivadas de
  `supuestos`, para cumplir la skill de auditoría de supuestos sin cambiar el formato de §8.4.
- **IT8b-5 (§8.5-1) e IT8b-6 (§8.5-3), aprobados por Luis.** La compuerta de la clase 1 usa los
  tokens de `supuestos` calculados como si la fila fuera de clase 1. Cualquier `aviso` o `falla`
  bloquea, porque la triangulación (F1–F5) no está implementada (opción estricta). `hub_observado`
  no bloquea: ya entra en la guardia d2. Destino: clase 4 con `ruido_blanco`, `estacionariedad` o
  `sin_seleccion`, y clase 3 con el resto (§8.2, «dirección de la contaminación»). La clase 2 pide
  RESET y HSIC (gamma de Gretton 2008, submuestra equiespaciada de 500) en p ≥ 0.05, y CUSUM-κ en
  p ≥ 0.05. Cada prueba va a 0.05 sin corregir: con tres pruebas, una relación con confusor real
  pierde la clase 2 con probabilidad de hasta ~0.14 aunque nada avise de verdad. Es la opción
  estricta (menos clase 2 falsa a cambio de menos clase 2 verdadera). La `linealidad` de
  `supuestos` incluye ahora HSIC.
- **Interpretaciones de §6:** HF2 usa el generador `hub_var` de 8a con su rezago por defecto (1); §6 no
  fija el rezago y el rezago 0 ya lo cubre `test_factor_hub_guard`; HF1 exige el factor con ≥ 8 de 10
  cargadas en 5/5 semillas; HN2 = pares gaussianos (confusor, causa directa, cadena) más el SCM
  tabular p = 30 gaussiano con latentes 0.15; HR1 = `realistic32` (port verificado de
  `validation/11_descubrimiento.py`, semillas 0–1 × configuraciones A/B/C = 6 corridas, con
  `domains`); «ninguna espuria del latente entre las 5 primeras de la clase 1».
- Cifras (código 0543fb0, PYTHONHASHSEED = 0, 1 y 12345 con salidas idénticas; reportes en
  `informes/validation/it8b/` del respaldo, informe en `informes/iter/informe_08b.md`):
  - Banco A: 24/24 PASS. Banco H: 23 PASS y 3 FAIL no P0 (H4 ×2 y H6, límites ya conocidos).
  - **Banco H2: dos P0 sin cumplir. No se bajó ningún piso.**
    - **H10′ = 0.60 < 0.90.** La clase 1 tiene 35 relaciones (HF1: 22, H4: 13) y 21 son correctas;
      ninguna de las 14 incorrectas es una dirección invertida (por solo existencia también da
      0.60). En HF1, 10 de las 22 de clase 1 son espurias entre series cargadas por el factor:
      la guardia de factores no las separa (el riesgo abierto de 8a, vuelta 9). Sin HF1, 11/13 =
      0.85 seguiría bajo el piso. Espurias por latente en la clase 1: 11/239 = 0.046 (≤ 0.10, PASS).
    - **HF3 = 4/5 < 5/5.** En 4 semillas la espuria Xa(t−1)→Xb queda en la clase 3 con un plan
      que nombra RV y entorno; en la quinta ni siquiera es candidata. El piso exige 5/5.
    - HF1, HF2, HN2 y HR1 cumplen. HN1, HB1, HB2, HP1 y HA1 siguen en SKIP (no P0; R68–R71).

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

## Guardia de factores (8b)

- **IT8b-11 (`factors.FactorModel.proxy_residual_corr`, `hypotheses.one_sided_p`).** Si el rezago es 0 y s y t cargan en un factor usado, el diseño con factores prueba σ·ρ ≤ max(0, σ·r₀). r₀ es la correlación parcial analítica de (s, t) dado F, bajo Σ = ΛΛᵀ + Ψ en las innovaciones (ejes principales por factor), con los mismos pesos y exclusiones que F(t). Motivo: sin t ni sus descendientes contemporáneos, F(t) es un proxy ruidoso y deja confusión residual. Esto llevó H10′ de 0.60 a 0.83. Con rezago ≥ 1 no se aplica (r₀ = 0).
- **IT8b-12 (`hypotheses._axes`).** `descartada[factores]` exige que rechacen los dos diseños. Si solo rechaza el diseño con factores, el eje C queda en `no_distinguible[solo_con_factores]` (clase 3). Con esto H10′ llega a 0.909 (20/22).
- **IT8b-13 (`plan.row_plan`, caso HF3).** La clase 4 lleva plan de medición marcado «sin dirección», con el entorno pedido para las dos series. HF3 cuenta el par latente con cualquier rezago, en la clase 3 o 4, con plan RV + entorno. El motivo es que la espuria no tiene un rezago verdadero (L es AR). Si el par no es candidato, la semilla falla. La métrica se renombró a `seeds_class34_plan_rv_entorno`. Lo aprobó Luis el 2026-12-16.

## Iteración 9 (Fase 0 de TEORIA.md)

- **IT9-0.** El banco H2 corre en paralelo las fuentes H de H10′, HF3 y los pares de HN2. Por defecto usa 3/4 de los núcleos lógicos (`CAUSAL_H2_WORKERS`). Las aristas se juntan en el orden fijo de `H_SOURCES`.
- **IT9-1 (N01).** H10′ reporta el intervalo de Wilson del 95% en filas INFO. El piso sigue evaluándose sobre la estimación puntual. Falta el bootstrap agrupado por réplica: los registros no guardan la semilla.
- **IT9-2 (N06).** `report.md` incluye la matriz verdad × clase de todas las aristas de H10′. También se escribe en `confusion_classes.csv`.
- **IT9-3 (TEORIA §9, `hyp-2.2`).**
  - El texto de la clase 1 dice «confusión no detectada bajo los supuestos declarados». El valor de `eje_C` no cambia: sigue siendo `descartada[...]`.
  - Columna nueva `subestado_clase5`. La potencia se calcula como Φ(|β_D|/se_C − z₀.₀₅), con β_D = `strength_D` (el efecto estandarizado en D) y se_C el error estándar del diseño final en C. El piso de potencia es 0.80.
- **IT9-6.** Cada registro por arista del banco guarda `subestado_clase5`. `report.md` incluye la tabla verdad × subestado de las filas de la clase 5, que también se escribe en `class5_substates.csv`. Es informativa.
- **IT9-7.** `level_h2.prefetch` corre de una vez, en una sola cola de procesos, todas las corridas de HF1–HR1. Con el banco H2 completo también corre las fuentes H de H10′. Los casos leen los resultados de un caché (`_JOB_CACHE` y `_SRC_CACHE`), que se vacía en cada `run_cases`. Si H10′ corre solo, no hay precarga y las fuentes se corren como antes. Con `WORKERS` ≤ 1 tampoco hay precarga.
- **IT9-8 (N32 + N44).** `scripts/val_n32_n44.py` mide el tamaño y la potencia de 5 tests de independencia condicional bajo nulas difíciles. Es solo medición: el pipeline sigue usando `fisherz` y `ParCorr`.
- **IT9-9 (determinismo del banco).** El banco con precarga (IT9-7) dio las mismas métricas que la Fase 0, pero una arista de una fuente H cambió de «correcta» a «otra dirección». La causa probable es `Budget.time_limit_s = 600`: si una corrida completa tarda más de 600/`n_bootstrap` s, se recortan las réplicas. Con la máquina cargada, eso depende del tiempo de reloj. Ahora los niveles H y H2 usan `level_h.bench_budget()`, con `time_limit_s=None`. `report.md` también guarda `edges_h10p.csv` para comparar corridas arista por arista. **En el paquete**, el tope por defecto hace que el resultado de un usuario pueda depender de la velocidad de su máquina. Decisión de Luis («eso no debería de ser», «no importa el tiempo que tarde pero que dé resultados»): ahora `Budget.time_limit_s` vale `None` por defecto, así que el resultado no depende de la máquina. Un tope explícito sigue disponible, pero es opcional, se avisa en `warnings` y hace que el resultado deje de ser reproducible. Con esto, los niveles A y B también quedan sin tope.
- **IT9-10 (objeción del Teórico a IT9-3).** La potencia de `subestado_clase5` se calcula con el límite inferior unilateral al 80% del efecto de D: |β_D| − 1.2816·se. Hay dos razones. |β_D| viene de una arista seleccionada en D, así que está sesgado hacia arriba (maldición del ganador). Y la potencia con el efecto estimado es circular. El supuesto declarado es se_D ≈ se_C, porque las mitades son iguales y el diseño es el mismo. Con esto, «not_replicated» exige potencia ≥ 0.80 aun con el efecto pesimista.

## Iteración 10

- **IT10-1 (diagnóstico de las 38 relaciones verdaderas no replicadas, experimentos 1–4 en `informe_10.md`).** Hay dos subestados nuevos de la clase 5; ninguna clase cambia.
  - `unstable_mechanism` (`invariance_status = no_invariante`, caso H9).
  - `designs_disagree`: la intersección-unión no replica, pero el diseño 1 solo sí, con el mismo BY. En HN2_scm30, el diseño 2 (Z₂ = pa_D(s), casi siempre ∅) apunta en la población a otra cantidad (21/23 confirmados). Aun así filtra un 58% de filas falsas, y por eso se conserva.
  - Nuevas columnas internas: `_p_d1`, `_p_d1_factores` e `_iu_disagree`. Esquema `hyp-2.3`.
- **IT10-2.** Casos H2 nuevos e informativos:
  - HH1 (`hgen.hetero_common`): heterocedasticidad.
  - HH2 (`hgen.nonlin_common`): confusión no lineal observada.

  Sus aristas van a `EDGES_INFO` y no entran en H10′; no tienen piso hasta que Luis decida. Hallazgo: casi no pasan pares nulos, pero hay muchas direcciones invertidas en las clases 1/3. En HH2 vienen de v-estructuras falsas; en HH1, de LiNGAM con ruido heterocedástico.
- **IT10-3a (experimento 5, NO integrado).** Se probó una guardia de LiNGAM por heterocedasticidad (BP-Koenker en D; la base cae a `cpdag`/`ninguna`), que quedó en la rama `exp-it10-3a`.
  - No cumplió el criterio fijado: las invertidas de HH1 en las clases 1/3 pasaron de 12 a 11, con piso ≤ 6.
  - La orientación por v-estructuras con Fisher z, mal calibrado bajo heterocedasticidad, invierte las mismas aristas. El trabajo pasa a IT10-3b.
  - Decisión de Luis: HH1 y HH2 siguen INFO hasta cerrar IT10-3a/3b; después entran a H10′.
- **IT10-3b (experimento 6, NO integrado; rama `exp-it10-3b`).** PC robusto con GCM (`gcm_white`, registrado en causal-learn) en D: la base `cpdag` exige su misma orientación, y la guardia de LiNGAM cae a ella.
  - HH1 invertidas 12 → 5 y H10′ 0.909 → 0.952.
  - No cumple el criterio: HH2 erróneas 21, con piso ≤ 13, y recall de HH1 6, con piso ≥ 12.
  - El siguiente paso es el experimento 7, con semillas nuevas (ver `informe_10.md`).
- **IT10-4 (infraestructura).** `CAUSAL_BENCH_SEED_OFFSET` (0 por defecto): `level_h.sd(s)` desplaza juntas las semillas de los datos y del pipeline en el banco H/H2, para evaluar en semillas nuevas. Con 0, HH1/HH2 dan resultados idénticos a `it10-2`.
- **IT10-3c (experimento 7, NO integrado; rama `exp-it10-3c`).** `cpdag` se retira solo si el PC robusto la contradice; la guardia de LiNGAM se mantiene.
  - Semillas nuevas: precisión de clase 1 0.872 → 0.895.
  - No pasa: HH1 queda con 8 invertidas y 7 correctas. La guardia de LiNGAM deja sin base a las correctas heterocedásticas.
  - **Hallazgo:** con semillas nuevas (offset 100), wip-10 da H10′ = 0.872 (34/39), FAIL. Las 5 falsas son pares con confusor latente (H4, HN2_scm30). Queda pendiente la decisión de Luis sobre evaluar H10′ también con semillas nuevas.
- **IT10-5 (decisión de Luis, 2026-12-17).** H10′ se evalúa con las semillas del banco más un bloque de semillas nuevas (offset 100), que corre en un subproceso (`CAUSAL_BENCH_HOLDOUT`, por defecto `100`).
  - El piso se mide con todos los bloques juntos, y la precisión de cada bloque es informativa.
  - Si un bloque falla, H10′ queda NO_EVALUABLE.
  - `edges_h10p.csv` lleva la columna `bloque`.
- **IT10-6 / IT10-6c (experimentos 8, 9 y 10).** Testigo de estructura Y para la clase 1 tabular (`YWitness`, `gcm_p`; esquema `hyp-2.4`; eje C `no_distinguible[sin_testigo_y]`; bandera INFO `sin_testigo_y`).
  - IT10-6 no pasó: en el experimento 8, n = 8 < 10; en el 9, 0.945 < 0.95 y 3 latentes.
  - D3 mostró testigos falsos por dependencia w–t a través de otros padres de t.
  - IT10-6c exige w ⫫̸ t | Z₁. El experimento 10 pasa en los bloques nuevos 600–800: 50/50, Wilson inferior 0.929, frente a 0.809 de la base.
- **IT10-7 (experimento 11).** La clase 1 exige q_BY ≤ q/5 (`CLASS1_Q_DIV = 5`, 0.01 con q = 0.05). Una fila que cumple todo lo demás pero tiene q entre q/5 y q baja a la clase 3 con la bandera INFO `evidencia_clase1_insuficiente`.
  - Motivo: BY no controla la FDR dentro del subconjunto de la clase 1 (Benjamini y Bogomolov 2014). El umbral más estricto limita los errores tipo I aislados (D2: HF1 X17(t−1) → X16, q entre 0.01 y 0.05).
  - Experimento 11 (bloques nuevos 900, 1300, 1400): resultado idéntico a la base (45 aristas, 44/45; la única falsa es un latente de HF1 con rezago 0). Pasa el criterio (precisión ≥ base, n ≥ 0.70 × base, 0 falsas sin latente).
  - Banco estándar: H10′ pasa de 25/26 a 25/25; ningún otro piso cambia de estado.
- **IT10-8 (experimento 12).** En series, el testigo Y de las filas con rezago 0 se calcula sobre las innovaciones del VAR(τ) en D (`var_innovations`), que siguen el SEM contemporáneo (Swanson y Granger 1997; Hyvärinen et al. 2010; Moneta et al. 2013). Esquema `hyp-2.5`.
  - Motivo: las 5 aristas de la clase 1 con rezago 0 en series que salieron en corridas previas eran falsas (factor latente de HF1).
  - Experimento 12 (bloques nuevos 1500, 1600, 1700): idéntico a la base (32/33), sin aristas de rezago 0 en series que evaluar. Pasa el criterio. Banco estándar idéntico.
  - Límite: si el latente es AR, el VAR de las observadas no lo absorbe del todo y el GCM sobre residuos estimados es aproximado.
- **IT10-10 (experimento 14).** Prueba de Markov local con el pasado de la fuente en series con rezago ≥ 1 (`local_markov_p`, `LM_ALPHA = 0.05`; eje C `no_distinguible[markov_local]`; bandera INFO `markov_local_rechazado`; esquema `hyp-2.6`).
  - Motivo: el latente con rezago de HR1 (`precio_petroleo` → `export_manufacturas`, bloque 1900), que la Granger inversa no detecta. En D7 da p = 0.006 y las verdaderas p > 0.19.
  - Experimento 14 (bloques 2500–2700): 40/40 frente a 41/41 de la base. Pierde una verdadera y pasa el criterio. La potencia en simulación es parcial (9/20).
- **IT10-11 (experimento 15).** La clase 1 exige rechazo también con ajuste aditivo no lineal por Z (`nonlinear_gcm_p`, B-splines cúbicos con 5 nodos en cuantiles; eje C `no_distinguible[no_lineal]`; bandera INFO `ajuste_no_lineal_no_rechaza`; esquema `hyp-2.7`).
  - Motivo: con un confusor observado Z, Z², el GCM lineal pierde el tamaño (prueba unitaria: rechaza un par nulo 20/20; el no lineal, 3/20; verdadera 20/20).
  - Experimento 15 (bloques 2800–3000): idéntico a la base (43/44), también en HH1/HH2. Es una salvaguarda sin costo medido.
  - No quita HH2 X3 → X1 (bloque 300): ahí los dos diseños de la IU condicionan en hijos mal orientados (modo D4), no es un problema de especificación lineal.
  - Pendiente (Revisor): usar el máximo de los p no lineales de los dos diseños de la IU, en vez de solo el diseño 1.
- **IT10-12 (experimento 16).** IU ampliada sin posibles colisionadores (tabular): por cada nodo c ∈ Z adyacente a s y a t en el esqueleto de consenso, el diseño Z∖{c} (`collider_free_designs`, `robust_z_p`; eje C `no_distinguible[z_sin_colisionadores]`; bandera INFO `z_sin_colisionadores_no_rechaza`; esquema `hyp-2.8`). El GCM no lineal de IT10-11 pasa a tomar el máximo sobre los diseños de la IU (resuelve el pendiente anterior).
  - Motivo: D8b, HH2 X3 → X1, donde los dos diseños condicionaban en hijos mal orientados (modo D4).
  - La primera regla (quitar todos los vecinos comunes) no pasó su prueba unitaria porque también quitaba al confusor verdadero; se corrigió en la fase de diseño, antes de correr el banco.
  - Experimento 16 (bloques 3100–3300): idéntico a la base (55/59). En el bloque 300 (desarrollo) quita HH2 X3 → X1 sin cambiar otra fila.
- **IT10-13 (NO integrado; rama `exp-it10-13`).** Exigir ≥ 2 testigos Y: la prueba unitaria dio 12/20 con piso 0.8; se rechazó en diseño. La cancelación de caminos con latentes (D9) queda como límite conocido del testigo Y.
- **IT10-14 (decisión de Luis, 18 dic).** HH1 y HH2 entran a H10′: sus aristas van a `EDGES2` y los dos casos están en `H2_SOURCES` (corren en cada bloque de holdout). Banco estándar: la clase 1 de H10′ pasa de 25 a 29 aristas (29/29).
- **IT10-9 (experimento 13, NO integrado; rama `exp-it10-9`).** El testigo Y con dependencia marginal además de la condicional perdió una verdadera de H4 sin quitar falsas: 0.933 frente a 0.935.

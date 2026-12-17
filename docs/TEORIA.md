# Teoría que usa `causal_pipeline`

Inventario de toda la teoría estadística y matemática del paquete. Para cada método se indica:
- qué hace;
- qué supuestos necesita;
- de dónde viene;
- dónde está en el código;
- en qué estado está.

Estados:
- **✅ en uso**: está programado y lo valida el banco.
- **🟡 parcial**: está programado, pero con límites conocidos.
- **⏳ pendiente**: está diseñado, pero no programado.
- **💡 propuesta**: no está en el rediseño; se sugirió después.

Los requisitos R01–R73 vienen de los informes del teórico (`informes/theory/REDISENO_PIPELINE.md`, `REDISENO_SECCION8.md`, `INFORME_TEORICO.md`). Las desviaciones respecto al diseño están en `docs/DESVIACIONES.md`.

---

## 0. Idea general

Ninguna técnica identifica una causa con datos observacionales sin supuestos. Lo que hace el paquete es esto:
1. Encuentra **candidatos** en una mitad de los datos (D).
2. Los **confirma** en la otra mitad (C).
3. Clasifica cada relación en **tres ejes**:
   - **A:** si la dependencia existe;
   - **B:** si la dirección está identificada;
   - **C:** si se descartó un confusor.
4. Con los tres ejes asigna una **clase de 1 a 5**.
5. A cada relación le agrega la lista de **supuestos que necesita** y un **plan de qué medir** para hacerla más confiable.

| Clase | Significado |
|---|---|
| 1 | Dependencia replicada, dirección identificada y confusor descartado |
| 2 | Dependencia replicada, pero la explica un factor común (confusor indicado) |
| 3 | Dependencia replicada y dirección identificada, sin poder descartar un confusor |
| 4 | Dependencia replicada sin dirección identificada |
| 5 | No replicada, o artefacto (determinista, estacional) |

---

## 1. Preparación de los datos

| Método | Teoría y supuestos | Referencia | Código | Estado |
|---|---|---|---|---|
| Estandarización con registro (R11) | Escala comparable; se guarda la transformación para aplicar la misma en C | — | `api.discover` | ✅ |
| Diagnósticos previos (R16): raíz unitaria (ADF), determinismo, colinealidad | Las pruebas de independencia condicional suponen estacionariedad; las series I(1) se diferencian o se marcan, nunca se callan | Dickey y Fuller 1979 | `discovery/diagnostics.py` | ✅ |
| Toda–Yamamoto, KPSS y Johansen (R61) | Causalidad de Granger válida con series integradas o cointegradas | Toda y Yamamoto 1995; Kwiatkowski et al. 1992; Johansen 1991 | — | ⏳ P1 |
| Estacionalidad en Z (R58) | La estacionalidad común produce correlación espuria; se controla | — | `hypotheses` (artefacto estacional) | 🟡 |
| Presupuesto de rezagos y complejidad (R18, R47) | Con p·τ grande frente a T el VAR no se identifica: se limita τ_max y se avisa | — | `api.Budget` | ✅ |

## 2. Descubrimiento de candidatos (en D)

| Método | Teoría y supuestos | Referencia | Código | Estado |
|---|---|---|---|---|
| **PCMCI / PCMCI+** (R10, R13) | Grafo causal de series con independencia condicional (correlación parcial). Supone Markov causal, fidelidad, sin confusores ocultos contemporáneos y estacionariedad | Runge et al. 2019 (*Sci. Adv.*); Runge 2020 (UAI) | `discovery/algorithms.py` (tigramite) | ✅ |
| **PC / FCI** (tabular) | PC: CPDAG bajo suficiencia causal. FCI: PAG que admite latentes (marcas o→, ↔) | Spirtes, Glymour y Scheines 2000; Zhang 2008 | `discovery/algorithms.py` | ✅ |
| **DirectLiNGAM / ICA-LiNGAM / VARLiNGAM** | Con relaciones lineales y ruido **no gaussiano** independiente, la dirección se identifica: solo en el sentido correcto el residuo queda independiente de la causa | Shimizu et al. 2006, 2011; Hyvärinen et al. 2010 | `discovery/algorithms.py` | ✅ (VARLiNGAM se omite con ruido gaussiano o sin presupuesto) |
| **Remuestreo por bloques / bootstrap** (R12) | Estabilidad de cada arista (frecuencia de adyacencia y de dirección); el bloque respeta la autocorrelación | Künsch 1989; Meinshausen y Bühlmann 2010 | `discovery/resampling.py` | ✅ |
| CPSS (R60) | Selección estable con control de errores | Shah y Samworth 2013 | — | ⏳ P1 |
| Umbral de VARLiNGAM (R59) | — | — | — | ⏳ P1 |
| Consenso entre familias (R13) | Una arista que encuentran algoritmos con supuestos distintos es más creíble | — | `discovery` | ✅ |
| Conocimiento previo (R15, R27) | Tiers y prohibiciones del usuario; prior externo opcional | — | `discovery/prior.py` | ✅ |

## 3. Confirmación (en C)

| Método | Teoría y supuestos | Referencia | Código | Estado |
|---|---|---|---|---|
| **División D/C con hueco** (R36) | Descubrir y confirmar en la misma muestra infla los falsos positivos. El hueco τ + bloque evita que se filtre información por la autocorrelación | Cox 1975; «sample splitting» | `hypotheses.generate_hypotheses` | ✅ |
| **Correlación parcial con Fisher z, unilateral** (R37) | Prueba de dependencia de s→t dado Z; el signo esperado se fija en D | Fisher 1924 | `hypotheses.one_sided_p` | ✅ |
| **Intersección-unión** (R57) | La arista se acepta si sobrevive a **todos** los conjuntos de ajuste razonables (padres de s y de t) | Berger y Hsu 1996 | `hypotheses._dep_p` | ✅ |
| **FDR de Benjamini–Yekutieli** (R38, R52′) | Controla la tasa de falsos descubrimientos bajo dependencia arbitraria entre pruebas | Benjamini y Yekutieli 2001 | `hypotheses.by_qvalues` | ✅ |
| Bonferroni entre diseños (M1) | p_A = min(1, 2·min(p_sin, p_con)) | — | `hypotheses.axis_A_two_designs` | ✅ |
| **Controles negativos y placebos** (R40) | Desfase circular o permutación de ciclos: la nula conserva la autocorrelación y la estacionalidad | Lipsitch et al. 2010 | `hypotheses` (placebo) | ✅ |
| Granger inversa (R53) | Solo informativa: entra en la «firma simétrica» que avisa de un confusor | Sims 1972; Granger 1969 | `hypotheses` | ✅ |
| DML opcional (R46) | Efecto con aprendizaje automático y ortogonalización (Neyman); las particiones usan la semilla | Chernozhukov et al. 2018 | `causal_estimators.estimate_dml` | ✅ |
| e-valores y doble división (R63) | Inferencia válida en cualquier momento; combinación de evidencias | Vovk y Wang 2021; Wang y Ramdas 2022 | — | ⏳ P2 |

## 4. Eje B: dirección

| Base | Teoría y supuestos | Referencia | Estado |
|---|---|---|---|
| **Tiempo** | La causa precede al efecto (rezago ≥ 1). Supone que el muestreo está a la escala causal | Granger 1969 | ✅ |
| **No gaussianidad** | LiNGAM (ver §2) | Shimizu et al. 2006 | ✅ |
| **v-estructura** | Un colisionador s → t ← u orienta las flechas. Supone fidelidad | Spirtes et al. 2000 | ✅ |
| **Prior** | Conocimiento previo correcto | — | ✅ |
| **R51**: sin base identificadora no hay flecha | El texto dice «s — t (dirección no identificada)» | Runge 2020 | ✅ |
| **R68**: no gaussianidad por pares (HSIC de residuos en ambos sentidos, con aproximación gamma) | Distingue causa de confusor cuando el ruido no es gaussiano | Hoyer et al. 2008; Gretton et al. 2008; Maeda y Shimizu 2020; Hyvärinen y Smith 2013 | ⏳ P1 (caso HN1 en SKIP) |
| RCD tabular (R62) | Detecta confusión con LiNGAM repetido | Maeda y Shimizu 2020 | ⏳ P2 |
| ANM no lineal | Modelos de ruido aditivo: dirección en relaciones no lineales | Hoyer et al. 2008; Peters et al. 2014 (JMLR) | 💡 vuelta 9 |

## 5. Eje C: confusores ocultos

| Método | Teoría y supuestos | Referencia | Código | Estado |
|---|---|---|---|---|
| **Factores pervasivos** (R65) | Un latente que mueve a muchas series deja un factor. k̂ con la razón de autovalores de Ahn–Horenstein (IC_p2 de Bai–Ng como respaldo); se valida en las innovaciones de un VAR(τ) | Ahn y Horenstein 2013; Bai y Ng 2002; Ćevid, Bühlmann y Meinshausen 2020 | `factors.py` | ✅ |
| **Guardia del generador observado** | Un *hub* o una cadena observada también producen un factor. (1) un hub con rezago no deja factor en las innovaciones; (2) serie dominante + esfericidad de Bartlett del resto; (3) conjunto observado: pares separados por una sola serie (independencia condicional) | Bartlett 1951 | `factors._observed_generator` | ✅ |
| **Corrección por error de medida del puntaje F** (8b, IT8b-11) | F(t) se arma sin t ni sus descendientes contemporáneos y es un proxy ruidoso de L. Bajo la nula deja ρ(s,t \| F) = r₀ ≠ 0, con r₀ analítico de Σ = ΛΛᵀ + Ψ (ejes principales). Nula: σ·ρ ≤ max(0, σ·r₀). Solo con rezago 0 | Errores en variables / proxy imperfecto: Fuller 1987; Kuroki y Pearl 2014 | `FactorModel.proxy_residual_corr` | 🟡 (no cubre rezago ≥ 1) |
| **Ambos diseños deben rechazar** (8b, IT8b-12) | Una dependencia que solo aparece al condicionar en un puntaje estimado puede ser colisionador: no descarta al confusor | Pearl 2009 (colisionadores) | `hypotheses._axes` | ✅ |
| **Positividad** (§8.3.8) | Si F y Z reproducen a s (R² ≥ umbral), el diseño con factores no informa | — | `_axis_inputs` | ✅ |
| **Invarianza local por entornos** (R39, R41) | La relación causal es invariante entre entornos; la espuria cambia | Peters, Bühlmann y Meinshausen 2016 (ICP) | `hypotheses` (entornos) | 🟡 (ICP completo P1) |
| **R69**: quiebres como entornos | CUSUM de cuadrados con corrección por curtosis (κ) sobre las innovaciones; prueba focal de β_s con HC0; TOST (δ = 0.1) para equivalencia | Inclán y Tiao 1994; Rigobon 2003; Schuirmann 1987 | (CUSUM-κ ya se usa para `mecanismo_estable`) | ⏳ P1 (HB1, HB2 en SKIP) — **vuelta 9, primero** |
| **R70**: panel como entornos (parche) | Unidades como entornos; efectos fijos; invarianza focal | Mooij, Magliacane y Claassen 2020; Peters et al. 2016 | — | ⏳ P1 (HP1 en SKIP) |
| **R71**: anclas exógenas e instrumentos (parche) | El ancla no la causa nadie (Granger con BY); 2SLS | Tchetgen Tchetgen et al. 2020 | — | ⏳ P1 (HA1 en SKIP) |
| **R72**: proximal | Dos proxies del confusor; sobreidentificación de Sargan | Tchetgen Tchetgen et al. 2020; Miao, Geng y Tchetgen 2018 | — | ⏳ P2 |
| **R73**: tétradas, CD-NOD y frecuencias mixtas | Tétradas: latentes de ≥ 4 indicadores. CD-NOD: cambios de distribución independientes entre mecanismos. Frecuencias mixtas: series mensuales con trimestrales | Silva et al. 2006; Huang et al. 2020; Gong et al. 2015 | — | ⏳ P2 |
| Diferencias en diferencias (parche) | Tendencias paralelas entre tratadas y control; evento con fecha | Card y Krueger 1994; Abadie et al. 2010 (control sintético) | — | 💡 baja prioridad |

## 6. Diagnósticos de cada relación (columna `supuestos`)

| Supuesto | Prueba | Referencia | Estado |
|---|---|---|---|
| Ruido blanco de residuos | Ljung–Box | Ljung y Box 1978 | ✅ |
| Estacionariedad | ADF (aviso si la serie es I(1) y no se diferenció) | Dickey y Fuller 1979 | ✅ |
| Mecanismo estable | CUSUM-κ de los residuos de t dado s | Inclán y Tiao 1994 | ✅ |
| Linealidad | RESET de Ramsey + HSIC residuo–regresor | Ramsey 1969; Gretton et al. 2008 | ✅ |
| Solapamiento / positividad | R² de s sobre Z | — | ✅ |
| Escala de muestreo | Avisos según la base B = tiempo | — | ✅ |
| Markov, fidelidad, sin selección, sin error de medición | No se pueden probar con los datos: se reportan como `nv` | — | ✅ (declarados) |
| **Compuerta de la clase 1** (§8.5-1) | Un aviso o una falla baja la fila: a la clase 4 si amenaza la dependencia misma (ruido blanco, estacionariedad, selección); si no, a la 3 | — | ✅ |
| **Alternativas de la clase 2** (§8.5-3) | Si hay no linealidad o un cambio de mecanismo, la señal «factor común» no basta | — | ✅ |

## 7. Sensibilidad y «qué medir»

| Método | Teoría | Referencia | Código | Estado |
|---|---|---|---|---|
| **Valor de robustez (RV)** y cotas con referencia (R54) | Qué tan fuerte tendría que ser un confusor no medido (en R² parcial) para anular el efecto, comparado con la covariable observada más fuerte | Cinelli y Hazlett 2020 (JRSS-B) | `sensitivity.py` | ✅ |
| **Plan de medición** (R67) | Por relación (clases 1–4; la 4 «sin dirección»): perfil del confusor, huella del factor, entorno necesario (n_r por potencia, cambio de varianza ≥ ρ_v), anclas y panel | Cinelli y Hazlett 2020; Peters et al. 2016 | `plan.py` | ✅ |
| Tamaño de régimen n_r | Potencia: n ≈ 2·z²·Var(β̂)/Δβ² | — | `plan.n_regime` | ✅ |
| Mapa de identificabilidad (R66) | Qué fuentes F1–F9 están disponibles en estos datos y por qué | Inclán y Tiao 1994 (quiebres) | `idmap.py` | ✅ |
| Resumen global de «qué datos faltan» | Qué variables, observaciones, entornos o panel harían más confiable el resultado completo | — | — | 💡 tras 8b (idea de Luis) |

## 8. Validación (bancos)

| Pieza | Teoría | Referencia | Estado |
|---|---|---|---|
| Métricas para DAG, CPDAG y series (R21) | SHD, precisión y recall por arista y por dirección | Tsamardinos et al. 2006 | ✅ |
| Líneas base triviales y *varsortability* (R22) | Un método que solo ordena por varianza no debe ganar | Reisach, Seiler y Weichwald 2021 | ✅ |
| `true_ate` = efecto total; IRF analítica (R23, R24) | La verdad del banco se calcula analíticamente | Lütkepohl 2005 | ✅ |
| H10′ | Precisión de la clase 1 ≥ 0.90 (existe **y** con dirección correcta) | Decisión de Luis | ✅ 0.909 |
| Intervalo de Wilson para H10′ | Incertidumbre de una proporción con n pequeño | Wilson 1927 | ⏳ (lo pidió el revisor) |

---

## 9. Temas para investigar (huecos posibles)

Son ideas para revisar; ninguna está decidida.
- **Escala de muestreo / agregación temporal:** con datos mensuales, una causa semanal parece contemporánea (Gong et al. 2015; Danks y Plis 2013).
- **Confusores que cambian en el tiempo y no estacionariedad:** CD-NOD (R73), LPCMCI (Gerhardus y Runge 2020, PCMCI con latentes).
- **Selección de la muestra** (sesgo de selección): hoy solo se declara como `nv`.
- **Relaciones no lineales en series:** pruebas de independencia condicional no paramétricas (CMIknn, GPDC de tigramite; Runge 2018).
- **Efectos heterogéneos:** el efecto cambia entre unidades o regímenes (bosques causales; Wager y Athey 2018).
- **Causalidad en frecuencia:** espectral, Geweke 1982.
- **Datos discretos y mixtos** (R28): pruebas G² y CI mixtas.

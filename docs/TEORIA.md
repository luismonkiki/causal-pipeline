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

**Distinción importante:** una propuesta puede y debe someterse a validación antes de decidir si entra al pipeline. `⏳ pendiente` indica que está diseñada pero aún no programada; `💡 propuesta` indica que todavía debe precisarse. Ninguno de esos estados significa que la idea sea inviable. Una técnica solo pasa a `✅ en uso` cuando está implementada y supera los criterios de validación definidos para ella.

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
| Toda–Yamamoto, KPSS y Johansen (R61) | Complementan ADF: KPSS contrasta estacionariedad como hipótesis nula; Johansen estima el rango de cointegración; Toda–Yamamoto permite contrastar no causalidad de Granger en niveles con rezagos aumentados, bajo sus condiciones. No prueban causalidad estructural por sí solos | Toda y Yamamoto 1995; Kwiatkowski et al. 1992; Johansen 1991 | — | ⏳ P1 |
| Estacionalidad en Z (R58) | La estacionalidad común produce correlación espuria; se controla | — | `hypotheses` (artefacto estacional) | 🟡 |
| Presupuesto de rezagos y complejidad (R18, R47) | Con p·τ grande frente a T el VAR no se identifica: se limita τ_max y se avisa | — | `api.Budget` | ✅ |

## 2. Descubrimiento de candidatos (en D)

| Método | Teoría y supuestos | Referencia | Código | Estado |
|---|---|---|---|---|
| **PCMCI / PCMCI+** (R10, R13) | Grafo causal de series con independencia condicional (correlación parcial). Supone Markov causal, fidelidad, sin confusores ocultos contemporáneos y estacionariedad | Runge et al. 2019 (*Sci. Adv.*); Runge 2020 (UAI) | `discovery/algorithms.py` (tigramite) | ✅ |
| **PC / FCI** (tabular) | PC: CPDAG bajo suficiencia causal. FCI: PAG que admite latentes (marcas o→, ↔) | Spirtes, Glymour y Scheines 2000; Zhang 2008 | `discovery/algorithms.py` | ✅ |
| **DirectLiNGAM / ICA-LiNGAM / VARLiNGAM** | Con relaciones lineales y ruido **no gaussiano** independiente, la dirección se identifica: solo en el sentido correcto el residuo queda independiente de la causa | Shimizu et al. 2006, 2011; Hyvärinen et al. 2010 | `discovery/algorithms.py` | ✅ (VARLiNGAM se omite con ruido gaussiano o sin presupuesto) |
| **Remuestreo por bloques / bootstrap** (R12) | Estabilidad de cada arista (frecuencia de adyacencia y de dirección); el bloque respeta la autocorrelación | Künsch 1989; Meinshausen y Bühlmann 2010 | `discovery/resampling.py` | ✅ |
| CPSS (R60) | Selección estable mediante pares complementarios y cotas de error bajo condiciones específicas. La versión clásica no debe aplicarse sin adaptación a series temporalmente dependientes; evaluar variantes por bloques o por unidades independientes | Shah y Samworth 2013 | — | ⏳ P1 experimental |
| Umbral de VARLiNGAM (R59) | — | — | — | ⏳ P1 |
| Consenso entre familias (R13) | La coincidencia puede aumentar la confianza solo cuando los métodos son aplicables al régimen y sus supuestos. El desacuerdo no es evidencia automática de ausencia: puede reflejar no linealidad, gaussianidad, latentes, escala temporal o potencia insuficiente. Conservar resultados por método y registrar el motivo del desacuerdo | — | `discovery` | ✅ (auditoría propuesta) |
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
| **R68**: no gaussianidad por pares (HSIC de residuos en ambos sentidos, con aproximación gamma) | Puede orientar la dirección en modelos compatibles con independencia de ruido/residuo (p. ej., supuestos ANM); no distingue por sí solo causa de confusor ni garantiza identificación. Validar la aproximación gamma, tamaño muestral, autocorrelación y multiplicidad; usarlo como evidencia adicional, no como veredicto aislado | Hoyer et al. 2008; Gretton et al. 2008; Maeda y Shimizu 2020; Hyvärinen y Smith 2013 | ⏳ P1 (caso HN1 en SKIP) |
| RCD tabular (R62) | Detecta confusión con LiNGAM repetido | Maeda y Shimizu 2020 | ⏳ P2 |
| ANM no lineal | Modelos de ruido aditivo: pueden orientar relaciones no lineales cuando la representación y la independencia del ruido cumplen los supuestos. No cubren cualquier no linealidad ni cualquier confusión | Hoyer et al. 2008; Peters et al. 2014 (JMLR) | 💡 vuelta 9; validar focalmente |

## 5. Eje C: confusores ocultos

| Método | Teoría y supuestos | Referencia | Código | Estado |
|---|---|---|---|---|
| **Factores pervasivos** (R65) | Un latente que mueve a muchas series deja un factor. k̂ con la razón de autovalores de Ahn–Horenstein (IC_p2 de Bai–Ng como respaldo); se valida en las innovaciones de un VAR(τ) | Ahn y Horenstein 2013; Bai y Ng 2002; Ćevid, Bühlmann y Meinshausen 2020 | `factors.py` | ✅ |
| **Guardia del generador observado** | Un *hub* o una cadena observada también producen un factor. (1) un hub con rezago no deja factor en las innovaciones; (2) serie dominante + esfericidad de Bartlett del resto; (3) conjunto observado: pares separados por una sola serie (independencia condicional) | Bartlett 1951 | `factors._observed_generator` | ✅ |
| **Corrección por error de medida del puntaje F** (8b, IT8b-11) | F(t) se arma sin t ni sus descendientes contemporáneos y es un proxy ruidoso de L. Bajo la nula deja ρ(s,t \| F) = r₀ ≠ 0, con r₀ analítico de Σ = ΛΛᵀ + Ψ (ejes principales). Nula: σ·ρ ≤ max(0, σ·r₀). La corrección implementada cubre rezago 0; extenderla a rezagos exige derivar la covarianza temporal del proxy y del latente, no reutilizar la fórmula contemporánea sin prueba | Errores en variables / proxy imperfecto: Fuller 1987; Kuroki y Pearl 2014 | `FactorModel.proxy_residual_corr` | 🟡 (no cubre rezago ≥ 1) |
| **Ambos diseños deben rechazar** (8b, IT8b-12) | Una dependencia que solo aparece al condicionar en un puntaje estimado puede ser colisionador: no descarta al confusor | Pearl 2009 (colisionadores) | `hypotheses._axes` | ✅ |
| **Positividad** (§8.3.8) | Si F y Z reproducen a s (R² ≥ umbral), el diseño con factores no informa | — | `_axis_inputs` | ✅ |
| **Invarianza local por entornos** (R39, R41) | La relación causal es invariante entre entornos; la espuria cambia | Peters, Bühlmann y Meinshausen 2016 (ICP) | `hypotheses` (entornos) | 🟡 (ICP completo P1) |
| **R69**: quiebres como entornos | CUSUM de cuadrados con corrección por curtosis (κ) sobre innovaciones para proponer segmentos; prueba focal de β_s entre segmentos y TOST (δ = 0.1) para equivalencia. Un quiebre de distribución no demuestra por sí solo un cambio causal: comprobar estabilidad de medición, tamaño suficiente por segmento y dependencia serial; elegir errores estándar compatibles (HC0 solo si sus supuestos bastan; HAC/bloques si persiste autocorrelación). La selección de quiebres debe contemplarse en la inferencia | Inclán y Tiao 1994; Rigobon 2003; Schuirmann 1987 | (CUSUM-κ ya se usa para `mecanismo_estable`) | ⏳ P1 (HB1, HB2 en SKIP) — **vuelta 9, primero** |
| **R70**: panel como entornos (parche) | Unidades como entornos; efectos fijos e invarianza focal. Efectos fijos no eliminan por sí solos confusión no observada; evaluar heterogeneidad entre unidades, shocks comunes y dependencia transversal (p. ej., errores agrupados/factor común según diseño). Las unidades deben ser entornos comparables para la pregunta causal | Mooij, Magliacane y Claassen 2020; Peters et al. 2016 | — | ⏳ P1 (HP1 en SKIP) |
| **R71**: anclas exógenas e instrumentos (parche) | Evaluar anclas/instrumentos y estimar por 2SLS cuando proceda. La ausencia de precedencia Granger no demuestra exogeneidad: justificar relevancia, independencia/exogeneidad y restricción de exclusión; revisar instrumentos débiles. La sobreidentificación, cuando exista, tampoco prueba por sí sola la validez de todos los instrumentos | Tchetgen Tchetgen et al. 2020 | — | ⏳ P1 (HA1 en SKIP) |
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
| Resumen global de «qué datos faltan» | Agrega planes por relación y prioriza variables, observaciones, entornos o unidades de panel según beneficio compartido, incertidumbre, coste y número de relaciones beneficiadas. No debe limitarse a sumar rankings locales | — | — | 💡 propuesta prioritaria |

## 8. Validación (bancos)

| Pieza | Teoría | Referencia | Estado |
|---|---|---|---|
| Métricas para DAG, CPDAG y series (R21) | SHD, precisión y recall por arista y por dirección | Tsamardinos et al. 2006 | ✅ |
| Líneas base triviales y *varsortability* (R22) | Un método que solo ordena por varianza no debe ganar | Reisach, Seiler y Weichwald 2021 | ✅ |
| `true_ate` = efecto total; IRF analítica (R23, R24) | La verdad del banco se calcula analíticamente | Lütkepohl 2005 | ✅ |
| H10′ | Precisión de la clase 1 ≥ 0.90 (existe **y** con dirección correcta) | Decisión de Luis | ✅ 0.909 |
| Intervalo de Wilson para H10′ | Incertidumbre de una proporción con n pequeño; reportar numerador/denominador e IC del 95 %. Para afirmar que la precisión poblacional supera 0.90, el límite inferior debe alcanzar 0.90. Si las aristas están agrupadas por réplica o DGP, complementar el intervalo binomial con remuestreo agrupado | Wilson 1927 | ⏳ P1 |
| Auditoría de falsos negativos y desacuerdo (N02) | Registrar aristas detectadas/no detectadas por algoritmo, supuestos aplicables, diagnósticos y motivo del desacuerdo; medir FN y recall por clase y escenario | — | — | ⏳ P1 |
| CPSS comparativo (N03) | Comparar estabilidad y errores frente al bootstrap por bloques en escenarios temporales; no trasladar cotas clásicas sin justificar sus condiciones | Shah y Samworth 2013; Künsch 1989 | — | ⏳ P1 experimental |
| Matriz de confusión de clases 1–5 (N06) | Comparar clase estimada con verdad conocida; reportar precisión, recall y F1 por clase y macro-F1. Calibración probabilística solo si se producen probabilidades o puntuaciones interpretables | — | — | ⏳ P1 |
| Robustez a frecuencia temporal (N07) | Repetir el mismo DGP a distintas frecuencias/agregaciones y medir pérdida de orientación y cambios de clase | Gong et al. 2015; Danks y Plis 2013 | — | ⏳ P1 experimental |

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

## 10. Ampliaciones propuestas y cómo validarlas

Esta sección reúne propuestas que pueden someterse a pruebas. **Proponer no equivale a validar**: cada pieza empieza como `💡 propuesta` o `⏳ pendiente`, y solo pasa a `✅ en uso` después de superar criterios predefinidos en bancos independientes. Los resultados negativos también cuentan como resultado útil: pueden justificar limitar el método a ciertos escenarios o descartarlo.

Las propuestas nuevas usan identificadores locales `N01–N08`; no sustituyen ni renumeran los requisitos históricos R01–R73.

| ID / propuesta | Qué se quiere comprobar | Validación mínima | Criterio para avanzar |
|---|---|---|---|
| **N01. Wilson para H10′** | Cuantificar incertidumbre alrededor de la precisión de clase 1 (actualmente reportada como 0.909) | Publicar numerador, denominador e IC Wilson del 95 %; repetir por escenario y revisar dependencia entre aristas. Si varias aristas proceden de una misma réplica/DGP, añadir bootstrap agrupado por réplica/escenario | No declarar que la precisión poblacional supera 0.90 solo porque la estimación puntual sea 0.909. Para esa afirmación, el límite inferior del IC debe ser ≥ 0.90 bajo el esquema de muestreo justificado; de lo contrario, informar que el objetivo puntual se alcanzó, pero la evidencia aún no demuestra el umbral poblacional |
| **N02. Auditoría de desacuerdo y falsos negativos** | Saber cuándo PCMCI, LiNGAM, FCI u otros métodos discrepan por incompatibilidad de supuestos, potencia o por una posible arista espuria | Guardar salida individual por algoritmo; generar escenarios lineales/no lineales, gaussianos/no gaussianos, con/sin latentes, contemporáneos/rezagados y con distintos tamaños muestrales; contar FN y FP por método | No convertir el desacuerdo en voto negativo automático. Usar el consenso solo entre métodos aplicables y reportar qué métodos respaldan, contradicen o no pueden evaluar cada arista |
| **N03. CPSS comparativo con dependencia temporal** | Determinar si CPSS aporta estabilidad o control de errores adicional frente al bootstrap por bloques ya existente | Comparación emparejada en los mismos DGP y semillas; incluir autocorrelación, cambios de régimen, tamaños T distintos y controles nulos. Evaluar variante por bloques/unidades cuando corresponda | Adoptar solo si mejora estabilidad o control de errores sin deteriorar de forma inaceptable el recall. No atribuir automáticamente a una versión temporal las cotas de la CPSS clásica |
| **N04. Corrección del proxy F en rezagos ≥ 1** | Extender la corrección de error de medida más allá del caso contemporáneo | Derivar la covarianza temporal del factor latente y del proxy estimado; simular distintos niveles de ruido, persistencia, rezagos y confusión; comparar estimación corregida con verdad del DGP y con el caso sin corrección | No reutilizar la fórmula de rezago 0 sin derivación. Mantener el alcance contemporáneo hasta que la extensión tenga sesgo y cobertura aceptables en escenarios predefinidos. No tratar rezagos del factor como instrumentos válidos sin justificar exclusión y exogeneidad |
| **N05. Plan global de medición** | Recomendar qué nuevas mediciones o datos beneficiarían más al conjunto de relaciones | Crear escenarios donde una variable/entorno/unidad adicional ayude a varias aristas; medir mejora esperada de identificabilidad, coste, factibilidad y cobertura de relaciones; comparar contra ranking local por arista | Priorizar acciones por beneficio compartido y coste, mostrando incertidumbre y relaciones beneficiadas. No prometer que una medición identifica una causa si solo reduce incertidumbre |
| **N06. Calibración y matriz de confusión de clases 1–5** | Medir si las clases asignadas coinciden con la verdad conocida en los bancos y dónde se confunden | Construir matriz 5×5 por familia de DGP; publicar precisión, recall y F1 por clase, macro-F1 y errores de severidad. Separar métricas por tamaño muestral, latentes, no linealidad y régimen | Mantener H10′ como métrica específica de precisión clase 1, pero acompañarla de recall clase 1 y métricas de las demás clases. Hablar de calibración probabilística solo si existe una salida probabilística validable |
| **N07. Robustez a escala de muestreo y agregación temporal** | Establecer cuándo una causa rezagada se vuelve aparentemente contemporánea o pierde orientación al cambiar la frecuencia | Generar el mismo DGP a escalas fina y agregada; variar desfase causal, frecuencia de observación, agregación y desfase entre series; medir cambio de aristas, orientación y clase | Documentar el rango de escalas donde el eje B es fiable y bajar la confianza/no identificar dirección fuera de ese rango |
| **N08. ANM/HSIC como verificación focal** | Evaluar si métodos no lineales ayudan en relaciones donde RESET/HSIC diagnóstico sugieren desviaciones de linealidad | Simular mecanismos aditivos/no aditivos, ruido independiente/dependiente, gaussianidad, latentes y autocorrelación; validar calibración de p-valores y coste computacional | Incorporar como verificación focal solo en casos donde sus supuestos sean plausibles y su rendimiento supere la línea base; no ejecutarlo indiscriminadamente en todo D |

### 10.1 Correcciones metodológicas y salvaguardas

1. **Consenso condicionado por supuestos.** PCMCI, LiNGAM y FCI no son votos intercambiables. Registrar la aplicabilidad de cada método y mantener sus resultados separados. Una ausencia de consenso puede significar que el caso está fuera del alcance de uno o más métodos.
2. **CPSS no reemplaza automáticamente el bootstrap por bloques.** Las garantías clásicas dependen de condiciones del diseño de selección y de la estructura de los datos. La dependencia temporal exige justificar la adaptación o validar empíricamente una versión por bloques.
3. **Quiebres no equivalen automáticamente a entornos causales (R69).** El test de quiebre detecta cambios; la interpretación como entornos requiere segmentos comparables, suficiente tamaño muestral, estabilidad de medición y tratamiento de la selección del punto de quiebre. No rechazar diferencia no demuestra equivalencia: para eso se requiere TOST con margen preespecificado y potencia suficiente.
4. **Unidades de panel no son automáticamente entornos intercambiables (R70).** Evaluar heterogeneidad, shocks comunes y dependencia transversal. Los efectos fijos controlan heterogeneidad constante según el modelo, pero no resuelven toda confusión no observada ni garantizan invariancia.
5. **Un ancla no queda validada como instrumento por no preceder a la variable (R71).** La prueba temporal puede ser un diagnóstico, no una demostración de exogeneidad. Justificar relevancia, independencia/exogeneidad y exclusión; revisar instrumentos débiles y no sobreinterpretar pruebas de sobreidentificación.
6. **La corrección de proxy a rezago 0 no se extrapola a rezagos.** La extensión requiere una derivación que incorpore autocovarianzas y dependencia temporal del factor/proxy.
7. **H10′ debe interpretarse con incertidumbre.** La estimación puntual 0.909 supera 0.90 por 0.009, pero sin numerador, denominador e intervalo no se conoce la precisión de esa comparación. Si las aristas están agrupadas por réplicas o DGP, el intervalo binomial simple puede ser insuficiente.
8. **La clase 1 no debe optimizarse sacrificando silenciosamente el resto.** Informar precisión y recall por clase y escenario; vigilar explícitamente falsos negativos de las clases 1 y 3 y la confusión entre clases 2, 3 y 4.
9. **La calibración requiere probabilidades.** Una matriz de confusión calibra la clasificación discreta; una curva de calibración/Brier score requiere probabilidades o puntuaciones que tengan interpretación probabilística.

### 10.2 Criterios comunes para todos los métodos nuevos

Antes de programar una propuesta, definir: (a) estimando o decisión que pretende mejorar; (b) supuestos y escenarios donde debería funcionar; (c) escenarios donde se espera que falle; (d) línea base; (e) métricas primarias y secundarias; (f) presupuesto computacional; y (g) criterio de aceptación/rechazo. Separar escenarios de desarrollo y evaluación final para evitar ajustar el método al mismo banco usado para declararlo exitoso.

Como mínimo, los bancos deben incluir nulas conocidas para estimar falsos positivos, mecanismos causales conocidos para medir recall, confusores observados y latentes, cambios de régimen, diferentes tamaños muestrales, dependencias temporales y condiciones de ruido relevantes. Reportar resultados desglosados, no solo un promedio global.

## 11. Orden de ejecución recomendado

El orden prioriza cerrar validación y completar el eje C antes de expandir indiscriminadamente el descubrimiento:

1. **Validación inmediata:** Wilson para H10′, con numerador/denominador e intervalo; auditoría de recall y falsos negativos por clase/escenario.
2. **Eje C — vuelta 9:** R69 (quiebres como entornos), después R70 (panel como entornos) y R71 (anclas/instrumentos), cada uno con sus salvaguardas y pruebas sintéticas.
3. **Preparación de series y eje B:** R61 (KPSS/Johansen/Toda–Yamamoto) y R68 (HSIC por pares), con diagnóstico de supuestos y control de multiplicidad.
4. **Producto de medición:** N05, resumen global de datos faltantes, usando planes locales como insumo y coste/beneficio compartido como criterio.
5. **Comparaciones experimentales:** N03 (CPSS vs. bootstrap por bloques), N04 (proxy rezagado), N06 (calibración de clases) y N07 (frecuencia temporal).
6. **Expansiones posteriores:** R72, R73, diferencias en diferencias y métodos no lineales más costosos, después de estabilizar y perfilar el núcleo.

Este orden es una propuesta de trabajo, no una afirmación de que los métodos nuevos ya estén validados ni de que deban entrar todos en producción.


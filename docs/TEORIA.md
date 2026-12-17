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

Los requisitos R01–R73 vienen de los informes del teórico (`informes/theory/REDISENO_PIPELINE.md`, `REDISENO_SECCION8.md`, `INFORME_TEORICO.md`). Las desviaciones respecto al diseño están en `docs/DESVIACIONES.md`. Las propuestas N01–N27 de este documento son una cartera de investigación: no implican que todas deban implementarse ni que sus supuestos se cumplan en cualquier conjunto de datos.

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

**Ampliaciones de descubrimiento candidatas:** N09 (LPCMCI) se centra en confusores latentes en series temporales autocorrelacionadas; N10 (J-PCMCI+) estudia varios conjuntos/contextos relacionados. Son alternativas con ámbitos distintos y se validarán frente a PCMCI+; sus resultados no deben mezclarse como votos equivalentes. Ver §10.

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
| **R70**: panel como entornos (parche) | Unidades como entornos; efectos fijos e invarianza focal. Efectos fijos no eliminan por sí solos confusión no observada; evaluar heterogeneidad entre unidades, shocks comunes y dependencia transversal (p. ej., errores agrupados/factor común según diseño). Las unidades deben ser entornos comparables para la pregunta causal. J-PCMCI+ (N10) es una alternativa de descubrimiento conjunto cuando existen varios conjuntos del mismo sistema y contextos observados/latentes; no es sinónimo de efectos fijos ni un parche automático para cualquier panel | Mooij, Magliacane y Claassen 2020; Peters et al. 2016; Günther, Ninad y Runge 2023 | — | ⏳ P1 (HP1 en SKIP) |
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
| Resumen global de «qué datos faltan» | Agrega planes por relación y prioriza variables, observaciones, entornos, unidades de panel o intervenciones de investigación según beneficio compartido, incertidumbre, coste y número de relaciones beneficiadas. No debe limitarse a sumar rankings locales ni recomendar intervenciones sin diseño y revisión humana | — | — | 💡 propuesta prioritaria |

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
| LPCMCI y J-PCMCI+ (N09–N10) | Recall con latentes/autocorrelación y generalización entre conjuntos/contextos | Gerhardus y Runge 2020; Günther et al. 2023 | — | 💡 P1/P2 según datos disponibles |
| Identificación gráfica (N11–N12) | Conjuntos de ajuste correctos y decisión correcta de identificabilidad/no identificabilidad en DAG/ADMG/CPDAG/PAG según método | Perković et al. 2015, 2018; Shpitser y Pearl 2006 | — | 💡 P1 arquitectónico |
| G-Methods (N13) | Sesgo de efectos longitudinales con confusión afectada por exposición previa; positividad y pesos | Robins, Hernán y Brumback 2000; Matsuyama et al. 2020 | — | 💡 P2 |
| Datos faltantes y selección (N14, N22) | Sesgo/cobertura bajo MCAR/MAR/MNAR y mecanismos de selección explícitos | Rubin 1976; Little y Rubin 2019; Bareinboim y Pearl 2012 | — | 💡 P1 de robustez |
| Local Projections (N15) | Sesgo-varianza y cobertura frente a VAR para respuestas dinámicas | Jordà 2005; Montiel Olea et al. 2025 | — | 💡 P2 |
| Causal Forests (N16) | Recuperación de CATE bajo heterogeneidad, overlap y confusión medida | Wager y Athey 2018 | — | 💡 P2 condicionado a tratamiento |
| Transportabilidad (N17) | Efecto transportado a dominios retenidos bajo cambios conocidos/desconocidos | Pearl y Bareinboim 2014; Bareinboim y Pearl 2016 | — | 💡 P2 |
| Descubrimiento/intervención (N18, N25) | Orientación adicional y valor de información al combinar observación con intervenciones conocidas | Hauser y Bühlmann 2012; Eberhardt 2008 | — | 💡 P2 condicionado a datos |
| Interferencia (N19) | Sesgo de ignorar spillovers y cobertura de efectos directos/indirectos/totales | Hudgens y Halloran 2008; Aronow y Samii 2017 | — | 💡 P2 para panel/red |
| Incertidumbre de grafo y cotas (N20–N21) | Efectos robustos a grafos compatibles y cobertura de conjuntos parcialmente identificados | Maathuis et al. 2009; Manski 1990 | — | 💡 P1 arquitectónico |
| Estimadores doblemente robustos (N23) | Sesgo/cobertura frente a DML y modelos paramétricos bajo errores de nuisance | Robins et al. 1994; van der Laan y Rose 2011 | — | 💡 P2 |
| Diseños cuasi-experimentales (N24) | Recuperación de efectos bajo supuestos propios de DiD, control sintético y RD | Callaway y Sant’Anna 2021; Abadie et al. 2010; Lee y Lemieux 2010 | — | 💡 P2 condicionado a diseño |
| Mediación causal (N26) | Recuperar efectos directos/indirectos bajo supuestos específicos de mediación y sensibilidad a confusión mediador–resultado | Imai, Keele y Tingley 2010; VanderWeele 2015 | — | 💡 P2 especializado |
| Tiempo continuo/irregular (N27) | Recuperar estructura/tiempos de transición en procesos con observación irregular; comparación con discretización | Nodelman, Shelton y Koller 2002 | — | 💡 P2 condicionado a datos |

---

## 9. Temas para investigar (huecos posibles)

Estos temas describen huecos o extensiones. Algunos ya están representados por propuestas N01–N27 en §10; la lista no implica que todos deban convertirse en módulos centrales.

- **Confusores latentes en series temporales:** LPCMCI (N09), especialmente cuando la autocorrelación reduce el recall de métodos tipo FCI.
- **Múltiples conjuntos y contextos:** J-PCMCI+ (N10), solo cuando los conjuntos comparten variables/sistema y se pueden formular supuestos sobre contextos comunes y específicos.
- **Identificación gráfica del efecto:** criterio generalizado de ajuste e ID algorithm (N11–N12), para separar orientación/descubrimiento de identificación del estimando.
- **Confusión dependiente del tiempo:** G-methods (N13), cuando exposiciones y confusores cambian a lo largo del seguimiento y la exposición previa afecta confusores posteriores.
- **Datos faltantes y selección:** MCAR/MAR/MNAR (N14) y sesgo por selección/atrición (N22); MAR/MNAR no se deciden de forma fiable con una prueba automática.
- **Efectos dinámicos:** Local Projections (N15), como estimador alternativo de respuestas dinámicas después de identificar el shock o intervención.
- **Heterogeneidad:** causal forests (N16), solo con tratamiento/estimando bien definido, suficiente tamaño y soporte común.
- **Transportabilidad:** N17, para saber cuándo un efecto estimado en una población/entorno puede trasladarse a otro.
- **Datos de intervención:** N18 y N25, si existen intervenciones conocidas o es posible planear experimentos; no se deben inventar etiquetas de intervención a partir de datos observacionales.
- **Interferencia entre unidades:** N19, cuando una unidad puede afectar el resultado de otras unidades del panel/red.
- **Incertidumbre del grafo y no-identificación:** N20–N21, para propagar grafos equivalentes y reportar conjuntos de efectos compatibles cuando no existe identificación puntual.
- **Estimadores doblemente robustos:** N23, como contraste de DML para efectos con tratamiento definido y confusión medida.
- **Diseños cuasi-experimentales:** N24 (DiD/event study, control sintético y discontinuidad), solo si hay tratamiento, asignación, evento o umbral que justifique el diseño.
- **Relaciones no lineales en series:** pruebas de independencia condicional no paramétricas (CMIknn, GPDC de tigramite; Runge 2018); su uso debe ser focal y presupuestado.
- **Causalidad en frecuencia:** espectral, Geweke 1982; debe interpretarse como causalidad predictiva/temporal bajo su marco, no automáticamente como efecto de intervención.
- **Datos discretos y mixtos** (R28): pruebas G² y CI mixtas.
- **Mediación causal:** N26, posible extensión posterior para separar efectos directos e indirectos, solo cuando exista un estimando de mediación y supuestos adicionales defendibles.
- **Tiempo continuo/irregular:** N27, solo si el proyecto recibe observaciones con marcas de tiempo irregulares o procesos de eventos; los modelos de tiempo continuo dependen del tipo de variable (p. ej., CTBN para estados finitos) y no son una sustitución universal de PCMCI.

## 10. Ampliaciones propuestas y cómo validarlas

Esta sección reúne propuestas que pueden someterse a pruebas. **Proponer no equivale a validar**: cada pieza empieza como `💡 propuesta` o `⏳ pendiente`, y solo pasa a `✅ en uso` después de superar criterios predefinidos en bancos independientes. Los resultados negativos también cuentan como resultado útil: pueden justificar limitar el método a ciertos escenarios o descartarlo.

Las propuestas nuevas usan identificadores locales `N01–N27`; no sustituyen ni renumeran los requisitos históricos R01–R73. Se agrupan por función: descubrimiento, identificación, estimación, calidad/selección de datos y diseños basados en intervención.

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
| **N09. LPCMCI** | Descubrimiento temporal con confusores latentes, tanto contemporáneos como rezagados; estudiar si mejora el recall de métodos actuales cuando hay autocorrelación | Comparar con PCMCI+, FCI y líneas base en DGP con latentes, autocorrelación fuerte, efectos débiles, no linealidad y diferentes T; medir precisión/recall, SHD, orientación y coste | Mantenerlo como algoritmo alternativo. Solo incorporarlo para regímenes donde mejore recall sin inflar falsos positivos y donde sus supuestos estén documentados; no convertir ausencia de arista en prueba de ausencia causal |
| **N10. J-PCMCI+** | Descubrimiento conjunto a través de varios conjuntos temporales con contextos observados o latentes | Simular sistemas con mecanismos compartidos y específicos, contextos comunes, variables no medidas y distintos tamaños/desbalances entre conjuntos; comparar análisis conjunto vs. por separado | Activarlo solo si los conjuntos representan el mismo sistema/variables y las hipótesis de contexto son defendibles. No agrupar paneles heterogéneos por defecto ni confundirlo con efectos fijos |
| **N11. Criterio generalizado de ajuste (GAC)** | Determinar conjuntos de ajuste válidos a partir de DAG, MAG, CPDAG o PAG cuando el grafo esté suficientemente especificado | Generar grafos con y sin latentes, múltiples causas, mediadores, colisionadores y aristas no orientadas; contrastar conjuntos aceptados/rechazados con verdad del DGP | No ajustar automáticamente por todas las variables. Devolver conjuntos válidos, inexistencia de conjunto válido o ambigüedad del grafo; respetar el tipo de grafo y el estimando (p. ej., efecto total/directo) |
| **N12. ID algorithm / do-calculus** | Decidir si una distribución interventional o efecto causal es identificable en un modelo gráfico con latentes y, cuando sí, derivar una fórmula | Comparar casos identificables/no identificables conocidos en DAG/ADMG; validar derivaciones contra simulaciones y un motor simbólico independiente | Separar `identifiable`, `not_identifiable` y `graph_insufficient`. Ejecutar solo sobre grafos/modelos admitidos y no presentar una fórmula identificada como efecto estimado: todavía requiere estimación e inferencia |
| **N13. G-Methods para confusión dependiente del tiempo** | Estimar efectos de exposiciones longitudinales cuando la exposición previa afecta confusores posteriores | DGP con confusores variables en el tiempo afectados por tratamiento previo; comparar MSM/IPTW, g-formula paramétrica y modelos estructurales anidados frente a regresión convencional; revisar positividad, pesos extremos y especificación | Módulo de estimación condicionado a tratamiento y estimando definidos. Exigir consistencia, intercambiabilidad secuencial y positividad; informar diagnósticos de pesos y sensibilidad. No confundir MSM con el modelo auxiliar de pesos |
| **N14. Mecanismo de datos faltantes MCAR/MAR/MNAR** | Medir cuánto alteran el descubrimiento y la estimación la ausencia de observaciones y la censura | Simular MCAR, MAR y MNAR con patrones monotónicos/no monotónicos; comparar casos completos, imputación múltiple, ponderación por observación y modelos/sensibilidad MNAR; medir sesgo, cobertura, recall y falsos positivos | No etiquetar MAR/MNAR mediante una prueba automática. Mostrar análisis principal y sensibilidad bajo mecanismos plausibles; nunca usar imputación simple como solución universal |
| **N15. Local Projections (LP)** | Estimar respuestas dinámicas por horizonte y contrastarlas con IRF del VAR | DGP lineales/no lineales, cambios de régimen, muestras pequeñas y grandes; comparar sesgo, varianza, RMSE y cobertura de bandas; probar HAC y bootstrap por bloques | Usarlo como estimador alternativo/robustez después de definir e identificar el shock. Reportar el compromiso sesgo-varianza y no afirmar que LP identifica por sí mismo el shock causal |
| **N16. Causal Forests / efectos heterogéneos (CATE)** | Detectar heterogeneidad del efecto de un tratamiento entre unidades/subpoblaciones | DGP con heterogeneidad conocida, confusión medida/no medida, solapamiento bajo y distintos tamaños; evaluar sesgo, cobertura, calibración y estabilidad fuera de muestra | Aplicar solo con tratamiento, resultado, covariables y estimando CATE definidos; exigir ignorabilidad condicional y overlap para la interpretación observacional. No usar para orientar cualquier arista del grafo |
| **N17. Transportabilidad entre poblaciones/entornos** | Determinar cuándo un efecto estimado en una población fuente puede transportarse a una población objetivo | Simular cambios de distribución de covariables, mecanismos, prevalencia y modificación del efecto; comparar transporte correcto/incorrecto y validación en dominios retenidos | Exigir describir qué mecanismos se asumen invariantes y cuáles cambian; usar diagramas de selección o fórmulas de transporte. Si los supuestos entre dominios no están identificados/justificados, reportar que la transportabilidad no está establecida |
| **N18. Descubrimiento con datos de intervención (GIES/IGSP u otros)** | Aprovechar intervenciones conocidas para orientar grafos y romper equivalencias observacionales | Comparar datos observacionales solos vs. combinados con intervenciones; variar objetivos conocidos/desconocidos, intervenciones imperfectas, efectos fuera de objetivo y tamaños de muestra | Requerir metadatos de intervención fiables y distinguir intervención aleatoria, asignación no aleatoria y cambio de entorno. No inferir que una variable fue intervenida solo por un cambio de distribución |
| **N19. Interferencia y efectos de derrame en panel/red** | Modelar que el tratamiento/exposición de una unidad puede afectar resultados de otras unidades | Simular redes/exposición entre vecinos, interferencia parcial/total y mapas de exposición correctos/incorrectos; comparar estimadores que suponen no interferencia con estimandos directos, indirectos y totales | Activar solo si existe estructura de red o mapa de exposición defendible. Declarar el supuesto de interferencia parcial cuando se use; no aplicar errores estándar independientes por unidad si hay dependencia relevante |
| **N20. Propagación de incertidumbre del grafo** | Evitar elegir arbitrariamente un DAG cuando los datos solo identifican CPDAG/PAG o varias estructuras compatibles | Generar clases de equivalencia conocidas; evaluar estabilidad de orientación y conjunto de efectos identificables a través de grafos compatibles; comparar decisión de un DAG elegido vs. conjunto | Conservar marcas/ambigüedad del CPDAG/PAG. Un efecto solo se reporta como identificado por el grafo si lo es en todas las estructuras compatibles consideradas; de lo contrario, reportar dependencia del grafo o incertidumbre |
| **N21. Identificación parcial y cotas** | Cuando el efecto puntual no es identificable, calcular cotas o conjuntos compatibles en lugar de forzar un número | Simular escenarios con identificación puntual y parcial; comparar cobertura de cotas y anchura bajo distintos supuestos; verificar casos conocidos de cotas | Reportar intervalo/conjunto identificado y supuestos que lo estrechan. No interpretar sus límites como IC estadístico: distinguir incertidumbre de muestreo de incertidumbre de identificación |
| **N22. Sesgo de selección y attrition** | Evaluar sesgo por condicionar la muestra, supervivencia, respuesta o inclusión; complementa N14, que se centra en datos faltantes | DGP con selección por exposición, resultado, confusor y colisionador; comparar casos completos, ponderación por probabilidad de selección y análisis de sensibilidad; incluir escenarios donde no se observe el mecanismo | No declarar corregido el sesgo porque el modelo de selección ajuste bien. Hacer explícitos supuestos sobre selección y variables observadas; si no se sostienen, degradar la conclusión o dar cotas |
| **N23. Estimadores doblemente robustos (AIPW/TMLE)** | Contrastar y complementar DML para estimar ATE/ATT cuando tratamiento y covariables están definidos | Comparar AIPW/TMLE, DML y estimadores paramétricos en DGP con uno o ambos modelos auxiliares mal especificados, overlap deficiente, n pequeño y confusión medida; evaluar sesgo/cobertura | No afirmar robustez frente a confusión no medida. Exigir consistencia, ignorabilidad y positividad; usar cross-fitting cuando corresponda y reportar diagnóstico de overlap y sensibilidad |
| **N24. Diseños cuasi-experimentales (DiD/event study, control sintético, RD)** | Aprovechar asignación, intervención, evento o umbral externo cuando el diseño de datos lo permita | Bancos específicos por diseño: tendencias paralelas y adopción escalonada para DiD; donantes y ajuste preintervención para control sintético; continuidad y manipulación cerca del umbral para RD | Implementar como módulos separados y condicionados a metadatos de diseño. Las pruebas de pre-tendencias no demuestran tendencias paralelas; no ejecutar estos métodos sobre correlaciones observacionales sin tratamiento/evento/umbral |
| **N25. Diseño activo de mediciones/intervenciones** | Priorizar qué medición, entorno o intervención futura reduciría más la ambigüedad causal por unidad de coste | Simular grafos ambiguos y acciones candidatas; comparar ganancia de información/identificabilidad esperada, coste y robustez frente a errores de diseño; validar recomendaciones fuera de muestra | Recomendar experimentos solo como planes sujetos a revisión humana, restricciones éticas y factibilidad. Separar valor esperado de información de garantía causal; conectar con N05 sin duplicar sus planes de medición |
| **N26. Mediación causal** | Separar efectos directos e indirectos de una exposición a través de un mediador, definiendo con precisión el estimando (natural, interventional o controlled) | DGP con mediador observado/no observado, confusión exposición–mediador, exposición–resultado y mediador–resultado; incluir confusores mediador–resultado afectados por exposición; evaluar sesgo, cobertura y sensibilidad | Módulo opcional de estimación, no de descubrimiento de aristas. Exigir orden temporal y supuestos de confusión propios del estimando; los efectos naturales requieren supuestos especialmente fuertes. Si no se sostienen, abstenerse o cambiar a un estimando interventional defendible |
| **N27. Modelos de tiempo continuo / muestreo irregular** | Evaluar si la discretización regular actual pierde información de tiempos de transición, eventos o rezagos cuando las observaciones llegan irregularmente | Crear DGP de estados finitos (CTBN), procesos de eventos y, por separado, variables continuas en tiempo continuo; comparar con discretización/interpolación y modelos regulares; variar frecuencia, intervalos faltantes y error en marcas de tiempo | Mantenerlo como módulo de investigación condicionado al tipo de dato. CTBN aplica a procesos de estados finitos; procesos puntuales o modelos de estado continuo requieren familias distintas. No tratar un CTBN como DAG acíclico ni atribuir causalidad estructural sin supuestos de identificación específicos |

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
10. **Descubrimiento no es identificación ni estimación.** LPCMCI, J-PCMCI+ y otros algoritmos producen estructuras/relaciones bajo supuestos; GAC/ID evalúan si un estimando se identifica desde un grafo; G-Methods, LP, AIPW/TMLE o causal forests estiman parámetros/efectos para estimandos concretos. Una etapa no sustituye a las otras.
11. **No forzar un DAG único cuando solo se identifica una clase.** Conservar CPDAG/PAG y marcas de aristas. Si el efecto cambia entre grafos compatibles, reportar ambigüedad o conjuntos de efectos, no una orientación elegida arbitrariamente (N20).
12. **No-identificabilidad no significa efecto cero.** Cuando el efecto puntual no esté identificado, estudiar si existen cotas útiles (N21), separando incertidumbre de identificación de intervalos de confianza por muestreo.
13. **LPCMCI y J-PCMCI+ tienen ámbitos distintos.** LPCMCI trata confusores latentes en series temporales; J-PCMCI+ aprende conjuntamente varios conjuntos/contextos. Ninguno corrige automáticamente mala medición, selección o heterogeneidad arbitraria.
14. **G-Methods requieren un problema longitudinal definido.** Especificar tratamiento/exposición, tiempos, confusores, resultado y estimando; comprobar positividad secuencial y estabilidad de pesos. Una regresión con pesos no basta si el modelo de tratamiento está mal especificado o hay confusión no medida.
15. **Datos faltantes y selección no son exactamente lo mismo.** N14 modela ausencia/censura; N22 estudia el mecanismo de inclusión/selección y el condicionamiento en colisionadores. Pueden coexistir y deben diagnosticarse por separado.
16. **Causal forests no descubren flechas generales.** Estiman heterogeneidad de un efecto de tratamiento bien definido; no sustituyen al descubrimiento causal ni eliminan confusión no medida.
17. **Transportabilidad necesita supuestos entre dominios.** La estabilidad predictiva o una distribución de covariables parecida no demuestra que el efecto causal se transporte.
18. **Interferencia rompe la unidad independiente estándar.** En paneles/redes, definir la exposición a vecinos o el mapa de spillovers antes de estimar; no asumir SUTVA/no interferencia sin justificación.
19. **Los diseños cuasi-experimentales son condicionales al diseño.** DiD, RD y control sintético solo se ejecutan cuando hay intervención/evento, umbral, unidades de comparación y periodos adecuados; no se activan por detectar una correlación fuerte.
20. **LP no identifica automáticamente shocks.** Es una forma de estimar respuestas dinámicas; la interpretación causal depende de la identificación del shock/exposición y su especificación. Sus intervalos pueden ser más anchos que los del VAR en muestras finitas.
21. **La intervención debe estar documentada.** Para N18/N25 registrar asignación, fecha, objetivo, cumplimiento, posibles efectos fuera de objetivo y si la intervención fue aleatoria. Un cambio de distribución no prueba que hubo intervención sobre una variable concreta.
22. **AIPW/TMLE/DML no resuelven confusión no medida.** La doble robustez se refiere a ciertos modelos auxiliares bajo supuestos causales; no es protección universal contra sesgo de diseño.
23. **Los métodos de identificación necesitan un grafo y un estimando explícitos.** Registrar tratamiento, resultado, población, efecto total/directo/condicional y variables disponibles antes de invocar GAC o ID. Un grafo ambiguo puede producir respuesta ambigua.
24. **El plan de medición debe separar observación e intervención.** La ganancia esperada de información de N25 no es una recomendación automática de intervenir: requiere valoración de riesgos, ética, coste y factibilidad fuera del motor estadístico.
25. **Mediación exige supuestos distintos del efecto total.** La aleatorización de la exposición no elimina por sí sola la confusión mediador–resultado. Registrar confusores de exposición–mediador, exposición–resultado y mediador–resultado, así como confusores del mediador–resultado afectados por la exposición; definir si se estima efecto natural, interventional o controlado.
26. **Tiempo continuo no es una única familia de modelos.** CTBN se dirige a variables de estados finitos; eventos puntuales y variables continuas necesitan modelos y supuestos diferentes. El modelo de transición probabilística no se convierte automáticamente en un modelo causal identificado.

### 10.2 Separación arquitectónica recomendada

Las nuevas capacidades deben añadirse como módulos separados y conectados por contratos explícitos, no como una única votación de algoritmos:

1. **Descubrimiento:** PCMCI/PCMCI+, LiNGAM, FCI, LPCMCI y J-PCMCI+ proponen grafos o relaciones dentro de sus ámbitos.
2. **Representación de incertidumbre:** almacenar DAG, CPDAG, PAG o MAG según el resultado real; conservar orientación parcial y procedencia por algoritmo.
3. **Identificación:** GAC determina si hay conjuntos de ajuste válidos; ID/do-calculus estudia la identificabilidad de la distribución/efecto en el modelo gráfico adecuado.
4. **Estimación:** elegir estimador en función del estimando y diseño: DML/AIPW/TMLE, G-Methods, LP, causal forest o estimadores de diseños cuasi-experimentales.
5. **Diagnóstico y sensibilidad:** revisar positividad, especificación, datos faltantes/selección, interferencia, confusión no medida e incertidumbre del grafo.
6. **Reporte:** distinguir evidencia de dependencia, orientación, identificación del estimando, estimación numérica e incertidumbre. No colapsar todo en una sola puntuación.

Cada módulo debe declarar entradas, salida tipada, supuestos, población objetivo, estimando, presupuesto y motivos de abstención. La salida `no evaluable` es preferible a fabricar una clasificación cuando falta el diseño necesario.

### 10.3 Referencias iniciales para las propuestas N09–N27

- Gerhardus, A. y Runge, J. (2020). *High-recall causal discovery for autocorrelated time series with latent confounders*. NeurIPS 2020 (LPCMCI).
- Günther, W., Ninad, U. y Runge, J. (2023). *Causal Discovery for Time Series from Multiple Datasets with Latent Contexts*. UAI 2023 (J-PCMCI+).
- Perković, E. et al. (2015, 2018). *A Complete Generalized Adjustment Criterion*; *Complete Graphical Characterization and Construction of Adjustment Sets in Markov Equivalence Classes of Ancestral Graphs*.
- Shpitser, I. y Pearl, J. (2006). *Identification of Joint Interventional Distributions in Recursive Semi-Markovian Causal Models*.
- Robins, J. M., Hernán, M. A. y Brumback, B. (2000). *Marginal Structural Models and Causal Inference in Epidemiology*.
- Rubin, D. B. (1976). *Inference and Missing Data*; Little, R. J. A. y Rubin, D. B. (2019). *Statistical Analysis with Missing Data*.
- Jordà, Ò. (2005). *Estimation and Inference of Impulse Responses by Local Projections*; Montiel Olea et al. (2025). *Local Projections or VARs? A Primer for Macroeconomists*.
- Wager, S. y Athey, S. (2018). *Estimation and Inference of Heterogeneous Treatment Effects using Random Forests*.
- Pearl, J. y Bareinboim, E. (2014/2016). Trabajos sobre transportabilidad y generalización causal mediante diagramas de selección.
- Hauser, A. y Bühlmann, P. (2012). *Characterization and Greedy Learning of Interventional Markov Equivalence Classes of DAGs*.
- Hudgens, M. G. y Halloran, M. E. (2008). *Toward Causal Inference With Interference*; Aronow, P. M. y Samii, C. (2017), inferencia bajo interferencia.
- Manski, C. F. (1990). *Nonparametric Bounds on Treatment Effects*.
- Bareinboim, E. y Pearl, J. (2012). Trabajos sobre control de sesgo de selección en inferencia causal.
- Robins et al. (1994), estimadores aumentados; van der Laan, M. J. y Rose, S. (2011), *Targeted Learning*.
- Callaway, B. y Sant’Anna, P. H. C. (2021), DiD con variación temporal en el tratamiento; Abadie et al. (2010), control sintético; Lee y Lemieux (2010), regresión discontinua.
- Imai, K., Keele, L. y Tingley, D. (2010). *A General Approach to Causal Mediation Analysis*.
- Nodelman, U., Shelton, C. R. y Koller, D. (2002). *Continuous Time Bayesian Networks*.

### 10.4 Criterios comunes para todos los métodos nuevos

Antes de programar una propuesta, definir: (a) estimando o decisión que pretende mejorar; (b) supuestos y escenarios donde debería funcionar; (c) escenarios donde se espera que falle; (d) línea base; (e) métricas primarias y secundarias; (f) presupuesto computacional; y (g) criterio de aceptación/rechazo. Separar escenarios de desarrollo y evaluación final para evitar ajustar el método al mismo banco usado para declararlo exitoso.

Como mínimo, los bancos deben incluir nulas conocidas para estimar falsos positivos, mecanismos causales conocidos para medir recall, confusores observados y latentes, cambios de régimen, diferentes tamaños muestrales, dependencias temporales y condiciones de ruido relevantes. Para módulos de identificación/estimación deben incluir además grafos y estimandos conocidos, solapamiento, selección, pérdida de seguimiento, heterogeneidad y, cuando corresponda, intervenciones o interferencia. Reportar resultados desglosados, no solo un promedio global. Las evaluaciones finales deben reservar DGP/semillas/escenarios que no se usaron para desarrollar ni ajustar el método.

## 11. Orden de ejecución recomendado

El orden propuesto separa el cierre del núcleo actual de los experimentos y de las extensiones que necesitan datos/diseños especiales. No es una obligación de implementar todo; cada etapa tiene una compuerta de decisión.

1. **Cerrar la validez del núcleo:** N01 (Wilson para H10′), N02 (auditoría de desacuerdos/FN), N06 (matriz de confusión por clase) y revisar falsos positivos/recall por escenario. Sin estos resultados, no ampliar la clasificación.
2. **Completar la vuelta 9 del eje C:** R69 (quiebres como entornos), R70 (panel como entornos) y R71 (anclas/instrumentos), con los controles ya descritos. Validar R61 (KPSS/Johansen/Toda–Yamamoto) y R68 (HSIC por pares) según el tipo de serie.
3. **Separar descubrimiento de identificación:** prototipar N09 (LPCMCI) y N10 (J-PCMCI+) en los escenarios que correspondan; después N20 (incertidumbre del grafo), N11 (GAC) y N12 (ID). Prioridad arquitectónica alta porque evitan convertir un grafo parcial en una afirmación de efecto identificable.
4. **Robustez temporal y de factores:** N03 (CPSS vs. bootstrap por bloques), N04 (proxy rezagado con derivación), N07 (frecuencia temporal) y N15 (Local Projections frente a VAR, si el pipeline necesita respuestas dinámicas).
5. **Robustez de datos y diseño:** N14 (faltantes), N22 (selección) y N19 (interferencia en panel/red). Priorizar estos módulos si el pipeline recibirá datos reales con pérdida de seguimiento, muestreo selectivo o unidades interdependientes.
6. **Estimación causal longitudinal y alternativa:** N13 (G-Methods) y N23 (AIPW/TMLE), solo después de formalizar tratamiento, resultado, población y estimando; N16 (causal forests) después de validar ATE/CATE y soporte común.
7. **Generalización y experimentación:** N17 (transportabilidad), N18 (descubrimiento con intervenciones) y N25 (diseño activo de mediciones/intervenciones), cuando existan varios dominios o posibilidades reales de obtener intervenciones.
8. **Diseños específicos:** N24 (DiD/event study, control sintético y RD) solo para conjuntos con diseño cuasi-experimental identificable. Mantener diferencias en diferencias y R73 como extensiones especializadas, no como pruebas universales.
9. **Alcance posterior:** N21 (cotas/identificación parcial) en paralelo con N20 si los grafos ambiguos son frecuentes; N26 (mediación) y N27 (tiempo continuo/irregular) solo si esos estimandos y tipos de datos aparecen en el uso real. Después investigar causalidad espectral y frecuencias mixtas según necesidades y coste.

### 11.1 Compuerta de decisión por propuesta

Para cada Nxx, registrar una decisión versionada:
- **Implementar en núcleo:** aporta mejora reproducible, tiene supuestos verificables/declarables, coste aceptable y supera bancos independientes.
- **Implementar como módulo opcional:** es útil solo para ciertos tipos de datos o diseños; se activa por requisitos explícitos.
- **Mantener como investigación:** la teoría es prometedora pero la evidencia, el software o el coste no bastan.
- **Descartar o posponer:** no mejora líneas base, no se puede validar de forma convincente o duplica una capacidad ya cubierta.

Un resultado negativo no es fracaso: delimita el dominio donde el método no debe usarse. No se deben rebajar umbrales después de ver el banco final ni seleccionar la versión que más favorezca H10′ sin informar el coste en recall y errores de otras clases.

Este orden es una propuesta de trabajo, no una afirmación de que los métodos nuevos ya estén validados ni de que deban entrar todos en producción.

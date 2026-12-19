# `causal_pipeline`: teoría, arquitectura y programa de validación para descubrimiento causal automatizado

> **Actualización (18 dic 2026):** los hallazgos de las vueltas 9 a 11 (calibración de pruebas, testigo Y, salvaguardas, resultado de cierre, invarianza, potencia y datos reales) están consolidados en la **sección 15**. Donde contradigan secciones anteriores, manda la sección 15.


**Versión:** rediseño conceptual basado en `TEORIA_ampliada.md`  
**Propósito:** especificación metodológica para evolucionar el pipeline; no afirma que las propuestas estén implementadas ni validadas.

## 0. Principio rector y alcance del proyecto

`causal_pipeline` es un **motor de descubrimiento de estructuras causales a partir de datos**. Su tarea principal es recibir una tabla, series temporales, panel o conjunto de datos compatible y producir uno o varios **grafos causales candidatos**, con sus direcciones justificadas, ambigüedades, diagnósticos, estabilidad y supuestos.

El usuario **no tiene que proporcionar**:
- una variable de tratamiento;
- una variable de resultado;
- un ATE, ATT, CATE u otro estimando;
- una hipótesis causal por arista;
- un DAG inicial;
- conocimiento experto del dominio ni restricciones causales manuales.

El sistema puede aceptar metadatos descriptivos opcionales —por ejemplo, columna temporal, identificador de unidad, frecuencia de muestreo, dominios o etiquetas de intervención conocidas— porque describen cómo se recolectaron los datos. No son una teoría causal impuesta por el usuario. El conocimiento previo debe ser opcional, estar apagado por defecto y quedar separado del resultado puramente data-driven.

**“Sin teoría previa” no significa “sin supuestos”.** Ningún algoritmo puede deducir de forma universal y única la causalidad de cualquier distribución observacional. Cada familia utiliza supuestos matemáticos: Markov causal, fidelidad, suficiencia causal o tolerancia a latentes, aciclicidad, estacionariedad, independencia del ruido, no gaussianidad, invariancia, escala temporal adecuada, entre otros. El pipeline no debe ocultarlos: debe declarar cuáles usa, cuáles se diagnostican y cuáles quedan como `nv` (no verificables directamente con esos datos).

La promesa correcta del proyecto no es «recuperar siempre la verdad causal», sino:

> **Descubrir, contrastar y representar las estructuras causales compatibles con los datos y con supuestos explícitos, sin forzar una dirección ni un grafo único cuando la información no los identifica.**

### 0.1 Objetivo primario frente a capacidades secundarias

| Capa | Pregunta | ¿Es parte del objetivo principal? | ¿Requiere tratamiento/resultado? |
|---|---|---:|---:|
| Descubrimiento | ¿Qué estructura causal es compatible con los datos? | **Sí** | No |
| Orientación | ¿Qué flechas se pueden justificar y cuáles permanecen ambiguas? | **Sí** | No |
| Confusión/latentes | ¿Qué patrones son compatibles con confusores no observados? | **Sí** | No |
| Validación | ¿La estructura se replica y resiste diagnósticos? | **Sí** | No |
| Identificación gráfica | Dado un grafo y un estimando, ¿el efecto estaría identificado? | Secundaria | Sí, para un efecto concreto |
| Estimación de efectos | ¿Cuál es el tamaño de un efecto específico? | Secundaria | Sí |
| Diseño experimental activo | ¿Qué nueva medición/intervención reduciría la ambigüedad? | Extensión opcional | Requiere definir una acción posible |

Los módulos de identificación y estimación se conservan como extensiones útiles, pero **no deben bloquear ni condicionar el descubrimiento principal**. No se debe pedir al usuario un tratamiento o resultado para generar el grafo.

## 1. Contrato funcional: entrada, procesamiento y salida

### 1.1 Entrada mínima

- Datos en formato tabular o temporal con columnas identificables.
- Identificación de filas y columnas sin pérdida silenciosa.
- Tipo de dato estimado automáticamente; el usuario puede corregirlo si el detector se equivoca.

### 1.2 Metadatos opcionales que sí importan

| Metadato | Uso | ¿Puede inferirse? |
|---|---|---|
| Índice de tiempo / marcas temporales | Orden temporal y rezagos | A veces; debe confirmarse si es ambiguo |
| ID de unidad/persona/sensor | Panel y dependencia dentro de unidad | A veces por estructura, no siempre con certeza |
| Frecuencia de muestreo | Elegir rezagos y advertir aliasing/agregación | Puede estimarse, pero requiere validación |
| Etiqueta de entorno/cohorte/régimen | Métodos multi-entorno e invariancia | No debe inventarse |
| Etiqueta de intervención conocida | Métodos interventional (GIES/IGSP) | Solo con metadatos fiables |
| Coordenadas o matriz de vecindad | Dependencia espacial/red | No deducir vecindad causal solo por proximidad |
| Unidades físicas y diccionario de variables | Interpretación y transformaciones seguras | No siempre inferible; no es requisito para descubrir |

### 1.3 Salida principal

El resultado primario debe ser un **paquete de grafos y evidencias**, no una única imagen con flechas forzadas:

1. `graph_candidates`: uno o varios grafos candidatos.
2. `graph_type`: `DAG`, `CPDAG`, `PAG`, `MAG`, grafo temporal desplegado, grafo-resumen o grafo por ventanas, según lo que realmente entregue el método.
3. `edge_evidence`: evidencia de adyacencia, orientación, método, test, estabilidad, replicación, supuestos y contradicciones por arista.
4. `unresolved_edges`: relaciones cuya dirección o presencia no se identifica con suficiente evidencia.
5. `latent_confounding_flags`: patrones compatibles con confusión latente; no etiquetar un latente específico como descubierto si el método solo indica posibilidad.
6. `diagnostics`: estacionariedad, no linealidad, normalidad/no gaussianidad, ruido residual, cambios de mecanismo, faltantes, selección, medición y potencia.
7. `assumption_ledger`: supuestos usados, diagnosticados, incumplidos y `nv`.
8. `stability_report`: variación por bootstrap/submuestreo, partición, semillas y algoritmo.
9. `abstentions`: métodos o aristas que el sistema decidió no evaluar y el motivo.
10. `measurement_plan`: qué dato adicional podría reducir la ambigüedad, con coste e incertidumbre, sin prometer identificación.

### 1.4 Representación de aristas y grafos

- **DAG:** solo cuando el método y sus supuestos justifican un grafo acíclico completamente orientado.
- **CPDAG:** representa una clase de equivalencia de DAG bajo suficiencia causal; las aristas no orientadas conservan ambigüedad.
- **PAG:** representa equivalencia bajo posibles variables latentes/selección, con marcas de extremos; no equivale a identificar el confusor concreto.
- **MAG:** grafo ancestral máximo usado en la representación de relaciones observadas con latentes/selección.
- **Grafo temporal desplegado:** distingue `X_t → Y_(t+1)` de una relación contemporánea; puede ser acíclico aunque el sistema dinámico tenga retroalimentación entre tiempos.
- **Grafo-resumen:** agrega ventanas/rezagos y debe conservar la información temporal detallada en otra salida.

No convertir un CPDAG/PAG a DAG por conveniencia visual. Si una interfaz necesita mostrar flechas provisionales, deben marcarse explícitamente como una extensión o elección no identificada.

### 1.5 Registro obligatorio por arista

Cada arista candidata debe guardar, como mínimo:

- variables, rezago y tipo de relación (contemporánea/temporal);
- evidencia de adyacencia y test condicional empleado;
- orientación y base identificadora (tiempo, v-estructura, LiNGAM, ANM, invariancia, intervención documentada, etc.);
- algoritmos que la apoyan, contradicen o no pueden evaluar;
- frecuencia de selección y de orientación en remuestreos;
- resultado en D y confirmación en C;
- posible confusión latente, factor común y controles negativos;
- diagnósticos relevantes y supuestos no verificables;
- clase heredada 1–5, subestado y explicación legible.

Una frecuencia bootstrap de 0.9 **no es automáticamente una probabilidad del 90 % de que la arista sea causal**. Es estabilidad bajo ese mecanismo de remuestreo. Del mismo modo, un `p-value` no es la probabilidad de que la hipótesis causal sea verdadera.

## 2. Límites epistemológicos que el software debe respetar

### 2.1 Equivalencia observacional

Con datos observacionales y supuestos habituales, distintas estructuras pueden inducir la misma distribución observada. PC suele devolver un CPDAG y FCI un PAG en vez de determinar todas las flechas. La dirección completa requiere información o asimetrías adicionales, y estas también dependen de supuestos.

### 2.2 Qué significa «sin un gramo de teoría» en el producto

Significa **sin teoría del dominio ni hipótesis del usuario como requisito**. No significa que el algoritmo pueda prescindir de:
- supuestos sobre independencia condicional y fidelidad;
- supuestos sobre variables latentes y selección;
- supuestos temporales y de frecuencia;
- restricciones de forma funcional o distribución del ruido;
- hipótesis sobre estabilidad/invariancia entre entornos.

El sistema debe autoseleccionar familias por tipo de datos y diagnósticos, no por conocimiento semántico inventado. Debe exponer los supuestos usados y permitir que el resultado sea «no identificado».

### 2.3 Lenguaje permitido en el informe

Preferir:
- «compatible con una dirección `X → Y` bajo los supuestos A y B»;
- «adyacencia replicada, dirección no identificada»;
- «patrón compatible con confusión latente»;
- «la dirección cambia entre métodos/particiones»;
- «no hay evidencia suficiente para orientar».

Evitar:
- «se demostró que X causa Y» a partir de observación solamente;
- «se descartaron todos los confusores»;
- «no existe relación» cuando el estudio tiene baja potencia;
- «el consenso de algoritmos demuestra causalidad».

## 3. Arquitectura objetivo del pipeline

| Módulo | Responsabilidad | Salida | Estado recomendado |
|---|---|---|---|
| `data_audit` | Integridad, tipos, fechas, unidades, faltantes, duplicados y detección de anomalías | Informe de calidad | Núcleo |
| `modality_router` | Distinguir tabular, temporal, panel, multi-entorno, mixto, espacial, composicional o irregular | Plan de métodos aplicables | P1 |
| `preprocessing` | Transformaciones aprendidas solo en D y aplicadas sin reajuste en C | Datos transformados + registro | Núcleo |
| `diagnostics` | Estacionariedad, tendencias, cambio de régimen, linealidad, gaussianidad, colinealidad, ruido y potencia | Diagnósticos | Núcleo |
| `ci_test_registry` | Tests de independencia condicional según tipo y supuestos | Evidencia de independencia | P1 experimental |
| `discovery_families` | Ejecutar métodos constraint-based, score-based, híbridos, funcionales y temporales cuando apliquen | Grafos candidatos | Núcleo + P1 |
| `graph_ensemble` | Conservar CPDAG/PAG y procedencia; resumir desacuerdos sin votación ciega | Conjunto de grafos/evidencias | P1 |
| `split_confirm` | Descubrir en D y confirmar en C con hueco/bloques apropiados | Evidencia independiente | Núcleo |
| `stability` | Bootstrap/submuestreo por bloques/unidades y estabilidad de aristas/orientaciones | Estabilidad | Núcleo |
| `latent_and_selection` | Evaluar factores, confusión latente, selección y proxies | Alertas y alternativas | Núcleo + experimental |
| `graph_uncertainty` | Propagar múltiples grafos y equivalencias | Ambigüedad estructural | P1 |
| `sensitivity` | Sensibilidad a confusión no medida, errores y especificación | Robustez | Núcleo + extensiones |
| `measurement_plan` | Qué dato/entorno/replicación ayudaría más | Plan por arista y global | Núcleo + N05/N25 |
| `post_discovery_identification` | GAC/ID sobre grafos y estimandos concretos | Identificable/no identificable | Opcional posterior |
| `post_discovery_estimators` | G-methods, DML/AIPW/TMLE, LP, causal forests y diseños específicos | Efectos estimados | Opcional posterior |
| `reporting` | Informe reproducible y lenguaje calibrado | Informe + grafos | Núcleo |

La arquitectura separa descubrimiento de identificación y estimación. Un estimador de efectos no puede añadir por sí solo flechas al grafo de descubrimiento; un método de descubrimiento no proporciona automáticamente un efecto numérico.

## 4. Enrutamiento automático por modalidad de datos

| Datos detectados | Familia primaria | Alternativas/contrastes | Advertencias esenciales |
|---|---|---|---|
| Tabla transversal continua | PC/PC-stable, GES/FGES, FCI/GFCI, LiNGAM/ANM si aplican | NOTEARS/DAGMA, CAM/SCORE | Markov equivalence; latentes; no asumir causal sufficiency |
| Tabla discreta/categórica | PC/FCI con tests discretos, score-based Bayesian networks | GFCI, modelos mixtos | Cardinalidad, tablas escasas y potencia de tests G² |
| Datos mixtos | Tests CI mixtos y modelos gráficos mixtos | GFCI y métodos compatibles | Evitar convertir ordinales/categorías a números continuos sin justificación |
| Series multivariadas regulares | PCMCI+, VARLiNGAM, LPCMCI | TiMINo, DYNOTEARS, cMLP/TCDF, tsFCI | Estacionariedad, rezagos, autocorrelación, agregación y variables no observadas |
| Series no estacionarias / varios regímenes | CD-NOD, ICP/invariancia, R69 como diagnóstico de segmentos | J-PCMCI+ en conjuntos comparables | Un cambio de distribución no demuestra una intervención ni un entorno causal válido |
| Panel / varias unidades | Métodos temporales por unidad y multi-dataset si procede | J-PCMCI+, ICP, factores comunes | Dependencia transversal, shocks comunes, heterogeneidad e interferencia |
| Intervenciones conocidas | GIES/IGSP y algoritmos interventional | Comparación observacional vs. interventional | Solo usar etiquetas verificadas de intervención; no inferirlas de un cambio de distribución |
| Datos espaciales/red | Modelos que incluyan estructura de vecindad/exposición | Factores espaciales y análisis de sensibilidad | Coordenadas no bastan para inferir vecindad causal |
| Composicionales | Transformación log-ratio apropiada y tests posteriores | Modelos específicos para composiciones | La restricción de suma puede inducir dependencia espuria |
| Eventos/tiempo irregular | Métodos puntuales, CTBN o modelos de estado, según variable | N27 y modelos temporales específicos | No interpolar sin cuantificar la distorsión ni tratar todas las modalidades como CTBN |

El router recomienda métodos **antes de observar el resultado confirmatorio C**. Si la elección de familia depende de resultados descubiertos en D, debe quedar registrada y la inferencia en C debe evaluar el procedimiento completo, no solo el algoritmo ganador.

## 5. Evidencia para orientar una flecha

Una orientación debe indicar qué asimetría la respalda:

| Base de orientación | Puede aportar | Limitación |
|---|---|---|
| Orden temporal / rezago | Orientar relaciones entre tiempos distintos | La frecuencia de muestreo puede ocultar o invertir la apariencia temporal; no siempre identifica contemporáneas |
| V-estructura / colisionador | Orientar ciertas flechas en CPDAG/PAG | Depende de fidelidad y de no cometer errores en conjuntos separadores |
| Lineal + ruido no gaussiano independiente (LiNGAM) | Orientación en clases de SEM lineales | Falla o pierde identificación con gaussianidad, dependencia de ruidos, latentes y especificación incorrecta |
| Modelos de ruido aditivo (ANM/RESIT/CAM/TiMINo) | Asimetría causa-ruido en algunos modelos no lineales | No cubre toda no linealidad; puede fallar con ruido dependiente, latentes o modelos post-noise no aditivos |
| Invariancia entre entornos | Padres causales pueden conservar mecanismo cuando cambian otros mecanismos | Requiere entornos comparables y cambios informativos; invarianza no es automáticamente exogeneidad |
| Intervención documentada | Puede romper equivalencias y orientar | Requiere conocer asignación, objetivo, cumplimiento y posibles efectos fuera de objetivo |
| Información no estacionaria / cambio de distribución | Puede revelar cambios independientes de mecanismos | Puede confundirse con tendencia común, mezcla de poblaciones, medición cambiante o selección |
| Entropía/CCM/Granger/medidas espectrales | Evidencia de dependencia direccional/predictiva | No son por sí solas identificación de causalidad estructural |

**Regla:** si ninguna base identificadora resulta aplicable, la arista permanece sin orientación causal. No se orienta por correlación simple, por el signo del coeficiente ni por la mera precedencia en una serie agregada.

## 6. Principios de validación de extremo a extremo

1. Separar desarrollo, confirmación y evaluación final independiente. Ningún hiperparámetro ni umbral se ajusta mirando el banco final.
2. Usar D/C con hueco temporal o por unidades según el diseño; para datos temporales, evitar mezcla aleatoria que filtre autocorrelación.
3. Evaluar el pipeline completo, incluido router, selección de pruebas, umbrales, consenso y clasificación; no evaluar solo el estimador final.
4. Reportar resultados por régimen de DGP, tamaño muestral, número de variables, densidad, latentes, no linealidad, gaussianidad, faltantes, selección y frecuencia temporal.
5. Medir por separado adyacencia, orientación, confusión latente, estabilidad, falsos positivos, falsos negativos y capacidad de abstenerse.
6. Comparar contra líneas base simples y fuertes; ninguna familia debe ganar por el mismo supuesto que se usó para generar todos los datos de prueba.
7. Mantener escenarios fuera de distribución y de fallo deliberado. El método debe saber cuándo no funciona.
8. Repetir con semillas y réplicas múltiples; publicar intervalos y dispersión, no solo la mejor corrida.
9. En datos reales sin grafo verdadero conocido, presentar análisis de plausibilidad/replicación/intervención; no convertir un grafo experto discutible en verdad absoluta.
10. Un método nuevo se acepta solo cuando mejora un objetivo predefinido sin degradar de forma inaceptable otras métricas, especialmente falsos positivos, recall y abstención.

## 7. Nuevas teorías y métodos para experimentar (N28–N48)

Los métodos siguientes amplían N01–N27 y el inventario R01–R73. No son órdenes de implementación ni votos adicionales para el consenso. Cada uno debe competir en escenarios donde sus supuestos sean apropiados y también probarse en escenarios donde se espera que falle.

| ID | Método / familia | Qué podría aportar al descubrimiento | Validación y límites | Prioridad inicial |
|---|---|---|---|---|
| **N28** | **GES / FGES (búsqueda por puntuación)** | Buscar clases de equivalencia de grafos maximizando una puntuación (p. ej., BIC) con operaciones de añadir/eliminar/reorientar aristas. Aporta una familia diferente a PC/FCI y puede escalar con variantes rápidas | Comparar con PC, GFCI y verdad del DGP en lineales/no lineales, densidades, n/p y latentes. GES clásico suele depender de suficiencia causal y supuestos de score; FGES no debe tratarse como robusto a latentes por defecto | P1 |
| **N29** | **GFCI y MMHC (métodos híbridos)** | Combinar búsqueda por puntuación y tests CI; GFCI incorpora una etapa FCI para tolerar posibles latentes, mientras MMHC combina aprendizaje de vecindarios y búsqueda por puntuación | Comparar recuperación de skeleton, orientación, latentes, coste y sensibilidad a los tests CI. No asumir que el componente híbrido hereda todas las garantías de cada pieza | P1 |
| **N30** | **NOTEARS, DAGMA, GOLEM y GraN-DAG** | Aprendizaje de DAG mediante optimización continua/diferenciable; pueden ser útiles con muchas variables y SEM parametrizados | Evaluar óptimos locales, escalado, umbral de aristas, sensibilidad a hiperparámetros, ruido y variables latentes. Contrastar DAG aprendido con CPDAG/PAG y métodos clásicos. Una restricción de aciclicidad no demuestra causalidad ni resuelve confusión | P1 experimental |
| **N31** | **Suite funcional no lineal: RESIT, CAM, SCORE y post-nonlinear ANM** | Probar asimetrías funcionales más allá de LiNGAM y ANM focal de N08: regresión + independencia de residuos, modelos aditivos y métodos basados en score de densidad | Crear DGP lineales/no lineales, additive/non-additive, gaussianos/no gaussianos, con heterocedasticidad y latentes. Medir orientación errónea, calibración del test residuo-causa y coste. Activar solo con supuestos compatibles | P1 experimental |
| **N32** | **Banco de tests de independencia condicional (CI) y selector validado** | Sustituir dependencia de un único test por una batería: correlación parcial/Fisher-z, G²/χ², HSIC/KCI, CMIknn, GPDC y tests mixtos según tipo de datos | Medir tamaño empírico bajo nula, potencia, sensibilidad a dimensión del conjunto de ajuste, autocorrelación y datos mixtos. El selector se decide con diagnósticos de D y se congela antes de C. Controlar multiplicidad y selección adaptativa | P1 muy alta |
| **N33** | **Aprendizaje bayesiano de estructura y promedio de grafos** | Obtener distribuciones posteriores sobre estructuras o clases de equivalencia, en vez de elegir un único grafo ganador; BGe/BDeu y MCMC son líneas de partida | Verificar recuperación y calibración en DAGs conocidos; sensibilidad a priors, espacio de grafos, score y convergencia MCMC. La probabilidad posterior es condicional al modelo/prior, no una probabilidad objetiva de causalidad | P2 |
| **N34** | **Invariance Causal Prediction (ICP), IGSP/UT-IGSP y métodos multi-entorno** | Aprovechar cambios entre cohortes/regímenes para identificar conjuntos de padres o mejorar orientaciones sin pedir teoría del dominio | Simular cambios en mecanismos causales y no causales, confusores compartidos, shifts de covariables y entornos mal etiquetados. Requiere entornos comparables e informativos; no tratar unidades arbitrarias como entornos | P1/P2 |
| **N35** | **Métodos temporales no lineales y neuronales: cMLP, TCDF, NTS-NOTEARS, DYNOTEARS, tsFCI** | Cubrir mecanismos temporales no lineales, alta dimensión y posibles confusores latentes con familias diferentes a PCMCI/VARLiNGAM | Evaluar en los mismos DGP, medir ventana y grafo-resumen, selección de rezagos, estabilidad, interpretabilidad y coste. Las redes neuronales pueden capturar predictibilidad pero no convierten automáticamente sus pesos/atenciones en flechas causales | P1 experimental |
| **N36** | **DOTS (Diffusion Ordered Temporal Structure)** | Enfoque reciente de descubrimiento temporal que explora múltiples órdenes causales mediante métodos basados en difusión/score matching; candidato para contrastar grafos temporales | Prototipo de investigación, aún no núcleo. Verificar código, reproducibilidad, escala, supuestos de estacionariedad/ruido y generalización más allá de los bancos publicados. Repetir en un benchmark independiente y comparar con PCMCI+, LPCMCI, TiMINo y DYNOTEARS | P2 experimental |
| **N37** | **Transfer Entropy / Directed Information** | Detectar dependencia predictiva dirigida y posibles relaciones no lineales que tests lineales no capturan | Usar como diagnóstico complementario a PCMCI/CI, con corrección por historia, sesgo de estimación, longitud de serie, discretización y confusores comunes. Nunca usar TE/DI sola para afirmar una arista causal estructural | P2 diagnóstico |
| **N38** | **Convergent Cross Mapping (CCM)** | Investigar causalidad en sistemas dinámicos no lineales/deterministas donde la reconstrucción de estados pueda contener información de variables acopladas | Banco específico con sistemas dinámicos, acoplamiento, sincronización, drivers comunes, observaciones ruidosas y longitud temporal. No es método general para datos tabulares; sincronización y drivers comunes pueden generar interpretaciones engañosas | P3 muy especializado |
| **N39** | **Granger espectral / causalidad en frecuencia** | Examinar qué bandas de frecuencia aportan dependencia predictiva dirigida en series temporales | Contrastar con estructura temporal conocida; variar frecuencia, longitud, estacionariedad, filtrado y factores comunes. Reportar predictibilidad espectral, no identificación causal estructural por sí sola | P2/P3 |
| **N40** | **Descubrimiento espacial y control de confusión espacial** | Modelar dependencia espacial, factores geográficos compartidos, vecinos y propagación entre unidades | Requiere coordenadas/matriz de vecindad o definición de red con procedencia clara. Comparar modelos con/sin factores espaciales y errores espaciales; no equiparar proximidad con causalidad | P3 según datos |
| **N41** | **Grafo causal con variables mixtas, ordinales y categóricas** | Evitar convertir indiscriminadamente categorías a números y permitir CI/score compatibles con variables discretas, continuas y ordinales | Construir DGP de variables mixtas, categorías raras, ordinalidad y n pequeño. Comparar discretización, tests mixtos y modelos gráficos mixtos; medir sesgo de codificación y potencia | P1 si el input lo requiere |
| **N42** | **Datos composicionales y transformaciones log-ratio** | Evitar dependencias espurias por variables que suman una constante (porcentajes, proporciones, microbioma, presupuestos) | Crear DGP composicional y no composicional, ceros estructurales y distintos métodos de tratamiento de ceros; comparar descubrimiento en escala cruda vs. log-ratio. Registrar transformación y su interpretación | P2 según datos |
| **N43** | **Feedback, ciclos y modelos dinámicos** | Distinguir retroalimentación real de un DAG temporal desplegado; evaluar modelos cíclicos de equilibrio o procesos dinámicos | Comparar DAG con rezagos, dynamic Bayesian networks, CTBN para estados finitos y modelos estructurales cíclicos solo donde aplique. No romper ciclos arbitrariamente para forzar un DAG transversal | P2 experimental |
| **N44** | **Tests robustos: colas pesadas, outliers, heterocedasticidad y dependencia** | Reducir aristas falsas por valores extremos, distribuciones pesadas, varianza cambiante y tests CI mal calibrados | Comparar correlación robusta/rangos, métodos kernel, permutaciones apropiadas y bootstrap por bloques. Eliminar outliers no es la solución por defecto: conservar, modelar y hacer sensibilidad | P1 |
| **N45** | **Calibración de grafos y abstención selectiva** | Convertir estabilidad, score y evidencia en un reporte calibrado; permitir abstenerse cuando la evidencia no alcance el nivel fijado | En simulación, calibrar probabilidades solo si se emiten probabilidades (Brier, log score, reliability curves); evaluar selective risk vs. cobertura. Separar probabilidad posterior, frecuencia de bootstrap y puntuación de evidencia | P1 muy alta |
| **N46** | **Curvas de potencia y suficiencia de muestra por arista/grafo** | Evitar tratar una arista no detectada como inexistente cuando la muestra no tiene potencia suficiente | Variar n, p, densidad, efecto, ruido y latentes; trazar potencia/recall vs. n y estabilidad. Reportar `insufficient_power` o `not_evaluable` en lugar de clase 5 por defecto | P1 muy alta |
| **N47** | **Nonlinear ICA / cambios auxiliares no estacionarios** | Explorar si señales auxiliares como tiempo, contexto o regímenes permiten identificar componentes latentes no lineales y sus dependencias | Validar solo en DGP que satisfagan las condiciones de identificabilidad (cambios suficientes/independientes, variable auxiliar informativa, etc.). Comparar con factores lineales, CD-NOD y LPCMCI; evitar prometer recuperación general de latentes | P3 investigación |
| **N48** | **Router y ensemble basado en aplicabilidad, no en mayoría** | Elegir familias/tests según modalidad y diagnósticos predefinidos; conservar resultados separados y construir una matriz de evidencia por arista | Simular casos donde los métodos discrepan por supuestos, no gaussianidad, no linealidad, latentes, muestreo y potencia. Medir si el router reduce falsos positivos/FN frente a ejecutar todos y votar. El router también debe evaluarse en holdout | P1 arquitectónico |

### 7.1 Qué métodos no deben entrar como «votos causales»

- **Granger, Transfer Entropy, Directed Information y Granger espectral:** describen información predictiva dirigida bajo condiciones concretas. Pueden apoyar diagnóstico temporal, pero un driver común omitido puede producir dirección predictiva sin causalidad directa.
- **CCM:** se reserva para sistemas dinámicos no lineales concretos y debe superar pruebas de sincronización, driver común y tamaño de serie.
- **TCDF, cMLP y otras redes neuronales:** sus pesos, atención o importancia de variables no equivalen automáticamente a flechas causales; deben validarse con intervenciones sintéticas y estabilidad.
- **NOTEARS/DAGMA/GOLEM:** la optimización de una matriz acíclica puede producir un DAG matemáticamente válido pero causalmente incorrecto si el modelo está mal especificado o hay latentes.
- **Bayesian graph averaging:** su incertidumbre depende de priors, likelihood, parametrización y cobertura del espacio de grafos.
- **P-values de tests CI:** no son votos entre métodos; deben integrarse en un procedimiento de selección y multiplicidad previamente definido.

### 7.2 Orden de experimentación de N28–N48

1. **N32 + N44 + N46:** fiabilidad de tests CI, robustez a datos difíciles y potencia. Sin tests fiables, cualquier algoritmo constraint-based hereda el error.
2. **N28 + N29:** añadir familias score-based e híbridas para que el proyecto no dependa solo de tests CI.
3. **N31 + N35:** ampliar modelos funcionales/no lineales y temporales con una comparación controlada.
4. **N48 + N45 + N33:** router por supuestos, evidencia trazable y calibración/abstención del grafo.
5. **N30 + N34 + N36:** optimización continua, invariancia y métodos temporales recientes; solo tras tener bancos exigentes.
6. **N41–N43:** activar según tipo de datos real recibido.
7. **N37–N40 y N47:** conservar como líneas especializadas; no convertirlas en núcleo salvo evidencia clara de mejora.

## 8. Reglas de diseño para que el grafo sea más creíble

### 8.1 No usar un consenso ingenuo

El pipeline debe crear por arista una matriz como esta:

| Campo | Ejemplo de interpretación |
|---|---|
| `adjacency_support` | Métodos aplicables que encuentran la relación |
| `adjacency_contradiction` | Métodos aplicables que la eliminan |
| `orientation_support` | Evidencias que orientan en el sentido propuesto |
| `orientation_conflict` | Métodos que sugieren la dirección contraria |
| `not_applicable` | Métodos cuyos supuestos/modalidad no corresponden |
| `stability` | Frecuencia bajo el remuestreo definido |
| `replication` | Repetición en C/holdout y otros entornos comparables |
| `latent_flag` | Evidencia compatible con confusión/latente |
| `failure_reasons` | Poca potencia, test mal calibrado, no estacionariedad, etc. |

No sumar todos estos campos en un «causal confidence» opaco. Si se necesita un ranking, mostrar dimensiones separadas y explicar su calibración.

### 8.2 Conservar ambigüedad gráfica

- Las marcas `o→`, `↔`, `—` y las orientaciones parciales tienen significado; no reemplazarlas por flechas definitivas.
- Mantener el CPDAG/PAG y, si se generan DAGs compatibles, guardarlos como conjunto.
- Una flecha solo se considera robusta si se sostiene en confirmación y la base identificadora está documentada.
- Si métodos válidos discrepan, mostrar las orientaciones alternativas.

### 8.3 Controlar selection bias y fuga de información

- Aprender transformaciones, imputaciones, selección de variables, rezagos y umbrales en D; aplicarlos a C sin reajustar.
- Si se selecciona el test o algoritmo tras revisar D, la validación C debe evaluar todo el proceso adaptativo.
- No buscar repetidamente hasta conseguir la dirección deseada.
- Mantener un banco final completamente oculto al desarrollo.
- En tiempo, dividir por bloques y dejar huecos adecuados; en panel, separar unidades o grupos cuando la dependencia intragrupo lo exija.

### 8.4 No equiparar estabilidad con verdad

Una arista puede ser estable y estar sesgada por un confusor común, una variable omitida, selección o error de medición. La estabilidad es condición útil, no suficiente.

### 8.5 Reportar niveles distintos de evidencia

1. Dependencia estadística.
2. Adyacencia compatible con el grafo.
3. Orientación compatible con una base identificadora.
4. Resistencia a confusión/selección bajo diagnósticos concretos.
5. Replicación y estabilidad.
6. Supuestos no verificables.

Un buen resultado puede tener alta evidencia de adyacencia y baja evidencia de orientación. El reporte debe permitir esa combinación.

## 9. Revisión del sistema de clases 1–5

Se conserva el sistema heredado para compatibilidad, pero las definiciones deben interpretarse con cautela:

| Clase heredada | Definición recomendada y lenguaje público |
|---|---|
| **1** | Dependencia replicada; dirección identificada bajo una base explícita; no se detecta confusión relevante en las pruebas disponibles. No significa que todos los confusores posibles hayan sido descartados. |
| **2** | Dependencia replicada con patrón compatible con factor común/confusión; la relación directa no queda respaldada como tal en el modelo evaluado. No afirmar que un latente concreto fue identificado salvo evidencia adicional. |
| **3** | Dependencia replicada y orientación respaldada, pero confusión residual/no medida no descartada. |
| **4** | Dependencia replicada, pero dirección no identificada; reportar CPDAG/PAG o marca no orientada. |
| **5** | No confirmada o probable artefacto. Debe incluir subestado: `not_replicated`, `artifact_suspected`, `insufficient_power`, `not_evaluable` o `invalid_test`. No agrupar baja potencia con evidencia de inexistencia. |

La clase 1 debe decir «sin confusor detectado bajo los supuestos y diagnósticos declarados», no «confusor descartado» en sentido absoluto. La clase 5 no debe tratar una falta de potencia como falsación.

## 10. Módulos secundarios que no deben contaminar el descubrimiento primario

Se conservan en la cartera porque pueden ser valiosos una vez que el usuario solicite estudiar efectos específicos; no se piden como entrada para construir grafos.

| Familia | Métodos | Condición de uso |
|---|---|---|
| Identificación gráfica | GAC, ID algorithm, do-calculus (N11–N12) | Se requiere grafo, tratamiento, resultado y estimando explícitos |
| Estimación longitudinal | MSM/IPTW, g-formula, structural nested models (N13) | Tratamiento repetido, confusión dependiente del tiempo y estimando definido |
| Efectos dinámicos | Local Projections (N15) | Shock/estimando causal definido; no descubre por sí solo el shock |
| Heterogeneidad | Causal Forests/CATE (N16) | Tratamiento, resultado, covariables y supuestos claros |
| Transportabilidad | N17 | Población fuente/objetivo y mecanismos invariantes especificados |
| Intervención | GIES/IGSP (N18) | Datos interventional etiquetados de forma fiable; opcional para el modo principal |
| Interferencia | N19 | Red/exposición entre unidades y estimando de derrame |
| Cotas | N21 | Efecto parcialmente identificado y supuestos de acotación |
| Estimadores doblemente robustos | AIPW/TMLE (N23) | Tratamiento/resultado y confusión medida; no corrigen latentes por sí solos |
| Diseños cuasi-experimentales | DiD, control sintético, RD (N24) | Diseño de asignación/evento/umbral con supuestos propios |
| Mediación | N26 | Mediador temporalmente definido y supuestos adicionales |
| Proximal causal | R72 | Proxies válidos y condiciones de bridge; no es un detector universal de latentes |
| Instrumentos | R71/2SLS | Justificación sustantiva y pruebas de relevancia/exclusión; no inferir validez solo de los datos |

Estos módulos pueden consumir el grafo descubierto como insumo, pero su ejecución no debe modificar retrospectivamente la orientación del grafo primario sin una nueva etapa de validación documentada.

## 11. Programa de bancos sintéticos y benchmarks

### 11.1 Familias de DGP mínimas

- lineal gaussiano; lineal no gaussiano; varianzas de ruido iguales/desiguales;
- no lineal aditivo; no lineal no aditivo; post-nonlinear;
- ruido heterocedástico, colas pesadas y outliers;
- latentes contemporáneos y rezagados; factores débiles/fuertes; confusores locales/globales;
- variables observadas que son hubs o mediadores; colisionadores;
- cambios de mecanismo, cambio solo de marginales y cambio de medición;
- no estacionariedad, tendencias, raíz unitaria, cointegración y cambio estructural;
- feedback dinámico, relaciones contemporáneas y distintos retrasos causales;
- muestreo irregular, frecuencia baja, agregación y aliasing temporal;
- datos mixtos, discretos, ordinales, composicionales y espaciales;
- datos faltantes MCAR/MAR/MNAR, censura y selección por colisionador;
- error de medición en nodos y variables proxy;
- heterogeneidad de mecanismos entre unidades/entornos e interferencia;
- alta dimensión, grafos densos/esparsos y distintos n/p.

### 11.2 Escenarios deliberados de fallo

Incluir explícitamente:
- gaussianidad que elimina la identificabilidad de LiNGAM;
- confusión latente que viola causal sufficiency;
- no linealidad que rompe pruebas lineales;
- ruido dependiente que rompe ANM/LiNGAM;
- causalidad contemporánea no identificable por orden temporal;
- frecuencia de muestreo que oculta el rezago causal;
- shift de distribución sin cambio del mecanismo causal;
- mecanismos que cambian y rompen invariancia;
- prueba CI con p-valores descalibrados por alta dimensión;
- selección adaptativa que sobreajusta el banco;
- falta de potencia que produce ausencia de arista;
- múltiples DAGs observacionalmente equivalentes.

El sistema debe abstenerse o degradar la conclusión en estos casos. Una precisión alta en escenarios favorables no compensa falsos positivos catastróficos en escenarios no compatibles.

### 11.3 Benchmarks

Usar bancos sintéticos generados desde DGP conocidos y benchmarks públicos adecuados a cada modalidad. Para series temporales, el TSCD Benchmark proporciona un marco de comparación entre algoritmos como PCMCI/PCMCI+, VARLiNGAM, DYNOTEARS, TCDF, TiMINo, CAM y métodos recientes; debe verificarse la versión, protocolo y disponibilidad de cada dataset antes de reproducir resultados. Los datos reales sin grafo verdadero no deben evaluarse con una «verdad» experta como si fuera absoluta: se usan para replicación, coherencia externa, sensibilidad y contraste con intervenciones conocidas si existen.

### 11.4 Métricas

| Dimensión | Métricas |
|---|---|
| Adyacencia | Precision, recall, F1, FDR/FPR, SHD de skeleton |
| Orientación | Arrow precision/recall, reversals, SHD dirigido, SID si corresponde |
| Equivalencia | Distancia a CPDAG/PAG/MAG verdadero cuando se conozca |
| Calibración | Brier/log score/reliability solo si hay probabilidades bien definidas |
| Estabilidad | Frecuencia de selección/orientación y variación entre bloques/semillas |
| Abstención | Cobertura vs. error selectivo; tasa de `not_evaluable` correctamente asignada |
| Robustez | Rendimiento por escenario, cambio de régimen, latentes, n/p y no linealidad |
| Eficiencia | Tiempo, memoria, escalabilidad, sensibilidad al presupuesto |
| Clase | Matriz 5×5, precisión/recall/F1 por clase y subestado de clase 5 |

No reducir todas las métricas a una única puntuación que pueda ocultar un recall bajo o una orientación errónea.

## 12. Roadmap recomendado para la arquitectura redefinida

### Fase 0 — Congelar y auditar lo que existe

1. Documentar R01–R73 por implementación real, desviación y prueba asociada.
2. Confirmar D/C, hueco, transformaciones entrenadas en D y confirmación limpia en C.
3. Completar N01 (Wilson), N02 (desacuerdo/FN), N06 (matriz de confusión) y N45/N46 (abstención y potencia).
4. Revisar que ninguna clase 1/5 haga afirmaciones absolutas sobre confusores o ausencia de relación.

### Fase 1 — Mejorar la base estadística

1. N32: banco de tests CI y calibración bajo nulas reales.
2. N44: robustez a outliers, colas pesadas y heterocedasticidad.
3. N48: router por aplicabilidad y matriz de evidencia, sin mayoría ciega.
4. N28/N29: GES/FGES y GFCI/MMHC como familias alternativas.
5. N33: promedio bayesiano de grafos como informe de incertidumbre, si el coste es viable.

### Fase 2 — Resolver mejor latentes y no linealidad

1. R69/R70/R71 con salvaguardas.
2. N09 LPCMCI y N31 suite funcional no lineal.
3. N34 invariancia multi-entorno y N10 J-PCMCI+ donde los datos sean adecuados.
4. N30 NOTEARS/DAGMA/GOLEM como contraste, no como reemplazo inmediato.

### Fase 3 — Fortalecer estructuras temporales

1. N35: comparar TiMINo, DYNOTEARS, cMLP, TCDF y tsFCI.
2. R61 y N07: estacionariedad, frecuencia y agregación temporal.
3. N36 DOTS como experimento de investigación con benchmark externo.
4. N37/N39 como diagnósticos predictivos; N38 CCM solo en sistemas dinámicos apropiados.

### Fase 4 — Datos especiales y extensiones posteriores

1. N41/N42/N40 si los usuarios entregan datos mixtos, composicionales o espaciales.
2. N43 si aparecen ciclos/feedback no representables por el grafo temporal habitual.
3. N14/N22 y N47 para faltantes/selección y latentes no lineales.
4. GAC/ID, G-Methods, AIPW/TMLE y otros estimadores como módulos posteriores a la pregunta causal específica.

### Compuerta de decisión por propuesta

Cada método debe terminar en una de cuatro decisiones versionadas:
- **Núcleo:** mejora reproducible, supuestos explícitos, coste adecuado y validación independiente.
- **Opcional:** mejora solo en una modalidad o escenario bien identificado.
- **Investigación:** promesa teórica, pero falta evidencia o reproducibilidad.
- **Descartar/posponer:** no mejora líneas base o añade falsos positivos/coste sin beneficio.

No rebajar umbrales después de mirar el banco final. Un resultado negativo delimita el ámbito del método; no debe ocultarse.

## 13. Referencias bibliográficas iniciales y fuentes de orientación

La bibliografía de R01–R73 y N01–N27 se conserva en el Anexo A. Para las nuevas familias N28–N48, comenzar por:

- Huber, M. (2024). *An introduction to causal discovery*. Journal of Economic Surveys. Introducción a descubrimiento causal data-driven y sus supuestos.
- Chickering, D. M. (2002). *Optimal structure identification with greedy search*. Journal of Machine Learning Research. GES y búsqueda de clases de equivalencia.
- Tsamardinos, I. et al. (2006). Trabajos sobre MMHC y aprendizaje híbrido de estructura.
- Ramsey, J. et al. (2012). Trabajos de GFCI y descubrimiento híbrido con variables latentes.
- Zheng, X. et al. (2018). *DAGs with NO TEARS: Continuous Optimization for Structure Learning*. NeurIPS.
- Bello, K. et al. (2022). *DAGMA: Learning DAGs via M-matrices and a Log-Determinant Constraint*. NeurIPS.
- Rolland, P. et al. (2022). *Score Matching Enables Causal Discovery of Nonlinear Additive Noise Models*. ICML/PMLR.
- Hoyer, P. et al. (2008). *Nonlinear causal discovery with additive noise models*. NeurIPS.
- Bühlmann, P. et al. (2014). *CAM: Causal additive models, modeling assumptions and causal discovery with additive models*. Annals of Statistics.
- Zhang, K. et al. (2020). *Causal Discovery from Heterogeneous/Nonstationary Data*. Journal of Machine Learning Research (CD-NOD).
- Assaad, C. K., Devijver, E. y Gaussier, E. (2023). *Survey and Evaluation of Causal Discovery Methods for Time Series*. IJCAI.
- Sanchez, P. P. et al. (2025, preprint). *Causal Ordering for Structure Learning From Time Series* (DOTS). Tratar como trabajo reciente en evaluación, no como consenso establecido.
- Schreiber, T. (2000). *Measuring Information Transfer*. Physical Review Letters. Transfer entropy como medida de transferencia de información, no identificación causal universal.
- Sugihara, G. et al. (2012). *Detecting Causality in Complex Ecosystems*. Science. Convergent cross mapping en sistemas dinámicos.
- Peters, J., Bühlmann, P. y Meinshausen, N. (2016). *Causal inference by using invariant prediction*. Journal of the Royal Statistical Society: Series B.
- Künsch, H. R. (1989). *The jackknife and the bootstrap for general stationary observations*. Annals of Statistics.

## Anexo A. Inventario técnico existente y propuestas previas

El siguiente inventario conserva la información de R01–R73 y N01–N27 que ya estaba en `TEORIA_ampliada.md`. Se mantiene para trazabilidad; las decisiones de alcance y prioridad de este rediseño prevalecen cuando se distingue descubrimiento principal de identificación/estimación posterior.

### A1. Preparación de los datos

| Método | Teoría y supuestos | Referencia | Código | Estado |
|---|---|---|---|---|
| Estandarización con registro (R11) | Escala comparable; se guarda la transformación para aplicar la misma en C | — | `api.discover` | ✅ |
| Diagnósticos previos (R16): raíz unitaria (ADF), determinismo, colinealidad | Las pruebas de independencia condicional suponen estacionariedad; las series I(1) se diferencian o se marcan, nunca se callan | Dickey y Fuller 1979 | `discovery/diagnostics.py` | ✅ |
| Toda–Yamamoto, KPSS y Johansen (R61) | Complementan ADF: KPSS contrasta estacionariedad como hipótesis nula; Johansen estima el rango de cointegración; Toda–Yamamoto permite contrastar no causalidad de Granger en niveles con rezagos aumentados, bajo sus condiciones. No prueban causalidad estructural por sí solos | Toda y Yamamoto 1995; Kwiatkowski et al. 1992; Johansen 1991 | — | ⏳ P1 |
| Estacionalidad en Z (R58) | La estacionalidad común produce correlación espuria; se controla | — | `hypotheses` (artefacto estacional) | 🟡 |
| Presupuesto de rezagos y complejidad (R18, R47) | Con p·τ grande frente a T el VAR no se identifica: se limita τ_max y se avisa | — | `api.Budget` | ✅ |

### A2. Descubrimiento de candidatos (en D)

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

### A3. Confirmación (en C)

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

### A4. Eje B: dirección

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

### A5. Eje C: confusores ocultos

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

### A6. Diagnósticos de cada relación (columna `supuestos`)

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

### A7. Sensibilidad y «qué medir»

| Método | Teoría | Referencia | Código | Estado |
|---|---|---|---|---|
| **Valor de robustez (RV)** y cotas con referencia (R54) | Qué tan fuerte tendría que ser un confusor no medido (en R² parcial) para anular el efecto, comparado con la covariable observada más fuerte | Cinelli y Hazlett 2020 (JRSS-B) | `sensitivity.py` | ✅ |
| **Plan de medición** (R67) | Por relación (clases 1–4; la 4 «sin dirección»): perfil del confusor, huella del factor, entorno necesario (n_r por potencia, cambio de varianza ≥ ρ_v), anclas y panel | Cinelli y Hazlett 2020; Peters et al. 2016 | `plan.py` | ✅ |
| Tamaño de régimen n_r | Potencia: n ≈ 2·z²·Var(β̂)/Δβ² | — | `plan.n_regime` | ✅ |
| Mapa de identificabilidad (R66) | Qué fuentes F1–F9 están disponibles en estos datos y por qué | Inclán y Tiao 1994 (quiebres) | `idmap.py` | ✅ |
| Resumen global de «qué datos faltan» | Agrega planes por relación y prioriza variables, observaciones, entornos, unidades de panel o intervenciones de investigación según beneficio compartido, incertidumbre, coste y número de relaciones beneficiadas. No debe limitarse a sumar rankings locales ni recomendar intervenciones sin diseño y revisión humana | — | — | 💡 propuesta prioritaria |

### A8. Validación (bancos)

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

### A9. Temas para investigar (huecos posibles)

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

### A10. Ampliaciones propuestas y cómo validarlas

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

#### A10.1 Correcciones metodológicas y salvaguardas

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

#### A10.2 Separación arquitectónica recomendada

Las nuevas capacidades deben añadirse como módulos separados y conectados por contratos explícitos, no como una única votación de algoritmos:

1. **Descubrimiento:** PCMCI/PCMCI+, LiNGAM, FCI, LPCMCI y J-PCMCI+ proponen grafos o relaciones dentro de sus ámbitos.
2. **Representación de incertidumbre:** almacenar DAG, CPDAG, PAG o MAG según el resultado real; conservar orientación parcial y procedencia por algoritmo.
3. **Identificación:** GAC determina si hay conjuntos de ajuste válidos; ID/do-calculus estudia la identificabilidad de la distribución/efecto en el modelo gráfico adecuado.
4. **Estimación:** elegir estimador en función del estimando y diseño: DML/AIPW/TMLE, G-Methods, LP, causal forest o estimadores de diseños cuasi-experimentales.
5. **Diagnóstico y sensibilidad:** revisar positividad, especificación, datos faltantes/selección, interferencia, confusión no medida e incertidumbre del grafo.
6. **Reporte:** distinguir evidencia de dependencia, orientación, identificación del estimando, estimación numérica e incertidumbre. No colapsar todo en una sola puntuación.

Cada módulo debe declarar entradas, salida tipada, supuestos, población objetivo, estimando, presupuesto y motivos de abstención. La salida `no evaluable` es preferible a fabricar una clasificación cuando falta el diseño necesario.

#### A10.3 Referencias iniciales para las propuestas N09–N27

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

#### A10.4 Criterios comunes para todos los métodos nuevos

Antes de programar una propuesta, definir: (a) estimando o decisión que pretende mejorar; (b) supuestos y escenarios donde debería funcionar; (c) escenarios donde se espera que falle; (d) línea base; (e) métricas primarias y secundarias; (f) presupuesto computacional; y (g) criterio de aceptación/rechazo. Separar escenarios de desarrollo y evaluación final para evitar ajustar el método al mismo banco usado para declararlo exitoso.

Como mínimo, los bancos deben incluir nulas conocidas para estimar falsos positivos, mecanismos causales conocidos para medir recall, confusores observados y latentes, cambios de régimen, diferentes tamaños muestrales, dependencias temporales y condiciones de ruido relevantes. Para módulos de identificación/estimación deben incluir además grafos y estimandos conocidos, solapamiento, selección, pérdida de seguimiento, heterogeneidad y, cuando corresponda, intervenciones o interferencia. Reportar resultados desglosados, no solo un promedio global. Las evaluaciones finales deben reservar DGP/semillas/escenarios que no se usaron para desarrollar ni ajustar el método.

### A11. Orden de ejecución recomendado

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

#### A11.1 Compuerta de decisión por propuesta

Para cada Nxx, registrar una decisión versionada:
- **Implementar en núcleo:** aporta mejora reproducible, tiene supuestos verificables/declarables, coste aceptable y supera bancos independientes.
- **Implementar como módulo opcional:** es útil solo para ciertos tipos de datos o diseños; se activa por requisitos explícitos.
- **Mantener como investigación:** la teoría es prometedora pero la evidencia, el software o el coste no bastan.
- **Descartar o posponer:** no mejora líneas base, no se puede validar de forma convincente o duplica una capacidad ya cubierta.

Un resultado negativo no es fracaso: delimita el dominio donde el método no debe usarse. No se deben rebajar umbrales después de ver el banco final ni seleccionar la versión que más favorezca H10′ sin informar el coste en recall y errores de otras clases.

Este orden es una propuesta de trabajo, no una afirmación de que los métodos nuevos ya estén validados ni de que deban entrar todos en producción.


## 14. Nota final de gobernanza metodológica

Este documento es una cartera y especificación de validación, no una certificación de que cada técnica sea correcta para cada dataset. El modo principal debe seguir funcionando sin que el usuario declare tratamiento, resultado o hipótesis de dominio. Los metadatos temporales/de panel/intervención pueden mejorar la elección de métodos, pero deben quedar registrados como metadatos y nunca inferirse con certeza cuando son ambiguos.

El criterio de éxito de `causal_pipeline` no es producir el grafo más denso ni el más dirigido. Es producir el conjunto más informativo de estructuras candidatas que pueda defenderse con los datos disponibles, identificar dónde los métodos fallan, controlar falsos descubrimientos y abstenerse de inventar flechas.

## 15. Hallazgos de las vueltas 9 a 11 (actualización del 18 de diciembre de 2026)

Esta sección consolida lo que se aprendió después de la 8b. El detalle (diseños, tablas, criterios pre-registrados e interpretaciones) está en `informes/iter/informe_09.md`, `informe_10.md` e `informe_11.md`. Los hallazgos que no hay que redescubrir también están en la skill `auditoria-supuestos`.

### 15.1 Calibración de las pruebas de independencia condicional (IT9-8; informe_09)
- **Ninguna prueba está calibrada en todos los escenarios** (Shah y Peters 2020). Tamaño bajo H0 con α = 0.05:
  - Fisher z: 0.46 con heterocedasticidad, 0.36 con autocorrelación sin modelar, 1.0 con confusión no lineal;
  - con heterocedasticidad, solo `robust` (GCM con varianza de White) queda calibrada (0.038);
  - con autocorrelación, solo `neff`.
- **La confusión no lineal no es un problema de calibración sino de especificación.** Ninguna prueba lineal la quita; hace falta ajustar no linealmente por Z (§15.4, IT10-11).

### 15.2 Dirección (IT10-2 y IT10-3; informe_10)
- **LiNGAM orienta al revés** con ruido de localización y escala (heterocedástico).
- **PC con Fisher z** crea v-estructuras falsas con heterocedasticidad y con confusión no lineal. En HH2, 26 de las 26 erróneas vienen de ahí.
- **Retirar la base LiNGAM no basta** si el reemplazo usa la misma prueba mal calibrada. El GCM lineal no arregla la confusión no lineal y tiene menos potencia que Fisher z con datos lineales (experimentos 5 a 7, no integrados).
- **En datos reales esto se confirmó:** la mayoría de las orientaciones de la clase 3 vienen de la no gaussianidad, y ahí aparecen las inversiones (Sachs; suelos: yeso ↔ conductividad). Ver §15.9, E1.

### 15.3 Exclusión de la confusión: factores y testigo Y (IT10-6c, IT10-8, IT10-9, IT10-13, D9 y D10; informe_10)
- **`descartada[factores]`** solo excluye factores pervasivos. Un latente local, con 2 o 3 hijos, es invisible para esa guardia por diseño.
- **Lo que excluye un latente local es un testigo de estructura Y** (Mani, Cooper y Spirtes 2006; Zhang 2008). Se pide:
  - w ⟂ w2 y w ⫫̸ w2 | s;
  - **w ⫫̸ t | Z₁**, donde Z₁ son los otros padres de t. Exigir solo la dependencia marginal fabrica testigos por caminos a través de otros padres (D3);
  - w ⟂ t | {s} ∪ Z₁.
- **En series,** el testigo se evalúa sobre las innovaciones del VAR (IT10-8).
- **Límite conocido:** las casi-violaciones de fidelidad. Una cancelación de caminos hace pasar por independiente una dependencia (D9: el testigo X6 tenía r marginal ≈ 0.01 pese a tener relaciones con sus hermanos).
  - Exigir 2 testigos (IT10-13) no lo resuelve: se rechazó en diseño (12/20).
  - **Las dos falsas de la corrida de cierre son de este tipo.**
- **Costo:** la clase 1 tabular se reduce a cerca de un tercio, y el resto pasa a la clase 3.

### 15.4 Salvaguardas sobre la clase 1 (IT10-10, IT10-11 e IT10-12; informe_10)
- **Markov local (IT10-10).** En series con rezago ≥ 1, si el pasado de la fuente predice t dado Z ∪ {s}, la fila no entra a la clase 1 (confusor persistente o padre omitido).
- **Ajuste no lineal por Z (IT10-11).** Además del ajuste lineal, la dependencia debe sostenerse con un GCM sobre B-splines cúbicas aditivas de Z, al mismo umbral BY.
- **Z sin posibles colisionadores (IT10-12).** Si un vecino común c de s y t está en Z, la dependencia debe sostenerse también con Z∖{c}, uno a la vez. Quitar todos a la vez elimina también al confusor verdadero (la primera regla falló su prueba unitaria: 20/20 falsas).

### 15.5 Multiplicidad y umbral de la clase 1 (IT10-5 e IT10-7; informe_10)
- **BY controla la FDR sobre todas las replicadas,** no sobre el subconjunto de la clase 1 (Benjamini y Bogomolov 2014). La clase 1 usa su propio umbral: q/5 (`CLASS1_Q_DIV = 5`).
- **Un piso evaluado con pocas aristas es optimista.** Para que el Wilson inferior al 95 % llegue a 0.90 hacen falta n ≥ 35 aristas sin errores, unas 56 con 1 error o unas 75 con 2.

### 15.6 Protocolo de evaluación y resultado de cierre (informe_10)
- **Correcta** = la arista existe en el modelo verdadero y tiene la dirección correcta. La precisión por solo existencia es informativa.
- **Bloques de semillas:**
  - de desarrollo (ya vistos);
  - de confirmación (uno nuevo por experimento);
  - de cierre (1000, 1100, 1200, 2000, 2100, 2200 y 2300), usados **una sola vez**.
- **El criterio se fija antes de correr y no se ajusta.**
- **Resultado de cierre** (wip-10 = 97c3191): clase 1 con **102/104 correctas = 0.981, IC de Wilson al 95 % [0.933, 0.995]**. La meta (Wilson inferior ≥ 0.90) se cumple. Las 2 falsas son de confusor latente; ninguna está invertida.
- **Advertencia:** Wilson no corrige la agrupación por réplica. Como sensibilidad, sin el bloque más grande quedan 70/71, con Wilson inferior 0.924.

### 15.7 Invarianza entre entornos (IT11-6; informe_11). Estado: investigación
- **La teoría** (Peters, Bühlmann y Meinshausen 2016; Ghassami et al. 2017): si el entorno E desplaza a s y no actúa sobre t, la regresión t ~ s + pa(t) es invariante y la inversa no. La asimetría orienta y excluye la confusión.
- **En la práctica:**
  - con un solo padre, funciona (prueba unitaria: causal 16/20; confusor, E sobre t e invertida 0/20);
  - en DAG realistas (caso HE1) su recall es ≈ 0, porque la prueba usa los padres de t **estimados**, y cualquier padre omitido o hijo mal orientado rompe la invarianza (n = 1500 tiene potencia para detectarlo);
  - ICP, además, no prueba la exclusión: `icp_parent = True` aparece en aristas falsas cuyo destino está desplazado.
- **Lo que haría falta:** búsqueda tipo ICP sobre subconjuntos de la frontera de Markov y una prueba de exclusión. No está integrada.

### 15.8 Potencia y tamaño de muestra (IT11-7; informe_11)
- **Teoría** (Fisher z unilateral al umbral BY): el n mínimo crece con 1/atanh(r)² y solo de forma logarítmica con el número de candidatas.
  - r = 0.5: n ≈ 100;
  - r = 0.3: n ≈ 300;
  - r = 0.2: n ≈ 700;
  - r = 0.1: n ≈ 2,700;
  - r = 0.05: n ≈ 11,000.

  Pasar de 10 a 500 variables sube n en ≈ 15 %.
- **Medido** (SCM lineal ER, p de 10 a 60, n de 500 a 10,000):
  - recall de las clases 1+3: de 0.41–0.58 (n = 500) a 0.57–0.81 (n = 10,000);
  - precisión de las clases 1+3: 0.83 (Wilson [0.81, 0.85]);
  - por fuerza: r ≥ 0.3 desde n = 500; r de 0.2 a 0.3 con n ≈ 1,000–2,000; r de 0.1 a 0.2 con n ≈ 5,000–10,000.
- **El límite de la clase 1 es estructural, no de tamaño de muestra.** Su recall (0–8 %) no crece con n: hace falta un testigo Y o un factor pervasivo, y en grafos dispersos casi no aparecen.
- **Consecuencia:** en datos reales, la clase 1 necesita información externa (entornos o intervenciones, exógenas, orden temporal). Sin ella, que esté vacía es el comportamiento honesto.

### 15.9 Datos reales: lo que se observó (IT11-2, IT11-5 e IT11-10; informe_11)
- **GATS** (comercio agrícola T-MEC, mensual 1994–2025, 21 series):
  - 6 aristas en D y ninguna replica en C;
  - el placebo con sustitutos de fase aleatoria da 0;
  - con n ≈ 190 por mitad solo se detecta r ≳ 0.28.
- **Sachs (2005):**
  - clase 1 = 0;
  - clase 3 con 6/20 correctas: los supuestos se violan (intervenciones mezcladas, retroalimentación, nodos no medidos).
- **Suelos (HWSD v2, D1):**
  - de 57,116 filas, solo 564 perfiles distintos;
  - las identidades de textura salen como artefacto;
  - ORG_CARBON → CEC_SOIL y ORG_CARBON → BULK (−) aparecen con la dirección correcta;
  - yeso ↔ conductividad sale invertida;
  - las identidades por cociente no se detectan.
- **Errores y causas** (síntesis del Teórico):
  - **E1:** la orientación por LiNGAM en la clase 3;
  - **E2:** la detección de determinismo es solo lineal;
  - **E3:** la clase 1 está vacía, que es el límite de §15.8;
  - **E4:** la compuerta de linealidad es quizá redundante con IT10-11;
  - **E5:** invarianza (§15.7);
  - **E6:** pseudorréplica no avisada;
  - **E7:** la precisión de la clase 3 baja en datos reales.
- **Ningún error afectó a la clase 1:** no hubo ninguna arista falsa de la clase 1 en datos reales.

### 15.10 Datos de entrada: reglas
- **Ceros:** los flujos truncados (ceros eliminados) fabrican dependencia; los meses sin registro se llenan con 0 explícito.
- **Duplicados:** las filas duplicadas o los valores representativos repetidos son **pseudorréplica**. Inflan la significancia sin aportar información; se quitan los duplicados o se avisa.
- **Aumento sintético:** los datos sintéticos generados de la misma muestra **no agregan información** (desigualdad de procesamiento de datos). Sí inflan n y fabrican falsos positivos, y la división D/C pierde su independencia. Usos legítimos de lo sintético:
  - validar métodos con verdad conocida;
  - planear el tamaño de muestra;
  - privacidad.
- **Valores derivados:** si una variable se calculó con fórmulas de otras (por ejemplo, funciones de pedotransferencia), sus relaciones pueden reflejar la construcción y no la naturaleza (supuesto de medición).

### 15.11 Qué se promete hoy
- **Clase 1:** «sin confusor detectado bajo los supuestos y diagnósticos declarados». Precisión validada: 0.98 (Wilson inferior 0.93) en simulación. Es una capa estrecha.
- **Clase 3:** dependencia replicada y dirigida, no distinguible de confusión. Precisión de 0.83 en simulación lineal y de 0.30 en Sachs. Su uso oficial como capa de «indicios» está **pendiente de decisión de Luis** (punto 5).
- **La clase no es una probabilidad.** La frecuencia con que acierta cada clase es una propiedad del método en el banco, no de cada par en los datos del usuario.

### 15.12 Preguntas teóricas abiertas
1. Validar la orientación por no gaussianidad fila por fila (independencia de residuos) antes de usarla como base (E1).
2. Detectar determinismo también en log, para cocientes y productos (E2).
3. Decidir si la compuerta de linealidad sigue haciendo falta con el GCM no lineal (E4).
4. Invarianza con búsqueda sobre subconjuntos y prueba de exclusión (E5).
5. Exógenas declaradas (por ejemplo, el clima) como anclas para la clase 1 en datos reales.
6. Corregir el IC de la precisión por la agrupación por réplica (bootstrap por semilla).

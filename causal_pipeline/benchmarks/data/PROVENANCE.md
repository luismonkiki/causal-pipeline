# Procedencia de los datos vendorizados

Todos los archivos se extrajeron sin modificar de la wheel `cdt-0.6.0-py3-none-any.whl`
(Causal Discovery Toolbox, Kalainathan et al.), ruta `cdt/data/resources/`.
Licencia de `cdt`: **MIT** (Copyright (c) 2018 Diviyan Kalainathan), verificada en
`cdt-0.6.0.dist-info/LICENSE.md` dentro de la wheel. Se conserva este aviso de licencia.
El paquete `cdt` NO se importa: solo se leen los CSV.

| Archivo | Contenido | SHA-256 |
|---|---|---|
| `cyto_full_data.csv` | Sachs et al. (2005), 7466 × 11 fosfoproteínas (todas las condiciones agrupadas) | `fc331dcd0bc1d8765986b88cd1d23dd5a3f52e4ffc299fdf96de9d522ddf01aa` |
| `cyto_full_target.csv` | 18 aristas Cause→Effect (verdad de `cdt`) | `398bc137b2669432ef12e0c57d3783fa876c1c7e2377577d3e75410f085485f6` |
| `Tuebingen_pairs.csv` | 99 pares causa-efecto (Mooij et al. 2016); celdas = listas separadas por espacio | `e3726459486cf50642de62ce4ceb35669100f6867bd564863b4663546c1393cf` |
| `Tuebingen_targets.csv` | Etiquetas (todas 1 = A→B; por eso el banco baraja el orden) | `a685bc4a610433a7b59f1deff71fb92333a4b1bb4764c6fec0603b6e559dba74` |

La verdad principal de Sachs (17 aristas) se toma de `pgmpy.utils.get_example_model("sachs")`
(red bnlearn, `pgmpy<1.3`). Correspondencia de nombres cdt → bnlearn: praf→Raf, pmek→Mek,
plcg→Plcg, p44/42→Erk, pakts473→Akt, pjnk→Jnk; PIP2, PIP3, PKA, PKC, P38 sin cambio.

Las redes bnlearn (asia, child, alarm, ecoli70, magic-niab) se leen de los `.bif.gz`/`.json`
incluidos en la wheel de `pgmpy` 1.1.2 mediante `get_example_model` (sin red).
`statsmodels.datasets.macrodata` viene incluido en `statsmodels`.

Nota (B1): el protocolo de 853 filas toma las **primeras 853 filas** de `cyto_full_data.csv`
como la condición observacional CD3/CD28. El CSV no trae columna de condición, así que esa
correspondencia **no está verificada** (lit/03 §1.2 la marca [n/v]).

"""
Entrada simple (IT11-8): ``analizar("datos.xlsx")``.

El archivo trae las variables en la primera fila y, si son series, una columna de tiempo
(años, fechas o periodos). La función:

1. lee CSV o Excel (``hoja`` opcional);
2. detecta la columna de tiempo: por nombre (año, year, fecha, date, periodo, mes, trimestre)
   o por contenido (enteros entre 1800 y 2200, o fechas). Años enteros → periodos anuales;
3. descarta columnas no numéricas (con aviso) y avisa de faltantes;
4. con tiempo: modo series con las opciones recomendadas del banco (``transform="auto"``,
   ``fdr=True`` y ``deseasonalize`` si el periodo estacional es > 1); sin tiempo: tabular;
5. corre ``generate_hypotheses`` y escribe sus salidas más ``reporte.md`` en español, con la
   fuerza mínima detectable con ese tamaño de muestra (aproximación de IT11-7).

No cambia ningún umbral: usa las mismas reglas validadas.
"""
from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

logger = logging.getLogger("causal_pipeline.simple")

TIME_NAMES = re.compile(r"^(a[ñn]o|anio|year|yr|fecha|date|periodo|period|mes|month|"
                        r"trimestre|quarter|time|tiempo|t)$", re.IGNORECASE)
YEAR_MIN, YEAR_MAX = 1800, 2200
# Mínimo de filas que se aceptan; con menos, la confirmación (mitad C) no tiene sentido.
MIN_ROWS = 20


DB_URL_ENV = "CAUSAL_DB_URL"  # cadena de conexión por variable de entorno (no en el código)
SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3")


def _safe_url(url: str) -> str:
    """La cadena de conexión sin contraseña (para mensajes de error)."""
    try:
        from sqlalchemy.engine import make_url
        return make_url(url).render_as_string(hide_password=True)
    except Exception:
        return "<cadena de conexión>"


def read_sql(consulta: str, conexion: str | None = None) -> pd.DataFrame:
    """Lee una consulta SQL (o el nombre de una tabla) con SQLAlchemy.

    ``conexion``: URL de SQLAlchemy (``sqlite:///datos.db``, ``postgresql://usuario@host/base``,
    ``mssql+pyodbc://…``). Si no se da, se toma de la variable de entorno ``CAUSAL_DB_URL``,
    para que la contraseña no quede en scripts ni en el historial. La contraseña nunca se imprime.
    """
    import os
    try:
        import sqlalchemy as sa
    except ImportError as e:  # pragma: no cover
        raise ImportError("leer SQL requiere sqlalchemy: pip install sqlalchemy") from e
    url = conexion or os.environ.get(DB_URL_ENV)
    if not url:
        raise ValueError(f"falta la conexión: pase conexion=... o defina la variable {DB_URL_ENV}")
    q = consulta.strip()
    if re.fullmatch(r"[A-Za-z_][\w.]*", q):
        q = f"SELECT * FROM {q}"
    try:
        eng = sa.create_engine(url)
        with eng.connect() as con:
            return pd.read_sql(sa.text(q), con)
    except Exception as e:
        raise ValueError(f"no se pudo leer de {_safe_url(url)}: {type(e).__name__}: "
                         f"{str(e).replace(url, _safe_url(url))[:300]}") from None


def read_table(path: str | Path, hoja: str | int | None = None,
               consulta: str | None = None) -> pd.DataFrame:
    """Lee CSV (detecta separador), Excel (primera hoja o ``hoja``), parquet o SQLite
    (``consulta`` = SQL o nombre de tabla)."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in SQLITE_SUFFIXES:
        if not consulta:
            raise ValueError("para una base SQLite indique la tabla o la consulta (consulta=...)")
        return read_sql(consulta, "sqlite:///" + path.resolve().as_posix())
    if suf in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=hoja if hoja is not None else 0)
    if suf in (".csv", ".txt", ".tsv"):
        return pd.read_csv(path, sep=None, engine="python")
    if suf == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"formato no soportado: {suf} (use .csv, .xlsx, .xls, .parquet o .db)")


def _is_year_column(s: pd.Series) -> bool:
    v = pd.to_numeric(s, errors="coerce")
    if v.isna().mean() > 0.05:
        return False
    v = v.dropna()
    return bool(len(v) and (v == v.round()).all() and v.between(YEAR_MIN, YEAR_MAX).all()
                and v.is_monotonic_increasing and v.is_unique)


def _is_date_column(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.to_datetime(s, errors="coerce")
    return bool(d.notna().mean() > 0.95 and d.dropna().is_monotonic_increasing)


def detect_time_column(df: pd.DataFrame) -> str | None:
    """Primera columna con nombre de tiempo y contenido de tiempo; si no, la primera con años
    enteros o fechas. Devuelve None si no hay."""
    named = [c for c in df.columns if TIME_NAMES.match(str(c).strip())]
    for c in named + [c for c in df.columns if c not in named]:
        if _is_year_column(df[c]) or _is_date_column(df[c]):
            return c
    return None


def to_time_index(col: pd.Series) -> pd.Index:
    """Años enteros → PeriodIndex anual; fechas → DatetimeIndex con su frecuencia si se infiere."""
    if _is_year_column(col):
        years = pd.to_numeric(col).astype(int)
        return pd.PeriodIndex(years.astype(str), freq="Y", name=str(col.name))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.DatetimeIndex(pd.to_datetime(col), name=str(col.name))
    freq = pd.infer_freq(d) if len(d) >= 3 else None
    if freq:
        d = pd.DatetimeIndex(d, freq=freq)
    return d


def prepare(df: pd.DataFrame, col_tiempo: str | None = None, col_entornos: str | None = None
            ) -> tuple[pd.DataFrame, list[str], str | None, pd.Series | None]:
    """Índice de tiempo, solo columnas numéricas y avisos.

    Devuelve (datos, avisos, col_tiempo, entornos alineados con las filas conservadas o None)."""
    avisos: list[str] = []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    env = None
    if col_entornos is not None:
        if col_entornos not in df.columns:
            raise ValueError(f"no existe la columna de entornos {col_entornos!r}")
        env = df.pop(col_entornos).astype(str)
    tcol = col_tiempo if col_tiempo is not None else detect_time_column(df)
    if col_tiempo is not None and col_tiempo not in df.columns:
        raise ValueError(f"no existe la columna de tiempo {col_tiempo!r}")
    if tcol is not None:
        idx = to_time_index(df.pop(tcol))
        df.index = idx
        if env is not None:
            env.index = idx
        if not idx.is_unique:
            raise ValueError(f"la columna de tiempo {tcol!r} tiene valores repetidos; si son varias "
                             "unidades (países, productos), use una columna por unidad y variable")
    num = df.apply(pd.to_numeric, errors="coerce")
    drop = [c for c in df.columns if num[c].notna().sum() < 0.5 * len(df)]
    if drop:
        avisos.append(f"columnas no numéricas descartadas: {', '.join(drop)}")
    num = num.drop(columns=drop)
    miss = num.isna().mean()
    if (miss > 0).any():
        worst = ", ".join(f"{c} ({100 * m:.0f} %)" for c, m in miss[miss > 0].sort_values(
            ascending=False).head(5).items())
        avisos.append(f"faltantes (se descartan las filas incompletas): {worst}")
        keep = num.notna().all(axis=1).to_numpy()
        num = num[keep]
        if env is not None:
            env = env[keep]
    const = [c for c in num.columns if num[c].nunique() <= 1]
    if const:
        avisos.append(f"columnas constantes descartadas: {', '.join(const)}")
        num = num.drop(columns=const)
    if num.shape[1] < 2:
        raise ValueError("hacen falta al menos 2 variables numéricas")
    if len(num) < MIN_ROWS:
        raise ValueError(f"solo hay {len(num)} filas completas; hacen falta al menos {MIN_ROWS}")
    if env is not None:
        env = pd.Series(env.to_numpy(), index=num.index, name=col_entornos)
    return num, avisos, tcol, env


def season_period(idx: pd.Index) -> int:
    """Periodo estacional a partir de la frecuencia (12 mensual, 4 trimestral, 52 semanal; 1 si
    no hay estacionalidad definida)."""
    freq = getattr(idx, "freqstr", None) or ""
    f = freq.upper()
    if f.startswith("M"):
        return 12
    if f.startswith("Q"):
        return 4
    if f.startswith("W"):
        return 52
    return 1


def detectable_r(n_conf: int, m: int, z_size: int = 3, q: float = 0.05, power: float = 0.8) -> float:
    """Correlación parcial mínima que se replica con potencia ``power`` en la mitad de
    confirmación (Fisher z unilateral al umbral BY con m candidatas y m/5 rechazos; IT11-7).
    Es un piso optimista: en series, n efectivo < n por la autocorrelación."""
    m = max(1, int(m))
    k = max(1, m // 5)
    a = q * k / (m * float(np.sum(1.0 / np.arange(1, m + 1))))
    dof = n_conf - z_size - 3
    if dof <= 0:
        return float("nan")
    return float(np.tanh((norm.isf(a) + norm.isf(1 - power)) / np.sqrt(dof)))


def _report(res, data: pd.DataFrame, avisos: list[str], tcol: str | None, name: str) -> str:
    h = res.hypotheses
    mode = res.config.get("mode", "")
    p = data.shape[1]
    n = len(data)
    conf_n = int(np.nanmedian(h["confirm_n"])) if len(h) and "confirm_n" in h else n // 2
    r_min = detectable_r(conf_n, p * (p - 1) // 2)
    L = [f"# Reporte de causal_pipeline: `{name}`", ""]
    L.append(f"- **Datos:** {n} filas × {p} variables; modo **{'series de tiempo' if mode == 'timeseries' else 'tabular'}**"
             + (f" (tiempo: columna `{tcol}`)" if tcol else "") + ".")
    L.append(f"- **Qué puede detectar este tamaño de muestra:** relaciones con correlación parcial "
             f"de al menos **r ≈ {r_min:.2f}** (potencia del 80 %, con {conf_n} filas en la mitad "
             "de confirmación). Las más débiles pueden existir y no aparecer: su ausencia no "
             "significa que no haya relación."
             + (" En series es optimista: la autocorrelación reduce el número efectivo de "
                "observaciones." if mode == "timeseries" else "") if np.isfinite(r_min) else
             "- **Muestra demasiado pequeña** para replicar relaciones.")
    cnt = h.clase.value_counts().to_dict() if len(h) else {}
    L.append("- **Hipótesis por clase:** " + ", ".join(f"clase {c}: {cnt.get(c, 0)}" for c in range(1, 6)) + ".")
    L += ["", "La clase **no es una probabilidad**: dice qué está identificado y bajo qué supuestos.",
          "", "| clase | qué significa |", "|---|---|",
          "| 1 | relación dirigida, replicada, sin confusor detectado bajo los supuestos declarados: vale la pena investigarla |",
          "| 2 | hay indicios de un factor común (una causa compartida) |",
          "| 3 | dirigida y replicada, pero no se puede distinguir de un confusor: indicio a investigar con cautela |",
          "| 4 | asociación replicada sin dirección identificada |",
          "| 5 | no se sostiene (no replica, falta potencia, mecanismo inestable…) |", ""]
    for c, title in ((1, "Clase 1"), (3, "Clase 3 (indicios)"), (2, "Clase 2"), (4, "Clase 4")):
        sub = h[h.clase == c]
        if not len(sub):
            continue
        L += [f"## {title}: {len(sub)}", ""]
        for r in sub.sort_values("rank_evidence").itertuples(index=False):
            L.append(f"- {r.hypothesis_text}")
            sup = getattr(r, "supuestos_requeridos", "")
            fal = getattr(r, "diagnosticos_fallidos", "")
            if isinstance(sup, str) and sup:
                L.append(f"  - supuestos: {sup}")
            if isinstance(fal, str) and fal:
                L.append(f"  - diagnósticos fallidos: {fal}")
        L.append("")
    c5 = h[h.clase == 5]
    if len(c5):
        why = {"not_replicated": "no se replica en la mitad de confirmación",
               "insufficient_power": "falta potencia", "unstable_mechanism": "el mecanismo cambia "
               "entre entornos o épocas", "designs_disagree": "los diseños de ajuste discrepan",
               "artifact_suspected": "posible artefacto", "invalid_test": "prueba no válida",
               "not_evaluable": "no evaluable"}
        sub = c5["subestado_clase5"].fillna("").astype(str) if "subestado_clase5" in c5 else \
            pd.Series([""] * len(c5))
        L += [f"## Clase 5 (no se sostienen): {len(c5)}", ""]
        for k, v in sub.value_counts().items():
            L.append(f"- {v}: {why.get(k, k or 'sin motivo registrado')}")
        L += ["", "La clase 5 por falta de replicación o de potencia **no** demuestra que no haya "
              "relación.", ""]
    fac = res.factores_comunes()
    if len(fac):
        L += [f"## Factores comunes descubiertos: {len(fac)}", ""]
        for r in fac.to_dict("records"):
            L.append(f"- {r.get('factor', '')}: mueve a {r.get('series_cargadas', '')}")
        L.append("")
    allw = avisos + list(res.warnings)
    if allw:
        L += ["## Avisos", ""] + [f"- {w}" for w in allw] + [""]
    L += ["## Archivos", "",
          "- `hypotheses.csv`: todas las hipótesis con su evidencia completa.",
          "- `hypotheses_causales.csv`: las clases 1 y 3.",
          "- `factores_comunes.csv`, `asociaciones.csv`, `plan.json` (qué medir después) y `result.json`."]
    return "\n".join(L) + "\n"


def _load(fuente, hoja, consulta, conexion) -> tuple[pd.DataFrame, str, Path | None]:
    """(tabla cruda, nombre para el reporte, ruta del archivo o None)."""
    if isinstance(fuente, pd.DataFrame):
        df = fuente.copy()
        if not isinstance(df.index, pd.RangeIndex):
            df = df.reset_index()
        return df, "DataFrame", None
    if fuente is None:
        if not consulta:
            raise ValueError("indique un archivo, un DataFrame o una consulta SQL (consulta=...)")
        return read_sql(consulta, conexion), "consulta SQL", None
    path = Path(fuente)
    if conexion is not None and path.suffix.lower() not in SQLITE_SUFFIXES:
        raise ValueError("conexion=... solo se usa con consulta SQL y sin archivo")
    return read_table(path, hoja, consulta), path.name, path


def run(fuente=None, hoja: str | int | None = None, col_tiempo: str | None = None,
        entornos: str | None = None, seed: int = 0, consulta: str | None = None,
        conexion: str | None = None, **kwargs):
    """Lee, prepara y corre el pipeline sin escribir nada. Devuelve (resultado, datos, avisos,
    columna de tiempo, nombre de la fuente, ruta o None)."""
    from .hypotheses import generate_hypotheses

    raw, name, path = _load(fuente, hoja, consulta, conexion)
    data, avisos, tcol, env = prepare(raw, col_tiempo, entornos)
    opts: dict = {}
    if tcol is not None:
        mode = "timeseries"
        per = season_period(data.index)
        opts = dict(transform="auto", fdr=True)
        if per > 1:
            opts.update(deseasonalize=True, season_period=per)
    else:
        mode = "tabular"
    opts.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = generate_hypotheses(data, mode=mode, environments=env if env is not None else "auto",
                                  seed=seed, **opts)
    return res, data, avisos, tcol, name, path


def analizar(fuente=None, out: str | Path | None = None, hoja: str | int | None = None,
             col_tiempo: str | None = None, entornos: str | None = None, seed: int = 0,
             consulta: str | None = None, conexion: str | None = None, **kwargs):
    """Analiza datos con solo su fuente y escribe ``reporte.md`` y las tablas. Devuelve el
    ``HypothesisResult``.

    ``fuente``: ruta (CSV, Excel, parquet o SQLite), un DataFrame o None con ``consulta``.
    ``consulta`` + ``conexion`` (o la variable ``CAUSAL_DB_URL``): lee de una base SQL.
    ``out``: carpeta de salida (por defecto ``<archivo>_resultados`` junto al archivo, o
    ``resultados_causal`` en la carpeta actual). ``entornos``: columna de entornos declarados.
    ``kwargs`` pasa opciones a ``generate_hypotheses`` (para usuarios avanzados).
    """
    res, data, avisos, tcol, name, path = run(fuente, hoja, col_tiempo, entornos, seed,
                                               consulta, conexion, **kwargs)
    if out is not None:
        out = Path(out)
    elif path is not None:
        out = path.with_name(path.stem + "_resultados")
    else:
        out = Path("resultados_causal")
    res.write_outputs(out)
    (out / "reporte.md").write_text(_report(res, data, avisos, tcol, name), encoding="utf-8")
    return res


POWERBI_COLUMNS = ("rank_evidence", "source", "target", "lag", "clase", "clase_label", "eje_A",
                   "eje_B", "eje_C", "dep_q", "effect_confirm", "effect_ci_low", "effect_ci_high",
                   "hypothesis_text", "supuestos_requeridos", "diagnosticos_fallidos",
                   "subestado_clase5")


def tabla_powerbi(dataset: pd.DataFrame, col_tiempo: str | None = None,
                  entornos: str | None = None, seed: int = 0, **kwargs) -> pd.DataFrame:
    """Para el paso «Ejecutar script de Python» de Power BI (o cualquier DataFrame):
    devuelve la tabla de hipótesis con columnas legibles, sin escribir archivos.

    En Power BI::

        import causal_pipeline as cp
        hipotesis = cp.tabla_powerbi(dataset)
    """
    res = run(dataset, None, col_tiempo, entornos, seed, **kwargs)[0]
    h = res.hypotheses
    return h[[c for c in POWERBI_COLUMNS if c in h.columns]].reset_index(drop=True)

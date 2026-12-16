"""
Descarga y preprocesamiento de FRED-MD.

FRED-MD: base macroeconómica de gran dimensión de la
Reserva Federal de St. Louis. Incluye transformaciones
de estacionariedad según los códigos oficiales.
"""
from __future__ import annotations

import logging
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("causal_pipeline.data")

FRED_MD_URL = "https://files.stlouisfed.org/files/htdocs/fred-md/monthly/current.csv"

# Transformaciones según McCracken & Ng:
# 1 = nivel, 2 = Δ, 3 = Δ², 4 = log, 5 = Δlog, 6 = Δ²log, 7 = Δ(x/x_{-1} - 1)
TRANSFORM_MAP = {
    1: lambda x: x,
    2: lambda x: x.diff(),
    3: lambda x: x.diff().diff(),
    4: lambda x: np.log(x),
    5: lambda x: np.log(x).diff(),
    6: lambda x: np.log(x).diff().diff(),
    7: lambda x: x.pct_change().diff(),
}


def download_fred_md(
    url: str = FRED_MD_URL,
    cache_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Descarga FRED-MD y separa los códigos de transformación.

    Returns
    -------
    raw_data : DataFrame con las series originales (index = fecha)
    transform_codes : Series con el código de transformación por variable
    """
    if cache_dir:
        cache_path = Path(cache_dir) / "fred_md_current.csv"
        if cache_path.exists():
            logger.info(f"Cargando FRED-MD desde cache: {cache_path}")
            text = cache_path.read_text(encoding="utf-8")
        else:
            logger.info(f"Descargando FRED-MD desde {url}")
            import urllib.request
            with urllib.request.urlopen(url) as resp:
                text = resp.read().decode("utf-8")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")
    else:
        logger.info(f"Descargando FRED-MD desde {url}")
        import urllib.request
        with urllib.request.urlopen(url) as resp:
            text = resp.read().decode("utf-8")

    # Parsear: primera fila = códigos de transformación
    lines = text.strip().split("\n")
    header = lines[0]
    transform_line = lines[1]
    data_lines = [header] + lines[2:]

    df = pd.read_csv(StringIO("\n".join(data_lines)), parse_dates=["sasdate"])
    df = df.rename(columns={"sasdate": "date"}).set_index("date")

    # Códigos de transformación
    tcodes_raw = transform_line.split(",")
    # El primer campo es la fecha, el resto son códigos
    tcodes = {}
    for col, code in zip(df.columns, tcodes_raw[1:]):
        try:
            tcodes[col] = int(float(code))
        except (ValueError, TypeError):
            tcodes[col] = 1  # default: nivel

    transform_codes = pd.Series(tcodes)

    # Limpiar: remover columnas con demasiados NaN
    valid = df.columns[df.notna().sum() > len(df) * 0.7]
    df = df[valid]
    transform_codes = transform_codes[valid]

    logger.info(f"FRED-MD cargado: {df.shape[0]} meses, {df.shape[1]} series")
    return df, transform_codes


def apply_transformations(
    data: pd.DataFrame,
    transform_codes: pd.Series,
) -> pd.DataFrame:
    """
    Aplica las transformaciones de estacionariedad oficiales de FRED-MD.

    Remueve las primeras observaciones con NaN resultantes de las diferencias.
    """
    transformed = pd.DataFrame(index=data.index)

    for col in data.columns:
        if col not in transform_codes:
            continue
        code = transform_codes[col]
        fn = TRANSFORM_MAP.get(code)
        if fn is None:
            logger.warning(f"Código de transformación desconocido {code} para {col}")
            transformed[col] = data[col]
        else:
            try:
                transformed[col] = fn(data[col])
            except Exception as e:
                logger.warning(f"Error transformando {col}: {e}")
                transformed[col] = data[col]

    # Remover filas iniciales con NaN de diferenciación
    transformed = transformed.iloc[2:].dropna(axis=0, how="all")

    logger.info(
        f"Transformaciones aplicadas: {transformed.shape[0]} obs, "
        f"{transformed.shape[1]} variables"
    )
    return transformed


def prepare_fred_md(
    cfg: dict[str, Any],
    cache_dir: str | Path = "data/cache",
) -> pd.DataFrame:
    """
    Pipeline completo: descarga → transforma → selecciona variables.
    """
    fred_cfg = cfg.get("real_data", {}).get("fred_md", {})
    if not fred_cfg.get("enabled", False):
        logger.info("FRED-MD deshabilitado en config")
        return pd.DataFrame()

    url = fred_cfg.get("url", FRED_MD_URL)
    raw, tcodes = download_fred_md(url, cache_dir)

    if fred_cfg.get("transform_codes", True):
        data = apply_transformations(raw, tcodes)
    else:
        data = raw.copy()

    # Seleccionar variables de interés
    candidates = fred_cfg.get("variables_of_interest", {}).get("candidates", "all")
    if candidates != "all" and isinstance(candidates, list):
        available = [c for c in candidates if c in data.columns]
        treatment = fred_cfg.get("variables_of_interest", {}).get("treatment")
        outcome = fred_cfg.get("variables_of_interest", {}).get("outcome")
        for must_have in [treatment, outcome]:
            if must_have and must_have in data.columns and must_have not in available:
                available.append(must_have)
        data = data[available]

    # Remover NaN restantes
    data = data.dropna()

    logger.info(f"FRED-MD preparado: {data.shape}")
    return data

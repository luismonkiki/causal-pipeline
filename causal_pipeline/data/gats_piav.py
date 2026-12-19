"""
Adaptador de datos GATS (USDA FAS) tal como los guarda el proyecto PIAV (IT11-1).

Estructura esperada bajo ``root``::

    <grupo>/<producto>/Comercio/Raw_data/<origen>_<destino>.csv

Cada CSV crudo trae, por código HS10 y mes, el valor en USD (``value``), el año
(``year``) y el mes (``mes_origen``). El adaptador:

1. suma ``value`` por año y mes sobre todos los códigos HS10 (la cantidad no se usa:
   las unidades cambian entre códigos);
2. rellena con 0 explícito los meses sin registro dentro del periodo pedido (los flujos
   truncados fabrican dependencia; ver ``auditoria-supuestos``);
3. excluye las series con menos de ``min_coverage`` de meses con valor > 0 y lo reporta;
4. aplica asinh al valor (Bellemare y Wichman 2020);
5. opcionalmente agrega el tipo de cambio diario promediado por mes, en log.

La estacionariedad y la estacionalidad las decide el pipeline (``transform``,
``deseasonalize``), igual en D y en C. Nada de datos queda fijo en este módulo: las rutas
y el periodo son argumentos.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("causal_pipeline.data")

RAW_GLOB = "*/*/Comercio/Raw_data/*.csv"
_RAW_COLS = ("year", "mes_origen", "value")


@dataclass
class GatsPanel:
    """Panel mensual listo para ``generate_hypotheses`` y su registro de decisiones."""
    data: pd.DataFrame
    domains: dict[str, list[str]]
    coverage: pd.DataFrame
    excluded: dict[str, str] = field(default_factory=dict)


def _series_name(path: Path) -> tuple[str, str, str]:
    producto = path.parents[2].name
    flujo = path.stem
    safe = "".join(ch if ch.isalnum() else "_" for ch in producto).strip("_").lower()
    return f"{safe}_{flujo}", producto, flujo


def read_gats_flow(path: str | Path, start: str, end: str) -> pd.Series:
    """Valor mensual (USD nominales) de un CSV crudo de GATS, con 0 explícito en meses sin registro."""
    path = Path(path)
    d = pd.read_csv(path, usecols=lambda c: c in _RAW_COLS)
    missing = [c for c in _RAW_COLS if c not in d.columns]
    if missing:
        raise ValueError(f"{path}: faltan columnas {missing}")
    d = d.dropna(subset=["year", "mes_origen"])
    d["value"] = pd.to_numeric(d["value"], errors="coerce").fillna(0.0)
    month = pd.to_numeric(d["mes_origen"], errors="coerce")
    year = pd.to_numeric(d["year"], errors="coerce")
    ok = month.between(1, 12) & year.notna()
    if (~ok).any():
        logger.warning("%s: %d filas con año o mes inválido se descartan", path, int((~ok).sum()))
    d = d[ok]
    idx = pd.PeriodIndex.from_fields(year=year[ok].astype(int), month=month[ok].astype(int), freq="M")
    s = d["value"].groupby(idx).sum()
    full = pd.period_range(start, end, freq="M")
    return s.reindex(full, fill_value=0.0).astype(float)


def read_exchange_rate(path: str | Path, start: str, end: str, sheet: int | str = 0) -> pd.Series:
    """Tipo de cambio diario → promedio mensual en log. Primera columna: fecha; segunda: valor."""
    d = pd.read_excel(path, sheet_name=sheet)
    if d.shape[1] < 2:
        raise ValueError(f"{path}: se esperan al menos dos columnas (fecha, valor)")
    fecha = pd.to_datetime(d.iloc[:, 0], errors="coerce")
    valor = pd.to_numeric(d.iloc[:, 1], errors="coerce")
    ok = fecha.notna() & valor.notna() & (valor > 0)
    s = valor[ok].groupby(fecha[ok].dt.to_period("M")).mean()
    full = pd.period_range(start, end, freq="M")
    s = s.reindex(full)
    if s.isna().any():
        raise ValueError(f"{path}: faltan {int(s.isna().sum())} meses del tipo de cambio en {start}–{end}")
    return np.log(s)


def load_gats_panel(
    root: str | Path,
    start: str,
    end: str,
    min_coverage: float = 0.95,
    exchange_rate: str | Path | None = None,
    exchange_name: str = "tipo_cambio_mxn",
    flows: tuple[str, ...] | None = None,
) -> GatsPanel:
    """Arma el panel mensual GATS de PIAV.

    ``flows`` (opcional) limita a esos flujos (p. ej. ``("MX_USA", "USA_MX")``).
    """
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage debe estar en (0, 1]")
    root = Path(root)
    files = sorted(root.glob(RAW_GLOB))
    if not files:
        raise FileNotFoundError(f"no hay CSV de GATS bajo {root} con el patrón {RAW_GLOB}")
    cols: dict[str, pd.Series] = {}
    cov_rows = []
    excluded: dict[str, str] = {}
    domains: dict[str, list[str]] = {}
    for f in files:
        name, producto, flujo = _series_name(f)
        if flows is not None and flujo not in flows:
            continue
        s = read_gats_flow(f, start, end)
        cov = float((s > 0).mean())
        cov_rows.append({"serie": name, "producto": producto, "flujo": flujo,
                         "meses": len(s), "meses_con_valor": int((s > 0).sum()), "cobertura": cov})
        if cov < min_coverage:
            excluded[name] = f"cobertura {cov:.2f} < {min_coverage:.2f}"
            continue
        if name in cols:
            raise ValueError(f"nombre de serie duplicado: {name}")
        cols[name] = np.arcsinh(s)
        socio = [p for p in flujo.split("_") if p != "USA"]
        domains.setdefault(f"comercio_{socio[0].lower() if socio else 'usa'}", []).append(name)
    if exchange_rate is not None:
        cols[exchange_name] = read_exchange_rate(exchange_rate, start, end)
        domains.setdefault("precios", []).append(exchange_name)
    if not cols:
        raise ValueError("ninguna serie cumple la regla de cobertura")
    data = pd.DataFrame(cols)
    data.index = pd.date_range(data.index[0].to_timestamp(how="end").normalize(),
                               periods=len(data), freq="ME", name="fecha")
    coverage = pd.DataFrame(cov_rows).sort_values("serie").reset_index(drop=True)
    for k, why in excluded.items():
        logger.info("serie excluida %s: %s", k, why)
    return GatsPanel(data=data, domains=domains, coverage=coverage, excluded=excluded)

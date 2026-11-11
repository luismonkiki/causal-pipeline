"""
Capa de compatibilidad con la API anterior del ensamble.

Los antiguos ``run_*`` y ``build_consensus_matrix`` se eliminaron (contaban
celdas y mezclaban convenciones, [Aud#1–3]). El trabajo lo hacen ahora
``causal_pipeline.api.discover`` y ``discovery/{algorithms,aggregate}.py``.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any, Literal

import pandas as pd

from ..graph import CausalGraph, enumerate_mec

logger = logging.getLogger("causal_pipeline.discovery")

__all__ = ["run_discovery_ensemble", "enumerate_compatible_dags", "max_dags_from_config",
           "discover_kwargs_from_config"]


def max_dags_from_config(cfg: dict[str, Any], default: int = 100) -> int:
    """Lee ``graph_uncertainty.max_dags`` de la RAÍZ de la configuración ([Aud#12])."""
    return int((cfg.get("graph_uncertainty") or {}).get("max_dags", default))


def enumerate_compatible_dags(cpdag: CausalGraph, max_dags: int = 100) -> list[CausalGraph]:
    """Alias deprecado de :func:`causal_pipeline.graph.enumerate_mec`."""
    warnings.warn("enumerate_compatible_dags está deprecado; use enumerate_mec",
                  DeprecationWarning, stacklevel=2)
    return enumerate_mec(cpdag, max_dags=max_dags)


def discover_kwargs_from_config(cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    """Traduce la configuración YAML (raíz) a argumentos de ``discover`` (R26b)."""
    from .prior import PriorKnowledge

    disc = cfg.get("discovery") or {}
    ens = disc.get("ensemble") or {}
    kw: dict[str, Any] = {"mode": mode, "prior": PriorKnowledge.from_config(cfg)}
    if "alpha" in disc:
        kw["alpha"] = float(disc["alpha"])
    if "min_agreement" in ens:
        kw["min_stability"] = float(ens["min_agreement"])
    if "bootstrap_repetitions" in ens:
        kw["n_bootstrap"] = int(ens["bootstrap_repetitions"])
    if mode == "tabular" and disc.get("tabular_algorithms"):
        kw["algorithms"] = list(disc["tabular_algorithms"])
    ts = disc.get("timeseries_algorithms") or {}
    if mode == "timeseries" and ts:
        kw["algorithms"] = [a for a in ts if a != "bagged_pcmciplus"]
        bag = ts.get("bagged_pcmciplus") or {}
        if bag:  # el bootstrap de PCMCI+ ES Bagged-PCMCI+ (R12)
            if "n_bootstrap" in bag:
                kw["n_bootstrap"] = int(bag["n_bootstrap"])
            if "block_length" in bag:
                kw["block_length"] = int(bag["block_length"])
        if "tau_max" in disc:
            kw["tau_max"] = int(disc["tau_max"])
    if "transform" in disc:
        kw["transform"] = disc["transform"]
    if "seed" in (cfg.get("project") or {}):
        kw["seed"] = int(cfg["project"]["seed"])
    return kw


def run_discovery_ensemble(data: pd.DataFrame, cfg: dict[str, Any],
                           mode: Literal["tabular", "timeseries"] = "tabular"):
    """Compatibilidad: ejecuta ``discover`` con la configuración completa (raíz)."""
    from ..api import discover

    return discover(data, **discover_kwargs_from_config(cfg, mode))

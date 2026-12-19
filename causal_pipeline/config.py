"""
Configuración central del pipeline.

Carga YAML, gestiona seeds, paths y logging.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Carga un archivo YAML de configuración."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config no encontrado: {path}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


# Claves que el pipeline consume realmente (R26b). ``None`` = hoja; dict = sección.
# "*" admite cualquier subclave (p. ej. nombres de algoritmos con sus opciones).
CONFIG_SCHEMA: dict[str, Any] = {
    "project": {"name": None, "seed": None, "n_jobs": None, "output_dir": None, "log_level": None},
    "estimand": {"treatment": None, "outcome": None, "description": None},
    "prior_knowledge": {"forbidden_edges": None, "required_edges": None, "tier_ordering": None,
                        "tiers_apply_to_lagged": None},
    "exploration": {"enabled": None, "models": None, "xai_methods": None,
                    "shap_as_soft_prior": None, "n_top_features": None},
    "discovery": {
        "alpha": None, "tau_max": None, "transform": None,
        "tabular_algorithms": None,
        "timeseries_algorithms": {"pcmciplus": None, "varlingam": None,
                                  "bagged_pcmciplus": {"n_bootstrap": None, "block_length": None}},
        "ensemble": {"min_agreement": None, "bootstrap_repetitions": None},
    },
    "graph_uncertainty": {"enumerate_dags": None, "max_dags": None, "report_effect_range": None},
    "estimation": {
        "dml": {"model_class": None, "learners": None, "n_folds": None, "n_rep": None},
        "causal_forest": {"enabled": None, "n_trees": None},
        "tmle": {"enabled": None},
        "triangulation": {"divergence_threshold": None},
    },
    "robustness": {"external_validation": {"enabled": None}},
    "simulation": {"enabled": None,
                   "scenarios": {"bad_controls": {"enabled": None, "control_sets": None},
                                 "timeseries": {"nonstationarity": None}},
                   "data": {"n": None, "p": None, "n_timepoints": None, "n_variables": None,
                            "noise": None}},
    "real_data": {"fred_md": {"enabled": None, "url": None, "transform_codes": None,
                              "variables_of_interest": {"treatment": None, "outcome": None,
                                                        "candidates": None}}},
}


def validate(cfg: dict[str, Any], schema: dict[str, Any] | None = None, prefix: str = "") -> list[str]:
    """Devuelve las claves de ``cfg`` que el pipeline NO consume (vacío = sin fantasmas)."""
    schema = CONFIG_SCHEMA if schema is None else schema
    out: list[str] = []
    for k, v in (cfg or {}).items():
        path = f"{prefix}{k}"
        if k not in schema:
            out.append(path)
        elif isinstance(schema[k], dict) and isinstance(v, dict):
            out.extend(validate(v, schema[k], path + "."))
    return out


def set_global_seed(seed: int) -> None:
    """Fija seed para reproducibilidad completa."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configura logging con formato limpio."""
    logger = logging.getLogger("causal_pipeline")
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


@dataclass
class RunMetadata:
    """Metadatos de una ejecución para trazabilidad completa."""

    config_path: str = ""
    config_hash: str = ""
    seed: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    package_versions: dict[str, str] = field(default_factory=dict)

    def compute_config_hash(self, cfg: dict) -> str:
        raw = json.dumps(cfg, sort_keys=True, default=str).encode()
        self.config_hash = hashlib.sha256(raw).hexdigest()[:12]
        return self.config_hash

    def capture_versions(self) -> None:
        """Captura versiones de paquetes clave."""
        packages = [
            "numpy", "pandas", "scikit-learn", "xgboost", "shap",
            "dowhy", "econml", "doubleml", "causal-learn", "lingam",
            "tigramite", "networkx", "pydot", "gadjid", "CausalDisco", "pgmpy",
        ]
        from importlib.metadata import PackageNotFoundError, version

        for pkg in packages:  # nombres de distribución, no de módulo [Aud#17]
            try:
                self.package_versions[pkg] = version(pkg)
            except PackageNotFoundError:
                self.package_versions[pkg] = "not installed"

    def save(self, output_dir: Path) -> Path:
        out = output_dir / "run_metadata.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2, default=str)
        return out


def resolve_output_dir(cfg: dict) -> Path:
    """Crea directorio de output con timestamp y hash."""
    base = Path(cfg.get("project", {}).get("output_dir", "results"))
    name = cfg.get("project", {}).get("name", "run")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = base / f"{name}_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    return out

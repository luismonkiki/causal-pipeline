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
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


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
            "tigramite",
        ]
        for pkg in packages:
            try:
                mod = __import__(pkg.replace("-", "_"))
                self.package_versions[pkg] = getattr(mod, "__version__", "?")
            except ImportError:
                self.package_versions[pkg] = "not installed"

    def save(self, output_dir: Path) -> Path:
        out = output_dir / "run_metadata.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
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

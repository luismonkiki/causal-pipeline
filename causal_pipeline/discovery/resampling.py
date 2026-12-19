"""
Remuestreo (R12).

- Tabular: submuestras SIN reemplazo de tamaño ``ceil(frac·n)`` (stability selection).
- Series: no se remuestrean filas aquí; cada algoritmo usa su bootstrap nativo
  (Bagged-PCMCI+ por bloques; bootstrap de residuos de VARLiNGAM).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["subsample_indices", "default_block_length"]


def subsample_indices(n: int, n_samples: int, frac: float = 0.5, seed: int = 0) -> list[np.ndarray]:
    """Lista de ``n_samples`` índices ordenados sin reemplazo, reproducible por ``seed``."""
    if not 0 < frac <= 1:
        raise ValueError("subsample_frac debe estar en (0, 1]")
    m = int(math.ceil(frac * n))
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n, size=m, replace=False)) for _ in range(n_samples)]


def default_block_length(T: int, tau_max: int) -> int:
    """``max(tau_max+1, ceil(T**(1/3)))``."""
    return int(max(tau_max + 1, math.ceil(T ** (1 / 3))))

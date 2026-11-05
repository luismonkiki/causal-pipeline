"""
Generadores de procesos de datos (DGP) sintéticos.

Produce DAGs con efectos causales conocidos para validar el pipeline.
Incluye: estático alta dimensión, bad controls, series temporales,
panel económico, confounding latente y no estacionariedad.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

logger = logging.getLogger("causal_pipeline.simulation")


# ─── Utilidades ───────────────────────────────────────────

def _random_dag_adjacency(
    p: int,
    expected_degree: float = 2.0,
    rng: np.random.Generator | None = None,
) -> NDArray:
    """Genera una matriz de adyacencia DAG disperso aleatorio (lower triangular)."""
    rng = rng or np.random.default_rng()
    prob = expected_degree / (p - 1) if p > 1 else 0.0
    A = np.zeros((p, p))
    for i in range(1, p):
        for j in range(i):
            if rng.random() < prob:
                A[i, j] = 1.0
    # Permutar para romper el orden trivial
    perm = rng.permutation(p)
    A = A[np.ix_(perm, perm)]
    return A


def _sample_noise(
    n: int,
    p: int,
    dist: str = "gaussian",
    rng: np.random.Generator | None = None,
) -> NDArray:
    """Genera ruido según la distribución especificada."""
    rng = rng or np.random.default_rng()
    if dist == "gaussian":
        return rng.standard_normal((n, p))
    elif dist == "laplace":
        return rng.laplace(scale=1.0, size=(n, p))
    elif dist == "student_t":
        return rng.standard_t(df=5, size=(n, p))
    else:
        raise ValueError(f"Distribución desconocida: {dist}")


def _apply_nonlinear(x: NDArray, kind: str, rng: np.random.Generator) -> NDArray:
    """Aplica transformaciones no lineales."""
    if kind == "quadratic":
        return x ** 2
    elif kind == "interaction":
        # x * otro ruido
        return x * rng.standard_normal(x.shape)
    elif kind == "threshold":
        return np.where(x > 0, x, 0.0)
    elif kind == "sin":
        return np.sin(2 * x)
    return x


# ─── DGP Estático Alta Dimensión ─────────────────────────

@dataclass
class StaticDGPResult:
    """Resultado de un DGP estático."""
    data: pd.DataFrame
    dag: NDArray                    # Matriz de adyacencia verdadera
    treatment_idx: int
    outcome_idx: int
    true_ate: float
    true_cate_fn: object = None     # Función CATE(X) si heterogéneo
    confounders: list[int] = field(default_factory=list)
    hidden_confounders: list[int] = field(default_factory=list)
    variable_names: list[str] = field(default_factory=list)


def generate_static_dgp(
    n: int = 1000,
    p: int = 10,
    edge_density: float = 2.0,
    nonlinear_frac: float = 0.0,
    noise: str = "gaussian",
    hidden_frac: float = 0.0,
    heterogeneous: bool = False,
    seed: int = 42,
) -> StaticDGPResult:
    """
    Genera un DGP estático de alta dimensión con DAG conocido.

    Parameters
    ----------
    n : int
        Número de observaciones.
    p : int
        Número total de variables (incluyendo T y Y).
    edge_density : float
        Grado esperado del DAG.
    nonlinear_frac : float
        Fracción de relaciones no lineales (0.0 a 1.0).
    noise : str
        Distribución del ruido: gaussian, laplace, student_t.
    hidden_frac : float
        Fracción de confounders ocultos (0.0 a 1.0).
    heterogeneous : bool
        Si True, CATE varía con X; si False, ATE homogéneo.
    seed : int
        Semilla para reproducibilidad.
    """
    rng = np.random.default_rng(seed)

    # Generar DAG
    A = _random_dag_adjacency(p, edge_density, rng)

    # Asignar coeficientes
    weights = A.copy()
    nonzero = np.nonzero(A)
    n_edges = len(nonzero[0])
    for k in range(n_edges):
        w = rng.uniform(0.3, 1.5) * rng.choice([-1, 1])
        weights[nonzero[0][k], nonzero[1][k]] = w

    # Designar tratamiento y outcome
    # T: nodo con al menos un padre y un hijo
    # Y: descendiente de T
    topo = _topological_order(A)
    treatment_idx = topo[len(topo) // 3]      # primer tercio
    outcome_idx = topo[-1]                      # último nodo

    # Asegurar que T→Y existe (directa o indirectamente)
    if A[outcome_idx, treatment_idx] == 0:
        w = rng.uniform(0.5, 1.5)
        A[outcome_idx, treatment_idx] = 1.0
        weights[outcome_idx, treatment_idx] = w

    true_ate = weights[outcome_idx, treatment_idx]

    # Generar datos con SEM
    E = _sample_noise(n, p, noise, rng)
    X = np.zeros((n, p))
    nl_kinds = ["quadratic", "threshold", "sin"]

    for node in topo:
        parents = np.where(A[node] != 0)[0]
        X[:, node] = E[:, node]
        for pa in parents:
            is_nonlinear = rng.random() < nonlinear_frac
            if is_nonlinear:
                kind = rng.choice(nl_kinds)
                X[:, node] += weights[node, pa] * _apply_nonlinear(X[:, pa], kind, rng)
            else:
                X[:, node] += weights[node, pa] * X[:, pa]

    # Heterogeneidad
    if heterogeneous:
        # CATE depende de X_0
        modifier = X[:, topo[0]]
        cate = true_ate * (1 + 0.5 * modifier)
        X[:, outcome_idx] += (cate - true_ate) * X[:, treatment_idx]
        true_ate = float(np.mean(cate))
        cate_fn = lambda x0: true_ate * (1 + 0.5 * x0)
    else:
        cate_fn = None

    # Ocultar confounders
    all_confounders = list(np.where(A[treatment_idx] != 0)[0])
    n_hidden = max(0, int(len(all_confounders) * hidden_frac))
    hidden = list(rng.choice(all_confounders, size=n_hidden, replace=False)) if n_hidden > 0 else []

    # Crear DataFrame
    names = [f"X{i}" for i in range(p)]
    names[treatment_idx] = "T"
    names[outcome_idx] = "Y"

    # Remover columnas ocultas del DataFrame observable
    visible_cols = [i for i in range(p) if i not in hidden]
    df = pd.DataFrame(X[:, visible_cols], columns=[names[i] for i in visible_cols])

    return StaticDGPResult(
        data=df,
        dag=A,
        treatment_idx=treatment_idx,
        outcome_idx=outcome_idx,
        true_ate=true_ate,
        true_cate_fn=cate_fn,
        confounders=all_confounders,
        hidden_confounders=hidden,
        variable_names=names,
    )


def _topological_order(A: NDArray) -> list[int]:
    """Orden topológico de una DAG (Kahn's algorithm)."""
    p = A.shape[0]
    in_degree = (A != 0).sum(axis=1).astype(int)
    queue = [i for i in range(p) if in_degree[i] == 0]
    order = []
    while queue:
        node = queue.pop(0)
        order.append(node)
        children = np.where(A[:, node] != 0)[0]
        for ch in children:
            in_degree[ch] -= 1
            if in_degree[ch] == 0:
                queue.append(ch)
    return order


# ─── DGP Bad Controls ────────────────────────────────────

@dataclass
class BadControlsDGPResult:
    """Resultado del DGP de bad controls."""
    data: pd.DataFrame
    true_ate: float
    dag_description: str
    variable_roles: dict[str, str]


def generate_bad_controls_dgp(
    n: int = 2000,
    seed: int = 42,
) -> BadControlsDGPResult:
    """
    Genera el DGP canónico de bad controls.

    DAG:
        C ──► T ──► M ──► Y
        │     │           ▲
        └─────┴───────────┘

        T ──► K ◄── U ──► Y

    C = confounder válido
    M = mediador (controlar por él sesga)
    K = collider (controlar por él sesga)
    U = causa no observada
    """
    rng = np.random.default_rng(seed)

    # Coeficientes
    beta_ct = 0.8    # C → T
    beta_cy = 0.5    # C → Y
    beta_ty = 1.2    # T → Y (EFECTO CAUSAL VERDADERO)
    beta_tm = 0.7    # T → M
    beta_my = 0.6    # M → Y
    beta_tk = 0.9    # T → K
    beta_uk = 0.8    # U → K
    beta_uy = 0.7    # U → Y

    # Generar
    C = rng.standard_normal(n)
    U = rng.standard_normal(n)
    T = beta_ct * C + rng.standard_normal(n)
    M = beta_tm * T + rng.standard_normal(n)
    K = beta_tk * T + beta_uk * U + rng.standard_normal(n)
    Y = (beta_ty * T + beta_cy * C + beta_my * M
         + beta_uy * U + rng.standard_normal(n))

    # El efecto total de T→Y es beta_ty + beta_tm*beta_my
    true_ate = beta_ty + beta_tm * beta_my

    df = pd.DataFrame({
        "C": C, "T": T, "M": M, "K": K, "Y": Y,
        # U no está en el DataFrame observable
    })

    return BadControlsDGPResult(
        data=df,
        true_ate=true_ate,
        dag_description="C→T→M→Y, C→Y, T→Y, T→K←U→Y",
        variable_roles={
            "C": "confounder_valido",
            "T": "treatment",
            "M": "mediador",
            "K": "collider",
            "U": "no_observado",
            "Y": "outcome",
        },
    )


# ─── DGP Series Temporales ───────────────────────────────

@dataclass
class TimeSeriesDGPResult:
    """Resultado de un DGP de series temporales."""
    data: pd.DataFrame
    contemporaneous_dag: NDArray
    lagged_coefficients: dict[int, NDArray]  # lag -> matriz de coeficientes
    true_irf: NDArray | None     # impulse response function verdadera
    treatment_var: str
    outcome_var: str
    variable_names: list[str]
    regime_labels: NDArray | None = None


def generate_timeseries_dgp(
    n_timepoints: int = 500,
    n_variables: int = 5,
    max_lag: int = 3,
    autocorrelation: Literal["none", "moderate", "strong"] = "moderate",
    nonstationarity: Literal["none", "drift", "structural_break", "regime_switching"] = "none",
    regime_change_frac: float = 0.3,
    seed: int = 42,
) -> TimeSeriesDGPResult:
    """
    Genera un DGP de series temporales con estructura causal conocida.

    Soporta autocorrelación, confusión latente y no estacionariedad.
    """
    rng = np.random.default_rng(seed)
    p = n_variables
    T_len = n_timepoints

    names = [f"X{i}" for i in range(p)]
    names[0] = "T"       # tratamiento
    names[-1] = "Y"       # outcome

    # Estructura contemporánea (acíclica, lower triangular después de permutar)
    B0 = np.zeros((p, p))
    # T → Y contemporáneo
    B0[-1, 0] = rng.uniform(0.3, 0.8)
    # Algunos otros enlaces contemporáneos
    for i in range(1, p - 1):
        if rng.random() < 0.3:
            B0[-1, i] = rng.uniform(0.2, 0.5) * rng.choice([-1, 1])

    # Coeficientes rezagados
    auto_strength = {"none": 0.0, "moderate": 0.4, "strong": 0.7}[autocorrelation]
    lagged = {}
    for lag in range(1, max_lag + 1):
        B_lag = np.zeros((p, p))
        # Autocorrelación
        for i in range(p):
            if lag == 1:
                B_lag[i, i] = auto_strength * (0.8 ** (lag - 1))
        # Efectos cruzados rezagados (dispersos)
        for i in range(p):
            for j in range(p):
                if i != j and rng.random() < 0.1 / lag:
                    B_lag[i, j] = rng.uniform(0.1, 0.4) * rng.choice([-1, 1])
        lagged[lag] = B_lag

    # Generar datos
    data = np.zeros((T_len, p))
    data[:max_lag] = rng.standard_normal((max_lag, p))
    regime_labels = np.zeros(T_len, dtype=int)

    for t in range(max_lag, T_len):
        eps = rng.standard_normal(p)

        # No estacionariedad
        scale = 1.0
        if nonstationarity == "drift":
            scale = 1.0 + 0.5 * (t / T_len)
        elif nonstationarity == "structural_break":
            if t > T_len * (1 - regime_change_frac):
                scale = 2.0
                regime_labels[t] = 1
        elif nonstationarity == "regime_switching":
            # Markov switching simple
            if t > 0 and regime_labels[t - 1] == 0:
                regime_labels[t] = 1 if rng.random() < 0.02 else 0
            elif t > 0:
                regime_labels[t] = 0 if rng.random() < 0.05 else 1
            if regime_labels[t] == 1:
                scale = 1.8

        # Contribución rezagada
        x_t = eps.copy()
        for lag, B_lag in lagged.items():
            if t - lag >= 0:
                x_t += (B_lag * scale) @ data[t - lag]

        # Contribución contemporánea (resolver en orden topológico = orden de índice)
        for i in range(p):
            for j in range(i):
                x_t[i] += B0[i, j] * scale * x_t[j]

        data[t] = x_t

    # Calcular IRF verdadera (simplificada: efecto de un shock unitario en T sobre Y)
    irf_horizon = min(24, T_len // 2)
    irf = np.zeros(irf_horizon)
    # Simulación de IRF por Monte Carlo
    n_mc = 500
    for _ in range(n_mc):
        baseline = np.zeros((irf_horizon, p))
        shocked = np.zeros((irf_horizon, p))
        shocked[0, 0] = 1.0  # shock unitario en T
        for t in range(1, irf_horizon):
            for arr in [baseline, shocked]:
                x_t = np.zeros(p)
                for lag, B_lag in lagged.items():
                    if t - lag >= 0:
                        x_t += B_lag @ arr[t - lag]
                for i in range(p):
                    for j in range(i):
                        x_t[i] += B0[i, j] * x_t[j]
                arr[t] = x_t
        # Contemporáneo en t=0
        s0 = np.zeros(p)
        s0[0] = 1.0
        for i in range(1, p):
            for j in range(i):
                s0[i] += B0[i, j] * s0[j]
        shocked[0] = s0
        irf += (shocked[:, -1] - baseline[:, -1])
    irf /= n_mc

    df = pd.DataFrame(data, columns=names)

    return TimeSeriesDGPResult(
        data=df,
        contemporaneous_dag=B0,
        lagged_coefficients=lagged,
        true_irf=irf,
        treatment_var="T",
        outcome_var="Y",
        variable_names=names,
        regime_labels=regime_labels if nonstationarity != "none" else None,
    )


# ─── DGP Panel Económico ─────────────────────────────────

@dataclass
class PanelDGPResult:
    """Resultado de un DGP de panel."""
    data: pd.DataFrame
    true_ate: float
    true_cate: NDArray | None    # por unidad
    staggered_timing: NDArray | None


def generate_panel_dgp(
    n_units: int = 200,
    n_periods: int = 20,
    staggered: bool = True,
    parallel_trends_violation: float = 0.0,
    heterogeneous: bool = True,
    seed: int = 42,
) -> PanelDGPResult:
    """
    Genera un DGP de panel con efectos fijos, adopción escalonada
    y violaciones graduadas de tendencias paralelas.
    """
    rng = np.random.default_rng(seed)

    # Efectos fijos
    alpha_i = rng.standard_normal(n_units)       # individual
    gamma_t = 0.02 * np.arange(n_periods)        # temporal (trend)

    # Adopción del tratamiento
    if staggered:
        # Cada unidad tratada adopta en un período diferente
        n_treated = n_units // 2
        adoption_time = rng.integers(n_periods // 3, 2 * n_periods // 3, size=n_treated)
        treated_units = rng.choice(n_units, size=n_treated, replace=False)
    else:
        n_treated = n_units // 2
        adoption_time = np.full(n_treated, n_periods // 2)
        treated_units = np.arange(n_treated)

    # Efecto causal
    base_effect = 1.5
    if heterogeneous:
        unit_effects = base_effect + 0.5 * rng.standard_normal(n_units)
    else:
        unit_effects = np.full(n_units, base_effect)

    # Generar datos
    rows = []
    D = np.zeros((n_units, n_periods))

    for i in range(n_units):
        for t in range(n_periods):
            # Tratamiento
            is_treated = 0
            if i in treated_units:
                idx = np.where(treated_units == i)[0][0]
                if t >= adoption_time[idx]:
                    is_treated = 1
            D[i, t] = is_treated

            # Violación de tendencias paralelas
            trend_violation = 0.0
            if i in treated_units and parallel_trends_violation > 0:
                trend_violation = parallel_trends_violation * t

            # Outcome
            y = (alpha_i[i] + gamma_t[t]
                 + unit_effects[i] * is_treated
                 + trend_violation
                 + rng.standard_normal())

            rows.append({
                "unit": i,
                "period": t,
                "treated": is_treated,
                "Y": y,
            })

    df = pd.DataFrame(rows)
    true_ate = float(np.mean(unit_effects[treated_units]))

    return PanelDGPResult(
        data=df,
        true_ate=true_ate,
        true_cate=unit_effects if heterogeneous else None,
        staggered_timing=adoption_time if staggered else None,
    )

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


def _apply_nonlinear(x: NDArray, kind: str, rng: np.random.Generator | None) -> NDArray:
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
    """Resultado de un DGP estático.

    ``dag`` usa la convención heredada fila = hijo (``A[hijo, padre]``);
    ``truth_graph`` es la misma verdad en la convención canónica (§0.6).
    """
    data: pd.DataFrame
    dag: NDArray                    # Matriz de adyacencia verdadera (fila = hijo)
    treatment_idx: int
    outcome_idx: int
    true_ate: float                 # EFECTO TOTAL de T sobre Y (R23)
    true_cate_fn: object = None     # Función CATE(x0) si heterogéneo
    confounders: list[int] = field(default_factory=list)
    hidden_confounders: list[int] = field(default_factory=list)
    variable_names: list[str] = field(default_factory=list)
    truth_graph: object = None      # CausalGraph canónico sobre todas las variables
    weights: NDArray | None = None  # W[hijo, padre]
    noise: NDArray | None = None    # ruido usado (n, p) para simulación intervencional
    nonlinear_edges: dict = field(default_factory=dict)  # (hijo, padre) -> tipo
    direct_effect: float = float("nan")
    heterogeneity: tuple | None = None  # (índice modificador, coeficiente) si heterogéneo


def _simulate_static(W: NDArray, nl: dict, topo: list[int], E: NDArray,
                     do: dict[int, NDArray] | None = None,
                     hetero: tuple | None = None, t_idx: int = -1, y_idx: int = -1) -> NDArray:
    """Simula el SEM (lineal o con aristas no lineales) con intervenciones opcionales."""
    n, p = E.shape
    X = np.zeros((n, p))
    for node in topo:
        if do is not None and node in do:
            X[:, node] = do[node]
            continue
        X[:, node] = E[:, node]
        for pa in np.where(W[node] != 0)[0]:
            if (node, pa) in nl:
                X[:, node] += W[node, pa] * _apply_nonlinear(X[:, pa], nl[(node, pa)], None)
            else:
                X[:, node] += W[node, pa] * X[:, pa]
        if hetero is not None and node == y_idx:
            mod_idx, coef = hetero
            X[:, node] += coef * X[:, mod_idx] * X[:, t_idx]
    return X


def interventional_ate(res: StaticDGPResult, delta: float = 1.0) -> float:
    """ATE por simulación intervencional: E[Y | do(T=t+δ)] − E[Y | do(T=t)], mismo ruido."""
    topo = _topological_order(res.dag)
    t, y = res.treatment_idx, res.outcome_idx
    base = _simulate_static(res.weights, res.nonlinear_edges, topo, res.noise,
                            hetero=res.heterogeneity, t_idx=t, y_idx=y)
    shifted = _simulate_static(res.weights, res.nonlinear_edges, topo, res.noise,
                               do={t: base[:, t] + delta}, hetero=res.heterogeneity,
                               t_idx=t, y_idx=y)
    return float(np.mean(shifted[:, y] - base[:, y]) / delta)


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
    Genera un DGP estático con DAG conocido.

    ``true_ate`` es el EFECTO TOTAL de T sobre Y: ``[(I−W)^{-1}]_{Y,T}`` si todo
    camino T⇝Y es lineal; si no, simulación intervencional con el mismo ruido.
    """
    rng = np.random.default_rng(seed)

    A = _random_dag_adjacency(p, edge_density, rng)
    weights = A.copy()
    nonzero = np.nonzero(A)
    for k in range(len(nonzero[0])):
        weights[nonzero[0][k], nonzero[1][k]] = rng.uniform(0.3, 1.5) * rng.choice([-1, 1])

    topo = _topological_order(A)
    treatment_idx = topo[len(topo) // 3]
    outcome_idx = topo[-1]
    if A[outcome_idx, treatment_idx] == 0:
        A[outcome_idx, treatment_idx] = 1.0
        weights[outcome_idx, treatment_idx] = rng.uniform(0.5, 1.5)
    direct = float(weights[outcome_idx, treatment_idx])

    E = _sample_noise(n, p, noise, rng)
    nl_kinds = ["quadratic", "threshold", "sin"]
    nl: dict[tuple[int, int], str] = {}
    for node in topo:  # mismo orden de llamadas al generador que la versión anterior
        for pa in np.where(A[node] != 0)[0]:
            if rng.random() < nonlinear_frac:
                nl[(int(node), int(pa))] = str(rng.choice(nl_kinds))

    hetero = None
    if heterogeneous:
        hetero = (int(topo[0]), 0.5 * direct)
    X = _simulate_static(weights, nl, topo, E, hetero=hetero, t_idx=treatment_idx, y_idx=outcome_idx)

    # Efecto total
    names = [f"X{i}" for i in range(p)]
    names[treatment_idx] = "T"
    names[outcome_idx] = "Y"
    res = StaticDGPResult(
        data=pd.DataFrame(), dag=A, treatment_idx=treatment_idx, outcome_idx=outcome_idx,
        true_ate=float("nan"), weights=weights, noise=E, nonlinear_edges=nl,
        direct_effect=direct, heterogeneity=hetero, variable_names=names,
    )
    if not nl:
        total = float(np.linalg.inv(np.eye(p) - weights)[outcome_idx, treatment_idx])
        if hetero is not None:
            total += hetero[1] * float(np.mean(X[:, hetero[0]]))
        res.true_ate = total
    else:
        res.true_ate = interventional_ate(res)
    if hetero is not None:
        base_total = float(np.linalg.inv(np.eye(p) - weights)[outcome_idx, treatment_idx]) \
            if not nl else res.true_ate - hetero[1] * float(np.mean(X[:, hetero[0]]))
        coef = hetero[1]
        res.true_cate_fn = lambda x0, _b=base_total, _c=coef: _b + _c * x0  # binding temprano
    # Confusores ocultos (ver R29: verdad marginal pendiente)
    all_confounders = [int(c) for c in np.where(A[treatment_idx] != 0)[0]]
    n_hidden = max(0, int(len(all_confounders) * hidden_frac))
    hidden = [int(h) for h in rng.choice(all_confounders, size=n_hidden, replace=False)] if n_hidden > 0 else []
    visible_cols = [i for i in range(p) if i not in hidden]
    res.data = pd.DataFrame(X[:, visible_cols], columns=[names[i] for i in visible_cols])
    res.confounders = all_confounders
    res.hidden_confounders = hidden
    from ..graph import CausalGraph
    res.truth_graph = CausalGraph.from_amat(A, names, convention="row_is_child")
    return res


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
    meta: dict = field(default_factory=dict)
    truth_graph: object = None   # CausalGraph canónico con rezagos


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

    # Estabilidad: radio espectral de la compañera de la forma reducida < 1 (R24)
    rho = companion_spectral_radius(B0, lagged)
    meta: dict = {"spectral_radius": rho, "rescaled": False}
    if rho >= 1.0:
        # A_k ← A_k·c^k escala exactamente las raíces de la compañera por c = 0.9/ρ
        c = 0.9 / rho
        lagged = {k: v * c ** k for k, v in lagged.items()}
        meta.update({"rescaled": True, "rescale_factor": c,
                     "spectral_radius": companion_spectral_radius(B0, lagged)})
        logger.info(f"DGP de series reescalado por {c:.3f} (ρ={rho:.3f} ≥ 1)")

    # Generar datos. ``scale`` (no estacionariedad) multiplica SOLO el ruido:
    # regímenes de volatilidad; los coeficientes no cambian (estabilidad garantizada).
    data = np.zeros((T_len, p))
    data[:max_lag] = rng.standard_normal((max_lag, p))
    regime_labels = np.zeros(T_len, dtype=int)
    E = np.zeros((T_len, p))
    for t in range(max_lag, T_len):
        eps = rng.standard_normal(p)
        scale = 1.0
        if nonstationarity == "drift":
            scale = 1.0 + 0.5 * (t / T_len)
        elif nonstationarity == "structural_break":
            if t > T_len * (1 - regime_change_frac):
                scale = 2.0
                regime_labels[t] = 1
        elif nonstationarity == "regime_switching":
            if regime_labels[t - 1] == 0:
                regime_labels[t] = 1 if rng.random() < 0.02 else 0
            else:
                regime_labels[t] = 0 if rng.random() < 0.05 else 1
            if regime_labels[t] == 1:
                scale = 1.8
        E[t] = eps * scale
    data = simulate_svar(B0, lagged, E, data[:max_lag])

    irf_horizon = min(24, T_len // 2)
    irf = analytic_irf(B0, lagged, irf_horizon, shock=0, response=p - 1)

    df = pd.DataFrame(data, columns=names)
    from ..graph import CausalGraph, Edge
    tg = CausalGraph(names, max_lag=max_lag)
    for i in range(p):
        for j in range(p):
            if B0[i, j] != 0:
                tg.add_edge(Edge(names[j], names[i], 0))
    for lag, B_lag in lagged.items():
        for i in range(p):
            for j in range(p):
                if B_lag[i, j] != 0:
                    tg.add_edge(Edge(names[j], names[i], lag))

    return TimeSeriesDGPResult(
        data=df,
        contemporaneous_dag=B0,
        lagged_coefficients=lagged,
        true_irf=irf,
        treatment_var="T",
        outcome_var="Y",
        variable_names=names,
        regime_labels=regime_labels if nonstationarity != "none" else None,
        meta=meta,
        truth_graph=tg,
    )


def _reduced_form(B0: NDArray, lagged: dict[int, NDArray]) -> dict[int, NDArray]:
    inv = np.linalg.inv(np.eye(B0.shape[0]) - B0)
    return {k: inv @ v for k, v in lagged.items()}


def companion_spectral_radius(B0: NDArray, lagged: dict[int, NDArray]) -> float:
    """Radio espectral de la matriz compañera de la forma reducida del SVAR."""
    p = B0.shape[0]
    red = _reduced_form(B0, lagged)
    L = max(red) if red else 0
    if L == 0:
        return 0.0
    C = np.zeros((p * L, p * L))
    for k in range(1, L + 1):
        C[:p, (k - 1) * p:k * p] = red.get(k, np.zeros((p, p)))
    if L > 1:
        C[p:, :-p] = np.eye(p * (L - 1))
    return float(np.max(np.abs(np.linalg.eigvals(C))))


def simulate_svar(B0: NDArray, lagged: dict[int, NDArray], E: NDArray, init: NDArray) -> NDArray:
    """x_t = B0 x_t + Σ_k A_k x_{t−k} + e_t (B0 triangular inferior; resuelto en orden de índice)."""
    T_len, p = E.shape
    m = init.shape[0]
    X = np.zeros((T_len, p))
    X[:m] = init
    for t in range(m, T_len):
        x_t = E[t].copy()
        for lag, B_lag in lagged.items():
            if t - lag >= 0:
                x_t += B_lag @ X[t - lag]
        for i in range(p):
            for j in range(i):
                x_t[i] += B0[i, j] * x_t[j]
        X[t] = x_t
    return X


def analytic_irf(B0: NDArray, lagged: dict[int, NDArray], horizon: int,
                 shock: int = 0, response: int = -1) -> NDArray:
    """IRF estructural: Ψ_0=(I−B0)^{-1}, Ψ_h=(I−B0)^{-1} Σ_k A_k Ψ_{h−k} (R24)."""
    p = B0.shape[0]
    inv = np.linalg.inv(np.eye(p) - B0)
    Psi = [inv]
    for h in range(1, horizon):
        acc = np.zeros((p, p))
        for k, A in lagged.items():
            if h - k >= 0:
                acc += A @ Psi[h - k]
        Psi.append(inv @ acc)
    return np.array([P[response, shock] for P in Psi])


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

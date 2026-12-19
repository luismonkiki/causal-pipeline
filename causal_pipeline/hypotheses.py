"""
Hipótesis causales con mapa de identificación (rediseño, iteración 8a: R51–R54, R57, R65, R52′).

Flujo: la muestra se divide en D (descubrimiento) y C (confirmación). ``discover`` ve solo D;
cada arista del consenso de D se confirma en C. Cada hipótesis recibe tres ejes
(REDISENO_PIPELINE §1.1) y una clase 1–5 (§1.2):

- **A. Dependencia** (``eje_A``): p unilateral con el signo de D, intersección-unión con los
  padres de s y de t (R57), BY sobre la familia de candidatas no artefacto (FDR ≤ q). Con F1,
  sobre ``dep_p_A`` = min(1, 2·min(p sin factores, p con factores)) (M1, Bonferroni).
- **B. Dirección** (``eje_B``/``direction_basis``): solo con base identificadora (R51).
- **C. Confusión** (``eje_C``): en esta vuelta solo la fuente F1 (factores pervasivos, R65).

``evidence_level`` (escalera 0–4 de hyp-1.0) se conserva UN ciclo como columna deprecada, con
su definición congelada; no interviene en la clase ni en el orden.
"""
from __future__ import annotations

import json
import math
import time
import warnings as _warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from . import api as _api
from . import factors as _factors
from . import idmap as _idmap
from . import plan as _plan
from . import sensitivity as _sens
from .discovery import checks
from .discovery.prior import PriorKnowledge

__all__ = ["generate_hypotheses", "HypothesisResult", "evidence_level", "LEVEL_LABELS",
           "by_qvalues", "replicated_mask", "parcorr_test", "confirm_design", "lead_design",
           "invariance_test", "env_informative_p", "one_sided_p", "iu_designs",
           "direction_basis", "axis_B", "axis_A", "edge_class", "CLASS_LABELS",
           "HYP_SCHEMA_VERSION", "HYP_COLUMNS"]

HYP_SCHEMA_VERSION = "hyp-2.9"  # IT11-6b: via de invarianza al eje C (descartada[invarianza], base invarianza); IT10-12: IU ampliada sin posibles colisionadores (z_sin_colisionadores_no_rechaza); IT10-11: ajuste no lineal por Z (ajuste_no_lineal_no_rechaza); IT10-10: Markov local con el pasado de la fuente (markov_local_rechazado); IT10-8: testigo Y en series (innovaciones del VAR); IT10-7: umbral de la clase 1; IT10-6c: testigo de estructura Y para la clase 1 (sin_testigo_y)
# hyp-2.2 (IT9-3): + subestado_clase5 (hyp-2.1: supuestos_requeridos, diagnosticos_fallidos)
LEVEL_LABELS = {0: "asociacion", 1: "estable", 2: "replicada", 3: "sobrevive_controles",
                4: "invariante"}
CLASS_LABELS = {1: "causal_bajo_supuesto", 2: "factor_comun", 3: "candidata_no_distinguible",
                4: "asociacion_sin_direccion", 5: "artefacto_o_no_replicada"}
HYP_COLUMNS = [
    "rank_evidence", "rank_novelty", "source", "target", "lag", "edge_type", "clase", "clase_label",
    "ejes", "eje_A", "eje_B", "eje_C", "direction_basis", "dep_p", "dep_q", "dep_p_factores",
    "dep_q_factores", "dep_p_A", "effect_factores", "rv", "rv_a05", "bench_var", "effect_adj_k1", "t_adj_k1",
    "robust_k1", "k_bench", "reverse_granger_p", "rho_innov",
    "evidence_level", "evidence_label", "evidence_reasons", "flags", "adjacency_freq", "directed_stability",
    "half_agreement", "pag_mark", "confusor_check", "confirm_n", "confirm_stat", "confirm_p", "confirm_q",
    "confirm_sign_agree", "effect_confirm", "effect_ci_low", "effect_ci_high", "placebo_shift_p",
    "placebo_lead_p", "placebo_lead_fail", "invariance_status", "invariance_p",
    "env_informative_p", "icp_parent", "novelty", "llm_prior", "hypothesis_text", "supuestos",
    "supuestos_requeridos", "diagnosticos_fallidos", "subestado_clase5", "plan_medicion",
]
# Topes (R43): el nivel no puede superar el valor indicado
CAPS = {"deterministic": 0, "prior_violation": 0, "bidireccional_pag": 1, "no_invariante": 2,
        "confirmacion_insuficiente": 1}
# Penalizaciones (−1 cada una, después de los topes)
PENALTIES = ("posible_confusor", "estacionalidad_comun", "entornos_estimados")
# Solo documentan (no restan). VALF-2: ``desacuerdo_mitades`` (half_agreement < 0.5) pasó de
# penalización a información: en los escenarios de series del validador marcó al 20 % de las
# hipótesis correctas (44 % en el caso realista p=32) frente al 41 % de las incorrectas (61 %);
# la variante con prueba de heterogeneidad entre mitades no discriminó (2 % frente a 2 %).
# Detalle en docs/DESVIACIONES.md.
# REV7-3: con el diagnóstico LPCMCI LOCAL (series con p > max_vars_full), ``no_descartado`` se
# marca como ``posible_confusor_local`` y solo informa: en el caso realista p=32 cayó en 15/39
# correctas frente a 11/23 incorrectas (no discrimina, mismo criterio que VALF-2).
# R53: ``retroalimentacion`` (antes ``retroalimentacion_o_confusor``) solo informa; con
# ``firma_simetrica`` (Granger inversa y |ρ de innovaciones| > 0.3, §4.2c) la fila baja UN
# puesto dentro de su clase, sin cambiar la clase.
INFO_FLAGS = ("retroalimentacion", "firma_simetrica", "agregacion_temporal_posible",
              "icp_rechaza_todo", "desacuerdo_mitades", "posible_confusor_local",
              "sin_solapamiento_factores", "sin_testigo_y", "evidencia_clase1_insuficiente",
              "markov_local_rechazado", "ajuste_no_lineal_no_rechaza",
              "z_sin_colisionadores_no_rechaza", "confusion_descartada_por_invarianza",
              "invarianza_markov_local_rechazado", "invarianza_no_lineal_no_rechaza",
              "invarianza_z_sin_colisionadores_no_rechaza")
# Eje A = «artefacto» (REDISENO §1.1): determinista, estacional o prior
ARTEFACT_FLAGS = {"deterministic": "determinista", "prior_violation": "prior",
                  "estacionalidad_comun": "estacional"}
RHO_SYMMETRIC = 0.3
POSITIVITY_R2 = 0.99   # 8b: s casi determinada por Z ∪ F ⇒ el diseño con factores no informa
MIN_OBS_PER_PARAM = 10


# ── Nivel de evidencia (R42–R43) ─────────────────────────

def evidence_level(*, stable: bool, replicated: bool, shift_ok: bool, lead_fail: bool,
                   invariance_status: str, icp_parent=np.nan, flags: Sequence[str] = (),
                   reasons: Sequence[str] = ()) -> tuple[int, str]:
    """Nivel ordinal 0–4 y razones (algoritmo determinista de R42).

    1) base = mayor k cuyos requisitos de PRUEBAS se cumplen; 2) topes de R43;
    3) se resta 1 por cada penalización. Las penalizaciones no bloquean además el nivel 3
    (se aplican una sola vez, como resta).
    """
    why = list(reasons)
    base = 0
    if stable:
        base = 1
        if replicated and shift_ok:
            base = 2
            if not lead_fail:
                base = 3
                icp_ok = not (isinstance(icp_parent, (bool, np.bool_)) and not icp_parent)
                if invariance_status == "invariante" and icp_ok:
                    base = 4
                else:
                    why.append(f"max3:invarianza={invariance_status}"
                               + ("" if icp_ok else ";icp_parent=False"))
    why.append(f"base={base}")
    level = base
    for f in flags:
        if f in CAPS and level > CAPS[f]:
            level = CAPS[f]
            why.append(f"tope_{f}={CAPS[f]}")
    pen = [f for f in flags if f in PENALTIES]
    if pen and level > 0:
        new = max(0, level - len(pen))
        why.append(f"penalizacion({'+'.join(pen)})={level}->{new}")
        level = new
    return level, ";".join(why)


# ── Utilidades estadísticas ──────────────────────────────

def _resid(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return v - Q @ (Q.T @ v)


def _basis(Z: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(Z)), Z]) if Z.size else np.ones((len(Z), 1))
    Q, _ = np.linalg.qr(A)
    return Q


def parcorr_test(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> tuple[float, float, int]:
    """Correlación parcial de y con x dado Z, Fisher-z con gl = n − |Z| − 3. Devuelve (r, p, gl)."""
    Q = _basis(Z)
    ry, rx = _resid(y, Q), _resid(x, Q)
    den = math.sqrt(float(ry @ ry) * float(rx @ rx))
    r = float(ry @ rx) / den if den > 0 else 0.0
    dof = len(y) - Z.shape[1] - 3
    if dof < 1:
        return r, float("nan"), dof
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)) * math.sqrt(dof)
    return r, float(2 * stats.norm.sf(abs(z))), dof


def _std_coef(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> float:
    M = np.column_stack([x, Z]) if Z.size else x[:, None]
    sd = M.std(axis=0)
    if y.std() == 0 or np.any(sd == 0):
        return float("nan")
    Ms = (M - M.mean(0)) / sd
    ys = (y - y.mean()) / y.std()
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(ys)), Ms]), ys, rcond=None)
    return float(beta[1])


# ── Diseño por arista ────────────────────────────────────

Spec = tuple[int, int]  # (índice de variable, rezago); rezago < 0 = adelanto


@dataclass
class EdgeDesign:
    """Columnas de una prueba: y = target(t), x = spec_x, Z = specs_z."""

    target: int
    x: Spec
    z: list[Spec]

    def build(self, X: np.ndarray, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray,
                                                                           np.ndarray, np.ndarray]:
        lags = [self.x[1]] + [l for _, l in self.z] + [0]
        lo, hi = max(lags), min(lags)  # hi ≤ 0 si hay adelantos
        T = X.shape[0]
        t = np.arange(lo, T + min(hi, 0))
        if rows is not None:
            t = t[np.isin(t, rows)]
        y = X[t, self.target]
        x = X[t - self.x[1], self.x[0]]
        Z = np.column_stack([X[t - l, v] for v, l in self.z]) if self.z else np.zeros((len(t), 0))
        return y, x, Z, t


def confirm_design(s: int, t: int, lag: int, parents: dict[int, set[Spec]], mode: str,
                   tau_max: int) -> EdgeDesign:
    """Conjunto de ajuste Z de R37 (elegido con el grafo de D, nunca mirando C)."""
    if mode == "tabular":
        z = sorted({(v, 0) for v, _ in parents.get(t, set()) if v != s})
        return EdgeDesign(t, (s, 0), z)
    z: set[Spec] = {(t, k) for k in range(1, tau_max + 1)}
    z |= {pv for pv in parents.get(t, set()) if pv != (s, lag) and not (pv[0] == t and pv[1] == 0)}
    z |= {(v, l + lag) for v, l in parents.get(s, set()) if (v, l + lag) != (t, 0)}
    z.discard((s, lag))
    return EdgeDesign(t, (s, lag), sorted(z))


def lead_design(base: EdgeDesign, h: int, tau_max: int) -> EdgeDesign:
    """Placebo de adelanto tipo Sims: x = s(t+h), Z ∪ {s(t−k): k = 0..ℓ+tau_max} (obligatorio)."""
    s, lag = base.x
    z = set(base.z) | {(s, k) for k in range(0, lag + tau_max + 1)}
    return EdgeDesign(base.target, (s, -h), sorted(z))


def iu_designs(s: int, t: int, lag: int, parents: dict[int, set[Spec]], mode: str,
               tau_max: int) -> list[EdgeDesign]:
    """R57: diseños de la intersección-unión. El primero es el de R37 (efecto reportado).

    Tabular: Z₁ = pa_D(t)∖{s} y Z₂ = pa_D(s)∖{t}. Series: Z₁ = MCI y, si Z₁ contiene padres
    contemporáneos de t, Z₂ = Z₁ sin ellos. p_conf = max de los p (Berger y Hsu 1996): una
    orientación errónea en D (s → c ← t leído como c → t) solo infla el p de un diseño.
    """
    d1 = confirm_design(s, t, lag, parents, mode, tau_max)
    if mode == "tabular":
        z2 = sorted({(v, 0) for v, _ in parents.get(s, set()) if v != t})
        return [d1, EdgeDesign(t, (s, 0), z2)]
    contemp = {(v, 0) for v, l in parents.get(t, set()) if l == 0 and v != s}
    if contemp & set(d1.z):
        return [d1, EdgeDesign(t, d1.x, sorted(set(d1.z) - contemp))]
    return [d1]


def with_factors(des: EdgeDesign, cols: Sequence[int], mode: str, tau_max: int,
                 lagged_cols: Sequence[int] | None = None) -> EdgeDesign:
    """R65: añade F(t) (columnas ``cols``) y, en series, F(t−1)…F(t−τ) (``lagged_cols``, por
    defecto las mismas) a Z."""
    z = set(des.z) | {(int(c), 0) for c in cols}
    if mode == "timeseries":
        lc = cols if lagged_cols is None else lagged_cols
        z |= {(int(c), int(l)) for c in lc for l in range(1, max(0, int(tau_max)) + 1)}
    return EdgeDesign(des.target, des.x, sorted(z))


def factor_exclusion(t: int, parents: dict[int, set[Spec]]) -> tuple[int, ...]:
    """Series que no entran en F(t) para la arista →t: t y TODOS sus descendientes
    contemporáneos en D (cierre transitivo de «hijo a rezago 0»)."""
    children: dict[int, set[int]] = {}
    for v, ps in parents.items():
        for (u, lag) in ps:
            if lag == 0 and u != v:
                children.setdefault(int(u), set()).add(int(v))
    out, stack = {int(t)}, [int(t)]
    while stack:
        for c in children.get(stack.pop(), ()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return tuple(sorted(out))


def one_sided_p(r: float, dof: int, sigma: float, r0: float = 0.0) -> float:
    """p⁺ = Φ̄(√gl·(atanh(σr) − atanh(max(0, σr0)))) (Fisher); σ = signo esperado (de D).
    σ = 0 o NaN ⇒ 1. ``r0`` = 0 es la nula usual ρ = 0."""
    if dof < 1 or not np.isfinite(r):
        return float("nan")
    if not np.isfinite(sigma) or sigma == 0:
        return 1.0
    sg = float(np.sign(sigma))
    z0 = float(np.arctanh(min(max(0.0, sg * float(r0)), 0.999999)))
    z = float(np.arctanh(np.clip(sg * r, -0.999999, 0.999999)))
    return float(stats.norm.sf((z - z0) * math.sqrt(dof)))


# ── Ejes y clases (R51, R52′) ────────────────────────────

LINGAM_ALGS = ("directlingam", "icalingam", "varlingam", "lingam")


def direction_basis(edge_type: str, lag: int, prior_status: str = "", flags: str = "",
                    algorithms: str = "", lingam_agrees: bool | None = None) -> str:
    """R51: base identificadora de la dirección: tiempo | lingam | cpdag | prior | ninguna.

    ``lingam`` exige que algún algoritmo LiNGAM apoye la arista **y** que su orientación
    coincida con la agregada (``lingam_agrees``, calculado con el grafo de cada LiNGAM en D).
    Con ``lingam_agrees=None`` (sin grafos por algoritmo) basta el apoyo en ``algorithms``.
    """
    if edge_type != "-->":
        return "ninguna"  # ---, o-o, x-x, <->, o-> (o-> = «s → t o causa común»)
    if int(lag) > 0:
        return "tiempo"
    if prior_status == "required" or "oriented_by_prior" in str(flags):
        return "prior"
    algs = [a.strip().lower() for a in str(algorithms).split(";") if a.strip()]
    if any(any(k in a for k in LINGAM_ALGS) for a in algs) and lingam_agrees is not False:
        return "lingam"
    return "cpdag"


def lingam_orientation_agrees(per_algorithm: dict, source: str, target: str) -> bool | None:
    """True si algún grafo LiNGAM de D orienta source → target (rezago 0) como la tabla
    agregada; False si hay grafos LiNGAM y ninguno lo hace; None si no hay grafos LiNGAM."""
    graphs = [g for a, g in (per_algorithm or {}).items()
              if any(k in str(a).lower() for k in LINGAM_ALGS)]
    if not graphs:
        return None
    for g in graphs:
        try:
            e = g.edge(source, target, 0)
        except ValueError:
            continue
        if e is not None and e.edge_type == "-->" and e.source == source and e.target == target:
            return True
    return False


AXIS_B = {"tiempo": "tiempo", "lingam": "no_gaussianidad", "cpdag": "v_estructura",
          "prior": "prior", "ninguna": "ninguna", "invarianza": "invarianza"}


def axis_B(basis: str) -> str:
    """Vocabulario del eje B (§1.1) a partir de ``direction_basis`` (R51)."""
    return AXIS_B.get(basis, "ninguna")


def axis_A(dep_p: np.ndarray, artefact: Sequence[str], q_level: float) -> tuple[list[str], np.ndarray]:
    """Eje A (R52′): BY sobre la familia de candidatas NO artefacto con p finito.

    ``dep_p`` ya es unilateral (signo de D) y de intersección-unión. ``artefact`` lleva el
    motivo («determinista», «prior», «estacional») o "" por fila. Devuelve (eje_A, q).
    """
    p = np.asarray(dep_p, dtype=float)
    art = np.asarray([bool(a) for a in artefact])
    fam = ~art & np.isfinite(p)
    q = np.full(len(p), np.nan)
    if fam.any():
        q[fam] = by_qvalues(p[fam])
    lab = []
    for i in range(len(p)):
        if art[i]:
            lab.append(f"artefacto[{artefact[i]}]")
        elif fam[i] and q[i] <= q_level:
            lab.append("replicada")
        else:
            lab.append("no_replicada")
    return lab, q


def edge_class(A: str, B: str, C: str) -> int:
    """Clase 1–5 de §1.2 (la primera regla que se cumple, en este orden)."""
    if A != "replicada":
        return 5
    if C.startswith("indicada") and "alternativa=" not in C:
        return 2  # §8.5-3: con una alternativa que avisa, no es «factor común» (cae a 3 o 4)
    if B == "ninguna":
        return 4
    if C.startswith("descartada"):
        return 1
    return 3


# ── Entornos e invarianza (R39, R41) ─────────────────────

def env_informative_p(x: np.ndarray, env: np.ndarray) -> float:
    """ANOVA de una vía + Levene sobre la fuente entre entornos, combinados por Bonferroni."""
    groups = [x[env == e] for e in np.unique(env)]
    groups = [g for g in groups if len(g) > 2]
    if len(groups) < 2:
        return float("nan")
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        pa = stats.f_oneway(*groups).pvalue
        pl = stats.levene(*groups).pvalue
    return float(min(1.0, 2 * min(pa, pl)))


def prewhiten(x: np.ndarray, k: int) -> np.ndarray:
    """Residuo AR(k) de x (misma longitud; los k primeros quedan como x − media).

    En series, ANOVA/Levene sobre bloques de una serie autocorrelacionada rechazan de más
    (las medias de bloque varían por la persistencia); se prueba sobre las innovaciones.
    """
    k = max(1, int(k))
    out = x - x.mean()
    if len(x) <= 3 * k:
        return out
    Y = x[k:]
    L = np.column_stack([np.ones(len(Y))] + [x[k - j:len(x) - j] for j in range(1, k + 1)])
    beta, *_ = np.linalg.lstsq(L, Y, rcond=None)
    out[k:] = Y - L @ beta
    return out


def invariance_test(y: np.ndarray, x: np.ndarray, Z: np.ndarray, env: np.ndarray) -> float:
    """Prueba local de invarianza (aprox. del «método II» de ICP): Chow con interacciones
    entorno × regresor (F) y Levene sobre los residuos agrupados, combinadas por Bonferroni."""
    M = np.column_stack([np.ones(len(y)), x, Z]) if Z.size else np.column_stack([np.ones(len(y)), x])
    labs = np.unique(env)
    beta, *_ = np.linalg.lstsq(M, y, rcond=None)
    res_p = y - M @ beta
    rss_p = float(res_p @ res_p)
    blocks = [M * (env == e)[:, None] for e in labs]
    F_full = np.column_stack(blocks)
    bf, *_ = np.linalg.lstsq(F_full, y, rcond=None)
    res_f = y - F_full @ bf
    rss_f = float(res_f @ res_f)
    k_p, k_f = M.shape[1], F_full.shape[1]
    dof = len(y) - k_f
    if dof < 1 or rss_f <= 0:
        return float("nan")
    Fst = ((rss_p - rss_f) / (k_f - k_p)) / (rss_f / dof)
    p_chow = float(stats.f.sf(Fst, k_f - k_p, dof))
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        p_lev = float(stats.levene(*[res_p[env == e] for e in labs]).pvalue)
    return float(min(1.0, 2 * min(p_chow, p_lev)))


def icp_parent_check(y: np.ndarray, candidates: np.ndarray, env: np.ndarray, s_col: int,
                     alpha: float = 0.05) -> tuple[Any, str]:
    """ICP completo con ``causalicp`` (opcional). Devuelve (s ∈ estimate | NaN, nota)."""
    try:
        import causalicp
    except ImportError:
        return np.nan, "icp_no_instalado"
    data = [np.column_stack([candidates[env == e], y[env == e]]) for e in np.unique(env)]
    target = candidates.shape[1]
    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            res = causalicp.fit(data, target, alpha=alpha, verbose=False, color=False)
    except Exception as exc:  # anotado
        return np.nan, f"icp_error:{type(exc).__name__}"
    if res.estimate is None:
        return np.nan, "icp_rechaza_todo"
    return bool(s_col in res.estimate), "icp_ok"


# ── Resultado ────────────────────────────────────────────

@dataclass
class HypothesisResult:
    """Hipótesis rankeadas (esquema ``hyp-1.0``) y metadatos del procedimiento."""

    hypotheses: pd.DataFrame
    self_loops: pd.DataFrame
    discovery: Any
    split: dict
    environments: dict
    warnings: list[str]
    config: dict
    timings: dict[str, float] = field(default_factory=dict)
    id_map: dict = field(default_factory=dict)
    factors: list = field(default_factory=list)
    plan: dict = field(default_factory=dict)

    def to_csv(self, path) -> None:
        self.hypotheses.to_csv(path, index=False)

    def causales(self) -> pd.DataFrame:
        """Clases 1 y 3 (``hypotheses_causales.csv``, §4.4)."""
        return self.hypotheses[self.hypotheses.clase.isin([1, 3])].reset_index(drop=True)

    def asociaciones(self) -> pd.DataFrame:
        """Clase 4 (``asociaciones.csv``)."""
        return self.hypotheses[self.hypotheses.clase == 4].reset_index(drop=True)

    def factores_comunes(self) -> pd.DataFrame:
        """Una fila por factor descubierto (``factores_comunes.csv``)."""
        t = _plan.factor_table(self.factors)
        if len(t):
            t["motivo"] = (self.config.get("factors") or {}).get("reason", "")
        return t

    def write_outputs(self, out_dir) -> dict[str, Path]:
        """Escribe hypotheses.csv, hypotheses_causales.csv, factores_comunes.csv,
        asociaciones.csv, plan.json, self_loops.csv y result.json en ``out_dir``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {k: out / k for k in ("hypotheses.csv", "hypotheses_causales.csv",
                                      "factores_comunes.csv", "asociaciones.csv", "plan.json",
                                      "self_loops.csv", "result.json")}
        self.to_csv(paths["hypotheses.csv"])
        self.causales().to_csv(paths["hypotheses_causales.csv"], index=False)
        self.factores_comunes().to_csv(paths["factores_comunes.csv"], index=False)
        self.asociaciones().to_csv(paths["asociaciones.csv"], index=False)
        paths["plan.json"].write_text(json.dumps(self.plan, indent=2, default=_api._json_default,
                                                 ensure_ascii=False), encoding="utf-8")
        self.self_loops.to_csv(paths["self_loops.csv"], index=False)
        self.to_json(paths["result.json"])
        return paths

    def to_json(self, path) -> None:
        payload = {"schema_version": HYP_SCHEMA_VERSION,
                   "hypotheses": json.loads(self.hypotheses.to_json(orient="records")),
                   "self_loops": json.loads(self.self_loops.to_json(orient="records")),
                   "split": self.split, "environments": self.environments,
                   "warnings": self.warnings, "config": self.config, "timings": self.timings,
                   "id_map": self.id_map,
                   "discovery_warnings": self.discovery.warnings,
                   "discovery_failures": self.discovery.failures}
        Path(path).write_text(json.dumps(payload, indent=2, default=_api._json_default,
                                         ensure_ascii=False), encoding="utf-8")

    def summary(self, top: int = 20) -> str:
        """Texto en español: una línea por hipótesis, por clase (y novedad aparte, si existe)."""
        h = self.hypotheses.head(top)
        lines = ["Hipótesis por clase (1 = causal bajo un supuesto nombrado … 5 = artefacto o no "
                 "replicada); la clase NO es probabilidad de causalidad"]
        lines += _idmap.id_map_lines(self.id_map)
        fac = self.config.get("factors") or {}
        lines.append(f"Factores pervasivos (F1): k={fac.get('k', 0)} — {fac.get('reason', '')}")
        if len(self.hypotheses) and "supuestos" in self.hypotheses:
            lines += _plan.short_list(self.hypotheses, self.factors, self.config.get("mode", ""))
        lines.append(f"Todas las hipótesis (primeras {top}):")
        has_nov = self.hypotheses["novelty"].notna().any()
        for r in h.itertuples(index=False):
            lag = f"(t−{r.lag})" if self.config.get("mode") == "timeseries" else ""
            arrow = "—" if r.direction_basis == "ninguna" else "→"
            nov = f" | novedad={r.novelty:.2f} (rank {int(r.rank_novelty)})" if has_nov and \
                pd.notna(r.novelty) else ""
            rv = f" | RV={r.rv:.2f}" if pd.notna(r.rv) else ""
            lines.append(f"{int(r.rank_evidence):>3}. {r.source}{lag} {arrow} {r.target} | "
                         f"clase {int(r.clase)} ({r.clase_label}) | A={r.eje_A} B={r.eje_B} "
                         f"C={r.eje_C} | q={r.dep_q:.3g}{rv}{nov}")
        return "\n".join(lines)


# ── Preparación ──────────────────────────────────────────

def _env_labels(data: pd.DataFrame, environments, prior: PriorKnowledge | None,
                mode: str) -> tuple[pd.DataFrame, np.ndarray | None, str, list[str]]:
    """Separa la etiqueta de entorno y valida su exogeneidad (R39)."""
    warns: list[str] = []
    tier0 = set(prior.tiers[0]) if prior is not None and prior.tiers else set()
    if isinstance(environments, pd.Series):
        name = environments.name
        if name is not None and str(name) in map(str, data.columns) and str(name) not in tier0:
            raise ValueError(f"El entorno se deriva de la variable analizada {name!r}: no es exógeno "
                             "(declárela en el tier 0 del prior si lo es)")
        if len(environments) != len(data):
            raise ValueError("environments debe tener una etiqueta por fila")
        return data, np.asarray(environments.astype(str)), "usuario", warns
    if isinstance(environments, str) and environments not in ("auto", "none", "detect"):
        if environments not in data.columns:
            raise ValueError(f"Columna de entorno inexistente: {environments!r}")
        col = data[environments]
        if environments in tier0:
            return data, np.asarray(col.astype(str)), "usuario(tier0)", warns
        if pd.api.types.is_numeric_dtype(col) and col.nunique() > 20:
            raise ValueError(f"La columna de entorno {environments!r} parece una variable analizada "
                             "(numérica continua): defina los entornos de forma exógena o declárela "
                             "en el tier 0")
        return data.drop(columns=[environments]), np.asarray(col.astype(str)), "usuario", warns
    if environments == "detect":
        raise ValueError("environments='detect' (ruptures) no está implementado en esta iteración")
    return data, None, str(environments), warns


def _parents_from_consensus(edges: pd.DataFrame, idx: dict[str, int]) -> dict[int, set[Spec]]:
    par: dict[int, set[Spec]] = {}
    for r in edges[edges.in_consensus & (edges.edge_type == "-->")].itertuples(index=False):
        par.setdefault(idx[r.target], set()).add((idx[r.source], int(r.lag)))
    return par


def _prepare_confirm(C: pd.DataFrame, res, mode: str) -> pd.DataFrame:
    """Aplica a C la MISMA transformación que discover aplicó a D (sin mirar C para decidirla)."""
    cfg = res.config
    Cd = C[res.variables].astype(float).copy()
    if mode == "timeseries":
        tr = cfg.get("transform", "none")
        if tr == "diff":
            Cd = Cd.diff().iloc[1:]
        elif tr == "auto":
            ur = [c for c in res.diagnostics.get("stationarity", {}).get("unit_root", [])
                  if c in Cd.columns]
            for c in ur:
                Cd[c] = Cd[c].diff()
            Cd = Cd.iloc[1:] if ur else Cd
        seas = res.diagnostics.get("seasonality") or {}
        if cfg.get("deseasonalize") and seas.get("period"):
            Cd = checks.deseasonalize(Cd, int(seas["period"]))
    sd = Cd.std(ddof=0).replace(0, 1.0)
    return (Cd - Cd.mean()) / sd


# ── API principal ────────────────────────────────────────

def generate_hypotheses(
    data: pd.DataFrame,
    mode: Literal["auto", "tabular", "timeseries"] = "auto",
    environments="auto",
    confirm_frac: float = 0.5,
    confirm_method: Literal["parcorr", "dml"] = "parcorr",
    q_level: float = 0.05,
    n_placebo: int = 99,
    lead_horizons: Sequence[int] | None = None,
    seed: int = 0,
    factors: bool = True,
    domains: dict[str, Sequence[str]] | None = None,
    **discover_kwargs,
) -> HypothesisResult:
    """Genera hipótesis causales con ejes A/B/C y clase 1–5 (REDISENO_PIPELINE §1).

    La clase NO es una probabilidad de causalidad: dice qué está identificado y bajo qué
    supuesto. Clase 1 exige que la confusión se descarte con una prueba positiva (en esta
    versión, solo el ajuste por factores pervasivos, F1); sin F1, una dependencia dirigida
    replicada queda en la clase 3 («no distinguible de confusión»), con su valor de robustez.
    ``factors=False`` desactiva la etapa E2 (R65). ``aggregated=True`` (opcional) declara datos
    agregados en el tiempo (solo advierte). ``evidence_level`` (0–4) es una columna deprecada.
    ``domains`` (opcional, {dominio: [columnas]}) solo describe: correlación de cada factor con
    cada dominio en el plan de medición (R67) y en ``factores_comunes``; no cambia ninguna clase.

    Además de la tabla: ``result.id_map`` (R66, mapa de identificabilidad E0), ``result.factors``
    (huella de cada factor) y ``result.plan`` (``plan.json``, R67).
    """
    t_all = time.perf_counter()
    if not 0.2 <= confirm_frac <= 0.7:
        raise ValueError(f"confirm_frac debe estar en [0.2, 0.7] (recibido {confirm_frac})")
    if confirm_method not in ("parcorr", "dml"):
        raise ValueError(f"confirm_method desconocido: {confirm_method}")
    if not 0 < q_level < 1:
        raise ValueError("q_level debe estar en (0, 1)")
    if n_placebo < 1:
        raise ValueError("n_placebo debe ser ≥ 1")
    aggregated = bool(discover_kwargs.pop("aggregated", False))
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    if domains is not None:
        if not isinstance(domains, dict):
            raise ValueError("domains debe ser un dict {dominio: [columnas]}")
        bad = [c for cols in domains.values() for c in cols if c not in data.columns]
        if bad:
            raise ValueError(f"domains nombra columnas inexistentes: {bad}")
    mode = _api._detect_mode(data, mode)
    if confirm_method == "dml" and mode == "timeseries":
        raise ValueError("confirm_method='dml' no está disponible en series: el cross-fitting i.i.d. "
                         "no es válido con dependencia temporal")
    prior = discover_kwargs.get("prior")
    data, env_all, env_kind, warns = _env_labels(data, environments, prior, mode)
    if env_all is not None and len(np.unique(env_all)) > max(2, len(data) // 20):
        raise ValueError(f"Demasiados entornos ({len(np.unique(env_all))}) para n={len(data)}: "
                         "use una etiqueta categórica con pocos niveles")
    rng = np.random.default_rng(seed)
    n = len(data)
    budget = discover_kwargs.get("budget") or _api.Budget()

    # ── R36: división ───────────────────────────────────
    if mode == "tabular":
        if env_all is not None:
            c_idx = []
            for e in np.unique(env_all):
                rows = np.flatnonzero(env_all == e)
                perm = rng.permutation(rows)
                c_idx.extend(perm[: int(math.ceil(confirm_frac * len(rows)))])
            c_pos = np.sort(np.asarray(c_idx))
        else:
            c_pos = np.sort(rng.permutation(n)[: int(math.ceil(confirm_frac * n))])
        d_pos = np.setdiff1d(np.arange(n), c_pos)
        if n * confirm_frac < 100:
            warns.append(f"Confirmación con pocas observaciones (n·confirm_frac={n * confirm_frac:.0f} "
                         "< 100): baja potencia")
    else:
        n_d = int(math.floor((1 - confirm_frac) * n))
        d_pos = np.arange(n_d)
        c_pos = None  # se fija tras discover (el hueco depende de tau_max y block_length)
        if n * confirm_frac < 120:
            warns.append(f"Confirmación con pocas observaciones (T·confirm_frac={n * confirm_frac:.0f} "
                         "< 120): baja potencia")
    D = data.iloc[d_pos]

    t0 = time.perf_counter()
    if mode == "timeseries":
        # F13: la regla de rezagos usa el T total, no el de D; si no, confirm_frac=0.5 bastaba
        # para bajar tau_max (a 1 con p=32, T=360) y volver imposibles los rezagos ≥ 2.
        discover_kwargs.setdefault("lag_budget_T", n)
    res = _api.discover(D, mode=mode, seed=seed, **discover_kwargs)
    t_disc = time.perf_counter() - t0
    t1 = time.perf_counter()

    tau_max = int(res.config.get("tau_max") or 0)
    tau_req = int(res.config.get("tau_max_requested") or 0)
    if mode == "timeseries" and tau_max < tau_req:
        warns.append(f"tau_max aplicado = {tau_max} < pedido = {tau_req} (presupuesto de rezagos): "
                     f"ninguna hipótesis puede tener rezago > {tau_max}")
    if mode == "timeseries":
        gap = tau_max + int(res.config.get("block_length") or 0)
        c_pos = np.arange(len(d_pos) + gap, n)
        split = {"D": [int(d_pos[0]), int(d_pos[-1])], "gap": gap,
                 "C": [int(c_pos[0]), int(c_pos[-1])] if len(c_pos) else None,
                 "n_D": int(len(d_pos)), "n_C": int(len(c_pos))}
    else:
        split = {"D_index": data.index[d_pos].tolist(), "C_index": data.index[c_pos].tolist(),
                 "n_D": int(len(d_pos)), "n_C": int(len(c_pos)), "stratified": env_all is not None}
    if len(c_pos) < 20:
        raise ValueError(f"La parte de confirmación tiene solo {len(c_pos)} observaciones")
    C = data.iloc[c_pos]
    Cz = _prepare_confirm(C, res, mode)
    Xc = Cz.to_numpy(dtype=float)
    names = list(res.variables)
    idx = {v: i for i, v in enumerate(names)}
    T_C = Xc.shape[0]
    offset = len(C) - T_C  # filas perdidas al diferenciar C
    # D con la MISMA transformación (para el signo esperado y la etapa E2)
    Xd = _prepare_confirm(D, res, mode).to_numpy(dtype=float)


    # ── E2 (R65): factores pervasivos en D ──────────────
    tau_var = max(1, tau_max)
    fm = None
    if factors:
        fm = _factors.estimate_factors(Xd, names, tau_var, timeseries=(mode == "timeseries"))
    U_D = _factors.var_innovations(Xd, tau_var) if mode == "timeseries" else None
    R_innov = np.corrcoef(U_D, rowvar=False) if U_D is not None and len(U_D) > 3 else None
    # ── IT10-6: testigo de estructura Y en D. Tabular: sobre los datos. IT10-8, series: sobre
    # las innovaciones del VAR(τ) en D, que siguen el SEM contemporáneo (Swanson y Granger 1997;
    # Hyvärinen et al. 2010; Moneta et al. 2013). Solo se usa en filas con rezago 0.
    if mode == "tabular":
        ywit = YWitness(Xd)
    elif U_D is not None and len(U_D) > 3:
        ywit = YWitness(U_D)
    else:
        ywit = None
    # ── E0 (R66): mapa de identificabilidad (descriptivo; muestra completa transformada) ──
    Xall_df = _prepare_confirm(data, res, mode)
    Xall = Xall_df.to_numpy(dtype=float)
    off_all = len(data) - len(Xall)
    id_map = _idmap.build_id_map(X_all=Xall, names=names, mode=mode, tau=tau_var, fm=fm,
                                 diagnostics=res.diagnostics, env_kind=env_kind, env_labels=env_all,
                                 index=data.index, offset=off_all, config=res.config, seed=seed,
                                 prior=prior)
    footprints = _plan.factor_footprints(fm, Xall, names, mode, data.index, off_all, domains)

    # ── R39: entornos dentro de C ───────────────────────
    if env_all is not None:
        env_c = env_all[c_pos][offset:]
        env_info = {"kind": env_kind, "labels": sorted(map(str, np.unique(env_c)))}
    elif mode == "timeseries" and env_kind == "auto":
        K = 3 if T_C >= 300 else 2
        env_c = np.concatenate([np.full(len(b), k) for k, b in
                                enumerate(np.array_split(np.arange(T_C), K))]).astype(str)
        env_info = {"kind": "auto_bloques", "K": K}
    else:
        env_c = None
        env_info = {"kind": "sin_entornos"}
        warns.append("Sin entornos: la invarianza no se evalúa y el nivel máximo es 3"
                     + (" (en tabular no se crean entornos automáticos: el orden de las filas no "
                        "tiene significado)" if mode == "tabular" else ""))
    if env_c is not None:
        env_info["sizes"] = {str(k): int(v) for k, v in zip(*np.unique(env_c, return_counts=True))}

    # ── Candidatas ──────────────────────────────────────
    E = res.edges
    cons = E[E.in_consensus]
    self_loops = cons[cons.source == cons.target].reset_index(drop=True)
    cand = cons[cons.source != cons.target].reset_index(drop=True)
    parents = _parents_from_consensus(E, idx)
    adj0 = adjacency_from_consensus(E, idx)   # IT10-12
    period = None
    latent_local = (res.diagnostics.get("latent_check") or {}).get("method") == "lpcmci_local"
    seas = res.diagnostics.get("seasonality") or {}
    if seas.get("period"):
        period = int(seas["period"])
    elif mode == "timeseries":
        period = checks.season_period_from_index(data.index)
    seasonal_vars = set((seas.get("series") or {}).keys())
    leads = list(lead_horizons) if lead_horizons is not None else \
        [1, 2, 3] + ([period] if period and period not in (1, 2, 3) else [])
    agg_possible = aggregated or (mode == "timeseries" and isinstance(data.index, pd.PeriodIndex)
                                  and data.index.freqstr[:1].upper() in ("Q", "A", "Y"))

    rows = []
    for r in cand.itertuples(index=False):
        s, t, lag = idx[r.source], idx[r.target], int(r.lag)
        des = confirm_design(s, t, lag, parents, mode, tau_max)
        y, x, Z, tt = des.build(Xc)
        flags: list[str] = []
        row = {"source": r.source, "target": r.target, "lag": lag, "edge_type": r.edge_type,
               "adjacency_freq": r.adjacency_freq, "directed_stability": r.directed_stability,
               "half_agreement": r.half_agreement, "pag_mark": r.pag_mark,
               "confusor_check": r.confusor_check,
               "novelty": r.novelty, "llm_prior": r.llm_prior, "strength_D": r.strength,
               "prior_status": r.prior_status, "D_flags": r.flags,
               "effect_ci_low": np.nan, "effect_ci_high": np.nan}
        n_eff = len(y)
        row["confirm_n"] = n_eff
        need = MIN_OBS_PER_PARAM * (Z.shape[1] + 2)
        insufficient = n_eff < need
        if insufficient:
            flags.append("confirmacion_insuficiente")
            row.update(confirm_stat=np.nan, confirm_p=np.nan, effect_confirm=np.nan,
                       placebo_shift_p=np.nan, placebo_lead_p=np.nan)
        else:
            rr, pp, _ = parcorr_test(y, x, Z)
            row.update(confirm_stat=rr, confirm_p=pp, effect_confirm=_std_coef(y, x, Z))
            if confirm_method == "dml":
                row.update(_dml_confirm(y, x, Z, seed))
            # R40a: nula que conserva la autocorrelación / permutación
            row["placebo_shift_p"] = _placebo_shift(Xc, des, rr, mode, n_placebo, rng, env_c, tt,
                                                    period if mode == "timeseries" else None)
            # R40b: adelanto tipo Sims (series)
            if mode == "timeseries":
                lp = []
                for h in leads:
                    ld = lead_design(des, h, tau_max)
                    yl, xl, Zl, _ = ld.build(Xc)
                    if len(yl) >= MIN_OBS_PER_PARAM * (Zl.shape[1] + 2):
                        lp.append(parcorr_test(yl, xl, Zl)[1])
                row["placebo_lead_p"] = min(1.0, min(lp) * len(lp)) if lp else np.nan
            else:
                row["placebo_lead_p"] = np.nan
        row["placebo_lead_fail"] = bool(pd.notna(row["placebo_lead_p"]) and row["placebo_lead_p"] < 0.05)
        sD = r.strength
        row["confirm_sign_agree"] = bool(pd.notna(sD) and pd.notna(row["effect_confirm"])
                                         and np.sign(sD) == np.sign(row["effect_confirm"]))
        # R41: invarianza local
        status, inv_p, inf_p, icp = "sin_entornos", np.nan, np.nan, np.nan
        if env_c is not None and not insufficient:
            ev = env_c[tt]
            labs, counts = np.unique(ev, return_counts=True)
            if len(labs) < 2 or counts.min() < MIN_OBS_PER_PARAM * (Z.shape[1] + 2):
                status = "insuficiente"
            else:
                inf_p = env_informative_p(prewhiten(x, tau_max) if mode == "timeseries" else x, ev)
                inv_p = invariance_test(y, x, Z, ev)
                # IT11-6: invarianza inversa (s ~ t + Z); con E sobre la causa debe rechazar.
                row["_inv_rev_p"] = invariance_test(x, y, Z, ev)
                if pd.notna(inv_p) and inv_p < 0.05:
                    status = "no_invariante"
                elif pd.notna(inf_p) and inf_p < 0.05:
                    status = "invariante"
                else:
                    status = "no_informativo"
                if mode == "tabular" and Z.shape[1] + 1 <= 8:
                    icp, note = icp_parent_check(y, np.column_stack([x, Z]), ev, 0)
                    if note == "icp_rechaza_todo":
                        flags.append("icp_rechaza_todo")
                    row["icp_note"] = note
        row.update(invariance_status=status, invariance_p=inv_p, env_informative_p=inf_p,
                   icp_parent=icp, _env_user=bool(env_c is not None and env_info.get("kind") == "usuario"))
        # R43: banderas
        if "deterministic" in str(r.flags):
            flags.append("deterministic")
        if r.prior_status in ("forbidden", "tier_violation"):
            flags.append("prior_violation")
        if r.confusor_check == "indicado":
            flags.append("bidireccional_pag")
        if status == "no_invariante":
            flags.append("no_invariante")
        if r.confusor_check == "no_descartado":
            flags.append("posible_confusor_local" if latent_local else "posible_confusor")
        if pd.notna(r.half_agreement) and r.half_agreement < 0.5:
            flags.append("desacuerdo_mitades")  # VALF-2: solo información (INFO_FLAGS)
        if r.source in seasonal_vars and r.target in seasonal_vars and \
                not res.config.get("deseasonalize"):
            flags.append("estacionalidad_comun")
        # R53: Granger inversa (identidad de Sims) solo informativa
        row["reverse_granger_p"] = row["placebo_lead_p"]
        if row["placebo_lead_fail"]:
            flags.append("retroalimentacion")
        row["rho_innov"] = float(R_innov[s, t]) if R_innov is not None else np.nan
        if row["placebo_lead_fail"] and abs(row["rho_innov"]) > RHO_SYMMETRIC:
            flags.append("firma_simetrica")
        # R51, R57, R65, R54
        la = (lingam_orientation_agrees(res.per_algorithm, r.source, r.target)
              if r.edge_type == "-->" and lag == 0 else None)
        row["direction_basis"] = direction_basis(r.edge_type, lag, r.prior_status, r.flags,
                                                 getattr(r, "algorithms", ""), la)
        row.update(_axis_inputs(Xc, Xd, fm, names, s, t, lag, parents, mode, tau_max))
        # IT10-6/IT10-8: testigo Y (rezago 0, con base de dirección); se usa en el eje C.
        row["_y_witness"] = np.nan
        if ywit is not None and lag == 0 and row["direction_basis"] != "ninguna":
            z1 = [v for v, l in parents.get(t, set()) if l == 0 and v != s]
            row["_y_witness"] = bool(ywit.has_witness(s, t, z1))
        # IT10-10: Markov local con el pasado de la fuente (series con rezago ≥ 1, en D).
        row["_lm_p"] = (local_markov_p(Xd, confirm_design(s, t, lag, parents, mode, tau_max))
                        if mode == "timeseries" and lag >= 1 else np.nan)
        # IT10-11/12: GCM no lineal sobre los diseños de la IU y, en tabular, IU ampliada sin
        # posibles colisionadores (en D).
        _ius = iu_designs(s, t, lag, parents, mode, tau_max)
        row["_nl_p"] = robust_z_p(Xd, _ius, nonlinear_only=True)
        row["_red_p"] = (robust_z_p(Xd, collider_free_designs(_ius, s, t, adj0))
                         if mode == "tabular" else np.nan)
        if row.pop("_fac_positivity", False):
            flags.append("sin_solapamiento_factores")
        if mode == "timeseries" and pd.notna(row.get("_mech_p")):
            row["_mech_row"] = int(row["_mech_row"])
        if agg_possible:
            flags.append("agregacion_temporal_posible")
        row["flags"] = ";".join(flags)
        row["_insufficient"] = insufficient
        rows.append(row)

    H = pd.DataFrame(rows)

    def _c_date(row: int) -> str:
        i = offset + int(row)
        return str(data.index[c_pos[i]]) if 0 <= i < len(c_pos) else str(row)

    freq = data.index.freqstr[:1].upper() if isinstance(data.index, pd.PeriodIndex) else ""
    tier0 = list(prior.tiers[0]) if prior is not None and prior.tiers else []
    ctx = _plan.context(mode=mode, fm=fm, footprints=footprints, breaks=id_map.get("quiebres", {}),
                        unit={"M": "meses", "Q": "trimestres", "A": "años", "Y": "años"}.get(
                            freq, "observaciones"),
                        tier0=[str(v) for v in tier0], f4=id_map["F4"]["estado"] == "disponible",
                        f4_levels=id_map["F4"].get("niveles", []),
                        zero_frac={str(c): float((data[c] == 0).mean()) for c in names
                                   if c in data.columns},
                        unit_root=list((res.diagnostics.get("stationarity") or {}).get("unit_root", [])),
                        transform=res.config.get("transform", "none"), c_date=_c_date)
    plans: list[list[dict]] = []
    if len(H):
        H, plans = _finalize(H, q_level, mode, res, fm, ctx)
    else:
        H = pd.DataFrame(columns=HYP_COLUMNS)
    H.attrs["schema_version"] = HYP_SCHEMA_VERSION
    t_post = time.perf_counter() - t1
    timings = {"discover": t_disc, "post": t_post, "total": time.perf_counter() - t_all}
    cfg = {"mode": mode, "confirm_frac": confirm_frac, "confirm_method": confirm_method,
           "q_level": q_level, "n_placebo": n_placebo, "lead_horizons": leads, "seed": seed,
           "season_period": period, "tau_max": tau_max, "tau_max_requested": tau_req,
           "lag_budget_T": res.config.get("lag_budget_T"), "aggregated": agg_possible,
           "min_stability": res.config.get("min_stability"), "environments": env_info["kind"],
           "placebo_null": ("permutacion" if mode == "tabular" else
                            "ciclos" if period and period > 1 and T_C // period >= 5 else "desfase"),
           "factors": fm.to_dict() if fm is not None else {"k": 0, "reason": "desactivado (factors=False)"},
           "axis_A_null": "ρ(t, s | Z) = 0 o signo opuesto al de D, para alguno de los diseños de "
                          "la intersección-unión (BY unilateral, q)",
           "class_labels": CLASS_LABELS,
           "deprecated": {"evidence_level": "escalera 0–4 de hyp-1.0, congelada; se retira en el "
                                            "próximo ciclo"}}
    if mode == "timeseries" and (res.config.get("min_stability") or 0.5) < 0.8:
        warns.append("En series se recomienda min_stability=0.8 para el nivel 1 (validación: la franja "
                     "0.5–0.6 acierta < 50 %)")
    nonflat = H[H.invariance_status == "no_invariante"] if len(H) else H
    if len(H) and len(nonflat) / len(H) >= 0.5 and env_c is not None:
        warns.append(f"{len(nonflat)} de {len(H)} hipótesis con mecanismo inestable entre entornos: "
                     "posible cambio de régimen")
    plan_doc = _plan.plan_json(H, footprints, id_map, plans, mode) if len(H) else \
        _plan.plan_json(H, footprints, id_map, [], mode)
    return HypothesisResult(hypotheses=H, self_loops=self_loops, discovery=res, split=split,
                            environments=env_info, warnings=warns + list(res.warnings),
                            config=cfg, timings=timings, id_map=id_map, factors=footprints,
                            plan=plan_doc)


def shift_choices(T: int, period: int | None) -> np.ndarray:
    """Desfases admisibles para la nula circular: [T/5, 4T/5]; si se conoce el periodo
    estacional, solo múltiplos del periodo (así la nula conserva la estacionalidad común)."""
    ks = np.arange(T // 5, 4 * T // 5 + 1)
    if period and period > 1:
        ks_p = ks[ks % period == 0]
        if len(ks_p) >= 3:
            return ks_p
    return ks


def _placebo_shift(Xc: np.ndarray, des: EdgeDesign, r_obs: float, mode: str, K: int,
                   rng: np.random.Generator, env_c, tt: np.ndarray, period: int | None = None) -> float:
    """R40a. Series: desfase circular de la fuente en C (múltiplos del periodo estacional si se
    conoce). Tabular: permutación (dentro del entorno) del residuo de la fuente sobre Z."""
    s = des.x[0]
    if mode == "tabular":
        y, x, Z, _ = des.build(Xc)
        Q = _basis(Z)
        ry, rx = _resid(y, Q), _resid(x, Q)
        nrm = math.sqrt(float(ry @ ry))
        ge = np.asarray(env_c)[tt] if env_c is not None else None
        cnt = 0
        for _ in range(K):
            if ge is None:
                px = rng.permutation(rx)
            else:
                px = rx.copy()
                for e in np.unique(ge):
                    m = ge == e
                    px[m] = rng.permutation(rx[m])
            den = nrm * math.sqrt(float(px @ px))
            cnt += abs(float(ry @ px) / den if den > 0 else 0.0) >= abs(r_obs)
        return (1 + cnt) / (K + 1)
    T = Xc.shape[0]
    ks = shift_choices(T, period)
    cycles = bool(period and period > 1 and T // period >= 5)
    if cycles:
        # Nula estacional: se permutan CICLOS completos de la fuente (bloques de longitud
        # «period», alineados en fase). Conserva la estacionalidad común y la autocorrelación
        # dentro del ciclo; con pocos múltiplos del periodo, el desfase circular daría una nula
        # demasiado gruesa (p mínimo alcanzable alto). Se recorta C a un múltiplo del periodo.
        T = (T // period) * period
        Xc = Xc[:T]
        y0, x0, Z0, _ = des.build(Xc)
        r_obs = parcorr_test(y0, x0, Z0)[0]
        n_cyc = T // period
    uses_s = any(v == s for v, _ in des.z)
    if not uses_s:
        y, _, Z, _ = des.build(Xc)
        Q = _basis(Z)
        ry = _resid(y, Q)
        nrm = math.sqrt(float(ry @ ry))
    cnt = 0
    Xs = Xc.copy()
    for _ in range(K):
        if cycles:
            order = rng.permutation(n_cyc)
            Xs[:, s] = Xc[:, s].reshape(n_cyc, period)[order].ravel()
        else:
            Xs[:, s] = np.roll(Xc[:, s], int(rng.choice(ks)))
        if uses_s:
            yk, xk, Zk, _ = des.build(Xs)
            rk = parcorr_test(yk, xk, Zk)[0]
        else:
            _, xk, _, _ = des.build(Xs)
            rx = _resid(xk, Q)
            den = nrm * math.sqrt(float(rx @ rx))
            rk = float(ry @ rx) / den if den > 0 else 0.0
        cnt += abs(rk) >= abs(r_obs)
    return (1 + cnt) / (K + 1)


def _dep_p(Xc: np.ndarray, Xd: np.ndarray, designs: list[EdgeDesign], r0: float = 0.0) -> float:
    """p de la intersección-unión unilateral (R52′ + R57); σ = signo del primer diseño en D.

    ``r0`` (8b, guardia de factores): correlación parcial que deja bajo la nula el error de
    medida del puntaje de factor. La nula pasa a ser σ·ρ ≤ max(0, σ·r0)."""
    return float(max(_dep_p_designs(Xc, Xd, designs, r0)))


def _dep_p_designs(Xc: np.ndarray, Xd: np.ndarray, designs: list[EdgeDesign],
                   r0: float = 0.0) -> list[float]:
    """p unilateral de cada diseño de la intersección-unión (IT10-1); [nan] si falta muestra."""
    y, x, Z, _ = designs[0].build(Xd)
    sigma = np.sign(_std_coef(y, x, Z)) if len(y) > Z.shape[1] + 3 else np.nan
    ps = []
    for d in designs:
        y, x, Z, _ = d.build(Xc)
        if len(y) < MIN_OBS_PER_PARAM * (Z.shape[1] + 2):
            return [float("nan")]
        r_, _, dof = parcorr_test(y, x, Z)
        ps.append(one_sided_p(r_, dof, sigma, r0))
    return ps


def _spec_name(v: int, lag: int, names: list[str], k_factors: int = 0) -> str:
    """Nombre de una columna de Z. Las de factor (índices ≥ p) se llaman ``F{m}*``: puntaje
    estimado del factor m (con F(t) sin el objetivo ni sus descendientes contemporáneos)."""
    if v < len(names):
        base = names[v]
    else:
        m = v - len(names)
        base = f"F{(m % k_factors if k_factors else m) + 1}*"
    return f"{base}(t−{lag})" if lag else base


def _axis_inputs(Xc: np.ndarray, Xd: np.ndarray, fm, names: list[str], s: int, t: int, lag: int,
                 parents: dict[int, set[Spec]], mode: str, tau_max: int) -> dict:
    """Entradas de los ejes A y C y de la sensibilidad (R54) para una arista."""
    designs = iu_designs(s, t, lag, parents, mode, tau_max)
    ps = _dep_p_designs(Xc, Xd, designs)
    # IT10-1: p del diseño 1 solo, para el subestado «designs_disagree» de la clase 5 (informativo)
    out = {"dep_p": float(max(ps)), "dep_p_factores": np.nan, "effect_factores": np.nan,
           "_fac_ok": False, "_p_d1": float(ps[0]), "_p_d1_factores": np.nan}
    final, Xf = designs[0], Xc
    if fm is not None and fm.available:
        # F(t) sin t ni sus hijos contemporáneos en D (no condicionar en el objetivo ni en sus
        # descendientes); F(t−k), k ≥ 1, con todas las cargas: t(t−k) ya está en Z.
        excl0 = factor_exclusion(t, parents)
        p0 = Xc.shape[1]
        Xc_a = np.column_stack([Xc, fm.scores(Xc, excl0), fm.scores(Xc, ())])
        Xd_a = np.column_stack([Xd, fm.scores(Xd, excl0), fm.scores(Xd, ())])
        c0 = list(range(p0, p0 + fm.k))
        cl = list(range(p0 + fm.k, p0 + 2 * fm.k))
        dsf = [with_factors(d, c0, mode, tau_max, lagged_cols=cl) for d in designs]
        # 8b: con rezago 0 y s, t cargadas, F(t) es un proxy ruidoso del latente y deja una
        # correlación parcial r0 ≠ 0 bajo la nula (confusión residual por error de medida).
        r0 = fm.proxy_residual_corr(s, t, excl0) if lag == 0 else 0.0
        out["_r0_factor"] = r0
        psf = _dep_p_designs(Xc_a, Xd_a, dsf, r0)
        out["dep_p_factores"], out["_p_d1_factores"] = float(max(psf)), float(psf[0])
        # 8b (positividad, REDISENO_SECCION8 §8.3.8): si F(t) y el resto de Z reproducen a s
        # (R² ≥ POSITIVITY_R2, p. ej. cuando la exclusión de t y sus descendientes deja F(t) casi
        # igual a s), el diseño con factores no informa: su p sería ruido numérico.
        r2 = max(_r2_x_on_z(*d.build(Xc_a)[1:3]) for d in dsf)
        out["_r2_sZF"] = r2
        if np.isfinite(r2) and r2 >= POSITIVITY_R2:
            out["dep_p_factores"] = out["_p_d1_factores"] = np.nan
            out["_fac_positivity"] = True
        if np.isfinite(out["dep_p_factores"]):
            out["_fac_ok"] = True
            final, Xf = dsf[0], Xc_a
            y, x, Z, _ = final.build(Xf)
            out["effect_factores"] = _std_coef(y, x, Z)
    y, x, Z, tt = final.build(Xf)
    out.update(_row_checks(y, x, Z, tt, mode))
    if len(y) >= MIN_OBS_PER_PARAM * (Z.shape[1] + 2):
        # R54: la referencia es una covariable OBSERVADA (no un puntaje de factor, que contiene a s)
        bench = [j for j, (v, _) in enumerate(final.z) if v not in (s, t) and v < len(names)]
        kf = fm.k if fm is not None and fm.available else 0
        bnames = [_spec_name(final.z[j][0], final.z[j][1], names, kf) for j in bench]
        out.update(_sens.edge_sensitivity(y, x, Z, bench, bnames))
    else:
        out.update(rv=np.nan, rv_a05=np.nan, bench_var="ninguna", effect_adj_k1=np.nan,
                   t_adj_k1=np.nan, robust_k1=False, k_bench=np.nan)
    return out


LM_ALPHA = 0.05     # IT10-10: rechazo de la prueba de Markov local (opción estricta)
INV_ALPHA = 0.05    # IT11-6: nivel de las pruebas de invarianza directa e inversa
CLASS1_Q_DIV = 5     # IT10-7: la clase 1 exige q_BY ≤ q_level/5 (0.01 por defecto)
Y_ALPHA_DEP = 0.01    # IT10-6: rechazos del testigo Y (Bonferroni sobre los candidatos w)
Y_P_INDEP = 0.20      # IT10-6: aceptación de independencia (estricta: p > 0.20)


def gcm_p(x: np.ndarray, y: np.ndarray, Z: np.ndarray | None = None) -> float:
    """IT10-6: GCM (Shah y Peters 2020) con OLS: T = √n·mean(r_x·r_y)/sd(r_x·r_y), p bilateral."""
    n = len(x)
    M = np.ones((n, 1)) if Z is None or not np.size(Z) else np.column_stack([np.ones(n), Z])
    rx = x - M @ np.linalg.lstsq(M, x, rcond=None)[0]
    ry = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
    R = rx * ry
    sd = float(R.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return 1.0
    return float(2 * stats.norm.sf(abs(math.sqrt(n) * float(R.mean()) / sd)))


NL_KNOTS = 5          # IT10-11: nodos (en cuantiles) de la base de B-splines por columna de Z


def nonlinear_gcm_p(x: np.ndarray, y: np.ndarray, Z: np.ndarray | None = None,
                    n_knots: int = NL_KNOTS) -> float:
    """IT10-11: GCM (Shah y Peters 2020) con regresión aditiva no lineal sobre Z.

    Cada columna de Z se expande en B-splines cúbicos (nodos en cuantiles, extrapolación
    lineal); el espacio contiene a la regresión lineal. Corrige el tamaño del GCM lineal cuando
    un confusor observado entra de forma no lineal (p. ej. Z y Z²). Sin Z, es el GCM lineal."""
    if Z is None or not np.size(Z):
        return gcm_p(x, y, None)
    from sklearn.preprocessing import SplineTransformer
    Z = np.asarray(Z, dtype=float).reshape(len(x), -1)
    cols = []
    for j in range(Z.shape[1]):
        zj = Z[:, j:j + 1]
        if np.unique(zj).size <= n_knots + 1:      # columna discreta o casi constante: lineal
            cols.append(zj)
            continue
        cols.append(SplineTransformer(n_knots=n_knots, degree=3, knots="quantile",
                                      extrapolation="linear", include_bias=False).fit_transform(zj))
    return gcm_p(x, y, np.column_stack(cols))


def adjacency_from_consensus(edges: pd.DataFrame, idx: dict[str, int]) -> dict[int, set[int]]:
    """IT10-12: esqueleto contemporáneo (rezago 0) del consenso de D, con cualquier tipo de arista."""
    adj: dict[int, set[int]] = {}
    for r in edges[edges.in_consensus].itertuples(index=False):
        if int(r.lag) != 0 or r.source == r.target:
            continue
        a, b = idx[r.source], idx[r.target]
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def collider_free_designs(designs: Sequence["EdgeDesign"], s: int, t: int,
                          adj: dict[int, set[int]]) -> list["EdgeDesign"]:
    """IT10-12: por cada diseño de la IU y cada nodo c de su Z adyacente a s y a t a la vez (posible
    colisionador o hijo mal orientado), el diseño Z∖{c}. Se quita uno a la vez: un vecino común
    también puede ser un confusor verdadero, que debe quedarse en Z."""
    common = adj.get(s, set()) & adj.get(t, set())
    out = []
    for d in designs:
        for c in d.z:
            if c[1] == 0 and c[0] in common:
                out.append(EdgeDesign(d.target, d.x, [v for v in d.z if v != c]))
    return out


def robust_z_p(Xd: np.ndarray, designs: Sequence["EdgeDesign"], nonlinear_only: bool = False) -> float:
    """IT10-11/12: máximo de los p del GCM (no lineal y, si no ``nonlinear_only``, lineal) sobre los
    diseños; NaN si no hay diseños."""
    ps = []
    for d in designs:
        y, x, Z, _ = d.build(Xd)
        ps.append(nonlinear_gcm_p(x, y, Z))
        if not nonlinear_only:
            ps.append(gcm_p(x, y, Z))
    return float(max(ps)) if ps else float("nan")


def local_markov_p(Xd: np.ndarray, des: "EdgeDesign", max_extra: int = 3) -> float:
    """IT10-10: prueba de Markov local con el pasado de la fuente (series, rezago ℓ ≥ 1).

    s(t−k), con k > ℓ el primer rezago de s que no está en Z, no es descendiente de t(t). Sin
    confusión oculta y con Z ∪ {s(t−ℓ)} ⊇ pa(t), t(t) ⟂ s(t−k) | Z ∪ {s(t−ℓ)} (Markov local).
    Un latente persistente que mueve s(t−ℓ) y t(t) deja dependencia: p bajo. Devuelve el p del GCM
    (NaN si no hay rezago libre)."""
    s, lag = des.x
    zs = set(des.z) | {des.x}
    k = next((k for k in range(lag + 1, lag + 1 + max_extra) if (s, k) not in zs), None)
    if k is None:
        return float("nan")
    y, x, Z, _ = EdgeDesign(des.target, (s, k), sorted(zs)).build(Xd)
    return float(gcm_p(x, y, Z))


class YWitness:
    """IT10-6: testigo de estructura Y (Mani, Cooper y Spirtes 2006) para s → t en D.

    Existe w ∉ {s, t} y w2 con: w ⫫̸ s, w ⫫̸ t | Z₁ (p < α_d = 0.01/|W|; IT10-6c: la dependencia
    w–t no se explica por los otros padres de t); w ⟂ t | {s} ∪ Z₁
    (p > 0.20); w ⟂ w2 (p > 0.20) y w ⫫̸ w2 | s (p < α_d): s es colisionador entre w y w2 y s
    separa a w de t. Con s ← L → t sin arista, w → s ← L → t deja w ⟂ t: no hay testigo."""

    def __init__(self, X: np.ndarray):
        self.X = np.asarray(X, dtype=float)
        p = self.X.shape[1]
        self.p = p
        self.alpha = Y_ALPHA_DEP / max(1, p - 2)
        P = np.ones((p, p))
        for i in range(p):
            for j in range(i + 1, p):
                P[i, j] = P[j, i] = gcm_p(self.X[:, i], self.X[:, j])
        self.P0 = P
        self._coll: dict[int, set[int]] = {}

    def _colliders(self, s: int) -> set[int]:
        """w con algún w2 tal que w ⟂ w2 y w ⫫̸ w2 | s (flecha hacia s)."""
        if s in self._coll:
            return self._coll[s]
        X, out = self.X, set()
        cand = [w for w in range(self.p) if w != s and self.P0[w, s] < self.alpha]
        for a in range(len(cand)):
            for b in range(a + 1, len(cand)):
                w, w2 = cand[a], cand[b]
                if self.P0[w, w2] > Y_P_INDEP and \
                        gcm_p(X[:, w], X[:, w2], X[:, [s]]) < self.alpha:
                    out.update((w, w2))
        self._coll[s] = out
        return out

    def has_witness(self, s: int, t: int, z1: Sequence[int]) -> bool:
        X = self.X
        z1 = [z for z in z1 if z not in (s, t)]
        zc = [s] + z1
        for w in sorted(self._colliders(s)):
            if w == t or w in zc:
                continue
            # IT10-6c: w ⫫̸ t | Z₁ (con Z₁ vacío, la marginal ya calculada)
            p_wt = gcm_p(X[:, w], X[:, t], X[:, z1]) if z1 else self.P0[w, t]
            if p_wt >= self.alpha:
                continue
            if gcm_p(X[:, w], X[:, t], X[:, zc]) > Y_P_INDEP:
                return True
        return False


def _r2_x_on_z(x: np.ndarray, Z: np.ndarray) -> float:
    """R² de x sobre [1, Z] (positividad de s dado Z ∪ F)."""
    if not Z.size or x.var() <= 0:
        return 0.0
    rx = _resid(x, _basis(Z))
    return float(1 - rx.var() / x.var())


def ljung_box_p(e: np.ndarray, lags: int = 10) -> float:
    """p de Ljung–Box (H0: sin autocorrelación hasta ``lags``)."""
    n = len(e)
    if n <= lags + 5:
        return float("nan")
    e = e - e.mean()
    d = float(e @ e)
    if d <= 0:
        return float("nan")
    rho = np.array([float(e[k:] @ e[:-k]) / d for k in range(1, lags + 1)])
    Q = n * (n + 2) * float(np.sum(rho ** 2 / (n - np.arange(1, lags + 1))))
    return float(stats.chi2.sf(Q, lags))


def reset_p(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> float:
    """RESET de Ramsey: F de añadir ŷ² y s² a la regresión de confirmación (§8.3.10)."""
    M = np.column_stack([np.ones(len(y)), x, Z]) if Z.size else np.column_stack([np.ones(len(y)), x])
    b, *_ = np.linalg.lstsq(M, y, rcond=None)
    yh = M @ b
    r0 = y - yh
    xs = (x - x.mean()) / (x.std() or 1.0)
    yhs = (yh - yh.mean()) / (yh.std() or 1.0)
    M1 = np.column_stack([M, yhs ** 2, xs ** 2])
    b1, *_ = np.linalg.lstsq(M1, y, rcond=None)
    r1 = y - M1 @ b1
    dof = len(y) - M1.shape[1]
    rss0, rss1 = float(r0 @ r0), float(r1 @ r1)
    if dof < 1 or rss1 <= 0:
        return float("nan")
    F = ((rss0 - rss1) / 2) / (rss1 / dof)
    return float(stats.f.sf(F, 2, dof))


HSIC_NMAX = 500


def _center_gram(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gram gaussiano (ancho = mediana de las distancias) y su versión centrada, sin H·K·H."""
    v = (v - v.mean()) / (v.std() or 1.0)
    d = (v[:, None] - v[None, :]) ** 2
    pos = d[d > 0]
    K = np.exp(-d / (np.median(pos) if pos.size else 1.0))
    Kc = K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()
    return K, Kc


def hsic_p(x: np.ndarray, y: np.ndarray, nmax: int = HSIC_NMAX) -> float:
    """HSIC de independencia con aproximación gamma (Gretton et al. 2008), kernel gaussiano.

    Con n > ``nmax`` usa una submuestra equiespaciada (determinista, sin semilla)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 10 or x.std() == 0 or y.std() == 0:
        return float("nan")
    if n > nmax:
        ix = np.linspace(0, n - 1, nmax).round().astype(int)
        x, y, n = x[ix], y[ix], nmax
    K, Kc = _center_gram(x)
    L, Lc = _center_gram(y)
    stat = float(np.sum(Kc * Lc) / n)
    mux = (K.sum() - n) / (n * (n - 1))
    muy = (L.sum() - n) / (n * (n - 1))
    mean = (1 + mux * muy - mux - muy) / n
    v = (Kc * Lc / 6) ** 2
    var = (v.sum() - np.trace(v)) / n / (n - 1)
    var = var * 72 * (n - 4) * (n - 5) / n / (n - 1) / (n - 2) / (n - 3)
    if not (mean > 0 and var > 0):
        return float("nan")
    return float(stats.gamma.sf(stat, mean ** 2 / var, scale=var * n / mean))


def _row_checks(y: np.ndarray, x: np.ndarray, Z: np.ndarray, tt: np.ndarray, mode: str) -> dict:
    """Comprobaciones de la columna ``supuestos`` sobre el diseño final en C (§8.3): Ljung–Box,
    RESET, HSIC entre s (dado Z) y el residuo de t (linealidad en el propio sentido, §8.5-3),
    R² de s sobre Z y CUSUM-κ de los residuos de t (mecanismo estable)."""
    out = {"_lb_p": np.nan, "_reset_p": np.nan, "_hsic_p": np.nan, "_r2_sZ": np.nan,
           "_mech_p": np.nan, "_mech_row": -1}
    if len(y) < MIN_OBS_PER_PARAM * (Z.shape[1] + 2):
        return out
    M = np.column_stack([np.ones(len(y)), x, Z]) if Z.size else np.column_stack([np.ones(len(y)), x])
    b, *_ = np.linalg.lstsq(M, y, rcond=None)
    e = y - M @ b
    out["_reset_p"] = reset_p(y, x, Z)
    if Z.size and x.var() > 0:
        Q = _basis(Z)
        rx = _resid(x, Q)
        out["_r2_sZ"] = float(1 - rx.var() / x.var())
    else:
        rx = x - x.mean()
        out["_r2_sZ"] = 0.0
    out["_hsic_p"] = hsic_p(rx, e)
    if mode == "timeseries":
        out["_lb_p"] = ljung_box_p(e)
        cs = _idmap.cusum_sq_kappa(e)
        if np.isfinite(cs["p"]):
            out["_mech_p"] = cs["p"]
            out["_mech_row"] = int(tt[min(max(cs["k"], 0), len(tt) - 1)])
    return out


def _dml_confirm(y: np.ndarray, x: np.ndarray, Z: np.ndarray, seed: int) -> dict:
    """R46: DoubleML PLR (LassoCV, 5 folds) en C; efecto en unidades estandarizadas."""
    import doubleml as dml
    from sklearn.linear_model import LassoCV

    ys = (y - y.mean()) / y.std()
    xs = (x - x.mean()) / x.std()
    Zs = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1) if Z.size else np.ones((len(y), 1))
    obj = dml.DoubleMLData.from_arrays(Zs, ys, xs)
    m = dml.DoubleMLPLR(obj, LassoCV(cv=3), LassoCV(cv=3), n_folds=5)
    np.random.seed(seed)
    m.fit()
    ci = m.confint(level=0.95).to_numpy()[0]
    return {"confirm_p": float(m.pval[0]), "effect_confirm": float(m.coef[0]),
            "effect_ci_low": float(ci[0]), "effect_ci_high": float(ci[1])}


SUPUESTO_B = {"tiempo": "muestreo a la escala causal", "no_gaussianidad":
              "linealidad y ruidos independientes no gaussianos", "v_estructura": "fidelidad",
              "prior": "conocimiento previo correcto",
              "invarianza": "el entorno actúa sobre la causa y no sobre el efecto por otra vía"}
SUPUESTO_C = {"descartada[factores]": "el confusor es un factor estático pervasivo (carga en ≥ 4 "
                                     "series, sin rezagos propios) y queda capturado por los "
                                     "factores; el factor no es una cadena de series observadas",
              "descartada[invarianza]": "los entornos los declara el usuario y son exógenos; el "
                                        "entorno no actúa sobre el destino ni sobre un confusor por "
                                        "otra vía (exclusión), y no hay casi-violaciones de fidelidad"}


def _text(r, mode: str) -> str:
    """R45 + R51 + R54: texto de la hipótesis en español.

    Sin base identificadora de la dirección (R51) el texto es «s — t (dirección no
    identificada)» y nunca usa la flecha; el orden source/target de esas filas es arbitrario.
    """
    lag = f"(t−{int(r['lag'])})" if mode == "timeseries" else ""
    eff = r["effect_confirm"]
    eff_s = f"{eff:+.2f}" if pd.notna(eff) else "NaN"
    basis = r.get("direction_basis", "ninguna")
    A, B, C = r.get("eje_A", ""), r.get("eje_B", "ninguna"), r.get("eje_C", "no_distinguible")
    # La clase 4 es «asociación sin dirección»: sin flecha aunque haya base (p. ej. una fila que
    # la compuerta de §8.5-1 bajó de la clase 1 por estacionariedad o ruido blanco).
    if basis == "ninguna" or (pd.notna(r.get("clase")) and int(r["clase"]) == 4):
        extra = "; o bien una causa la otra, o bien hay causa común" if r["edge_type"] == "o->" else ""
        head = (f"{r['source']}{lag} — {r['target']} (dirección no identificada{extra}): "
                f"{'asociación condicional replicada' if A == 'replicada' else 'asociación condicional'}; "
                f"correlación parcial estandarizada {eff_s} en datos no usados para descubrirla.")
    else:
        head = (f"{r['source']}{lag} → {r['target']}: +1 d.t. en {r['source']} se asocia a {eff_s} "
                f"d.t. en {r['target']} en datos no usados para descubrirla.")
    q = r.get("dep_q")
    q_s = f"q={q:.3g}" if pd.notna(q) else "q=NaN"
    sup = [SUPUESTO_B[B]] if B in SUPUESTO_B else []
    if C in SUPUESTO_C:
        sup.append(SUPUESTO_C[C])
    cls = int(r["clase"]) if pd.notna(r.get("clase")) else 5
    # TEORIA §9: «descartada» se lee como «no detectada bajo los supuestos declarados», nunca
    # como confusión descartada en sentido absoluto.
    C_txt = (C.replace("descartada[", "no detectada bajo los supuestos declarados [", 1)
             if C.startswith("descartada") else C)
    body = (f" Clase {cls} ({CLASS_LABELS[cls]}): dependencia {A} ({q_s}); dirección {B}; "
            f"confusión {C_txt}.")
    if cls == 1:
        body += f" Si se cumple: {'; '.join(sup)}."
    elif cls == 2:
        body += " El ajuste por factores pervasivos absorbe la relación: causa común no medida."
    if "alternativa=" in C:
        alt = C.split("alternativa=", 1)[1].rstrip("]").replace("+", " o ").replace("_", " ")
        body += (f" El ajuste por factores absorbe la relación, pero también lo produciría {alt}: "
                 f"causa común no medida o {alt} (no se asigna la clase 2).")
    rv = r.get("rv")
    if cls in (1, 3) and pd.notna(rv):
        body += (f" Un confusor oculto que explique ≥ {rv:.0%} de la varianza residual de "
                 f"{r['source']} y de {r['target']} anularía esta hipótesis")
        if pd.notna(r.get("effect_adj_k1")) and r.get("bench_var", "ninguna") != "ninguna":
            body += (f"; uno tan fuerte como {r['bench_var']} la dejaría en "
                     f"{r['effect_adj_k1']:+.2f} (t={r['t_adj_k1']:.2f})")
        body += "."
    adv = ["la clase no es una probabilidad de causalidad"]
    fl = str(r["flags"])
    if "no_invariante" in fl:
        adv.append("mecanismo inestable entre entornos (no implica que sea falsa)")
    if "agregacion_temporal_posible" in fl:
        adv.append("posible agregación temporal: el rezago no es fiable")
    if "retroalimentacion" in fl:
        adv.append(f"{r['target']} también predice el futuro de {r['source']} (retroalimentación o "
                   "confusor lento; informativo, no cambia la clase)")
    if "firma_simetrica" in fl:
        adv.append("firma simétrica (Granger en ambos sentidos e innovaciones correlacionadas): "
                   "baja un puesto en el orden")
    if "clase1_bloqueada[" in fl:
        why = fl.split("clase1_bloqueada[", 1)[1].split("]", 1)[0].replace(",", ", ")
        adv.append(f"los ejes daban la clase 1, pero el supuesto {why} avisa o falla y no se trianguló "
                   "con otra fuente: baja de clase")
    if "sin_solapamiento_factores" in fl:
        adv.append(f"{r['source']} queda casi determinada por los factores y el resto de Z: el ajuste "
                   "por factores no se pudo evaluar (confusión no distinguible)")
    if "posible_confusor_local" in fl:
        adv.append("el diagnóstico local de LPCMCI no descarta un confusor (informativo, no resta "
                   "nivel; con muchas series no discrimina)")
    if "desacuerdo_mitades" in fl:
        adv.append("las dos mitades de D discrepan (posible cambio de régimen o poca potencia; "
                   "informativo, no resta nivel)")
    return f"{head}{body} Advertencias: {'; '.join(adv)}."


def by_qvalues(p: np.ndarray) -> np.ndarray:
    """R38: q-valores de Benjamini–Yekutieli sobre TODAS las aristas candidatas (NaN se respeta)."""
    from statsmodels.stats.multitest import multipletests

    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_by")[1]
    return q


def replicated_mask(q: np.ndarray, sign_agree: np.ndarray, insufficient: np.ndarray,
                    q_level: float) -> np.ndarray:
    """Replicada ⇔ q_BY ≤ q_level ∧ mismo signo ∧ sin confirmación insuficiente."""
    q = np.asarray(q, dtype=float)
    return (~np.isnan(q)) & (np.nan_to_num(q, nan=2.0) <= q_level) & \
        np.asarray(sign_agree, dtype=bool) & ~np.asarray(insufficient, dtype=bool)


def _deprecated_ladder(H: pd.DataFrame, q_level: float, mode: str) -> pd.DataFrame:
    """Escalera 0–4 de hyp-1.0, CONGELADA (columna deprecada; se retira en el próximo ciclo).

    Usa ``confirm_p`` bilateral del diseño de R37 (sin intersección-unión ni factores) y el
    adelanto como puerta del nivel 3, exactamente como en hyp-1.0. No interviene en la clase.
    """
    H["confirm_q"] = by_qvalues(H.confirm_p.to_numpy())
    rep = replicated_mask(H.confirm_q.to_numpy(), H.confirm_sign_agree.to_numpy(),
                          H["_insufficient"].to_numpy(), q_level)
    levels, labels, reasons = [], [], []
    for r, replicated in zip(H.to_dict("records"), rep):
        shift_ok = bool(pd.notna(r["placebo_shift_p"]) and r["placebo_shift_p"] <= 0.05)
        why = ["estable"]
        why.append(f"replicada(q={r['confirm_q']:.3g})" if replicated else
                   f"no_replicada(q={r['confirm_q']:.3g},signo={'ok' if r['confirm_sign_agree'] else 'distinto'})")
        why.append(f"placebo_desfase(p={r['placebo_shift_p']:.3g})" if shift_ok else
                   f"placebo_desfase_falla(p={r['placebo_shift_p']:.3g})")
        if mode == "timeseries":
            why.append("adelanto_falla" if r["placebo_lead_fail"] else "adelanto_ok")
        why.append(f"invarianza:{r['invariance_status']}")
        flags = [f for f in str(r["flags"]).split(";") if f]
        lvl, txt = evidence_level(stable=True, replicated=replicated, shift_ok=shift_ok,
                                  lead_fail=r["placebo_lead_fail"],
                                  invariance_status=r["invariance_status"],
                                  icp_parent=r["icp_parent"], flags=flags, reasons=why)
        levels.append(lvl); labels.append(LEVEL_LABELS[lvl]); reasons.append(txt)
    H["evidence_level"] = levels
    H["evidence_label"] = labels
    H["evidence_reasons"] = reasons
    return H


def axis_A_two_designs(p_sin: np.ndarray, p_con: np.ndarray) -> np.ndarray:
    """M1 (decisión del gerente, pendiente del teórico): con F1, p_A = min(1, m·min(p_sin,
    p_con)), con m = número de diseños con p finito (Bonferroni entre el diseño sin factores y
    el diseño con factores). Sin p con factores, p_A = p_sin."""
    a = np.asarray(p_sin, dtype=float)
    b = np.asarray(p_con, dtype=float)
    m = np.isfinite(a).astype(int) + np.isfinite(b).astype(int)
    lo = np.fmin(a, b)
    return np.where(m > 0, np.minimum(1.0, np.maximum(m, 1) * lo), np.nan)



def _flag(H: pd.DataFrame, i: int, tag: str) -> None:
    fl = str(H["flags"].iloc[i] or "")
    fl = "" if fl == "nan" else fl
    H.iat[i, H.columns.get_loc("flags")] = f"{fl};{tag}" if fl else tag


def _invariance_route(H: pd.DataFrame, C: list, A: list, artefact, pA: np.ndarray,
                      q_level: float) -> list:
    """IT11-6: segunda vía al eje C = «descartada[invarianza]» (Peters et al. 2016; Ghassami et
    al. 2017). Solo con entornos del usuario y solo sobre filas replicadas que quedarían
    «no_distinguible» (o «no_distinguible[sin_testigo_y]»). Exige: entorno informativo sobre s
    al umbral BY de la fila; invarianza directa no rechazada (p > INV_ALPHA); invarianza inversa
    rechazada (p ≤ INV_ALPHA: prueba positiva de potencia y dirección); ICP no contradice; eje B
    con base; y las salvaguardas de IT10-10/11/12."""
    if "_env_user" not in H or not H["_env_user"].fillna(False).astype(bool).any():
        return C
    rep = np.array([a == "replicada" for a in A])
    famA = np.array([not a for a in artefact]) & np.isfinite(pA)
    nA = int(famA.sum())
    if not rep.any() or nA == 0:
        return C
    cut = q_level * int(rep.sum()) / (nA * float(np.sum(1.0 / np.arange(1, nA + 1))))
    col = lambda k: H[k].to_numpy(dtype=float) if k in H else np.full(len(H), np.nan)
    inf_p, inv_p, rev_p = col("env_informative_p"), col("invariance_p"), col("_inv_rev_p")
    lm, nl, rp = col("_lm_p"), col("_nl_p"), col("_red_p")
    user = H["_env_user"].fillna(False).astype(bool).to_numpy()
    for i in np.flatnonzero(rep & user):
        if C[i] not in ("no_distinguible", "no_distinguible[sin_testigo_y]"):
            continue
        icp = H["icp_parent"].iloc[i] if "icp_parent" in H else np.nan
        ok = (np.isfinite(inf_p[i]) and inf_p[i] <= cut
              and np.isfinite(inv_p[i]) and inv_p[i] > INV_ALPHA
              and np.isfinite(rev_p[i]) and rev_p[i] <= INV_ALPHA
              and not (isinstance(icp, (bool, np.bool_)) and not icp))
        if not ok:
            continue
        if np.isfinite(lm[i]) and lm[i] < LM_ALPHA:
            _flag(H, i, "invarianza_markov_local_rechazado")
            continue
        if np.isfinite(nl[i]) and nl[i] > cut:
            _flag(H, i, "invarianza_no_lineal_no_rechaza")
            continue
        if np.isfinite(rp[i]) and rp[i] > cut:
            _flag(H, i, "invarianza_z_sin_colisionadores_no_rechaza")
            continue
        C[i] = "descartada[invarianza]"
        _flag(H, i, "confusion_descartada_por_invarianza")
        # IT11-6b (condición 5′): sin otra base, la asimetría directa invariante / inversa no
        # invariante orienta s → t (Ghassami et al. 2017).
        if str(H["eje_B"].iloc[i]) in ("ninguna", "", "nan"):
            H.iat[i, H.columns.get_loc("eje_B")] = "invarianza"
            H.iat[i, H.columns.get_loc("direction_basis")] = "invarianza"
    return C

def _axes(H: pd.DataFrame, q_level: float, fm) -> pd.DataFrame:
    """Ejes A/B/C y clase (R52′). Eje C en esta vuelta: solo la fuente P0 (F1, factores).

    Sin F1, el eje A es BY sobre ``dep_p``. Con F1 (M1), BY sobre p_A = min(1, 2·min(p_sin,
    p_con)); el diseño d «rechaza» si min(1, 2·p_d) no supera el umbral de BY. Entre las
    replicadas: rechazan ambos diseños ⇒ ``descartada[factores]``; solo el diseño con factores
    ⇒ ``no_distinguible[solo_con_factores]`` (8b); solo el diseño sin factores ⇒
    ``indicada[factores]``.
    """
    artefact = []
    for f in H["flags"].astype(str):
        fl = set(f.split(";"))
        artefact.append("+".join(v for k, v in ARTEFACT_FLAGS.items() if k in fl))
    p_sin = H["dep_p"].to_numpy(dtype=float)
    fac = fm is not None and fm.available
    if fac:
        ok = H["_fac_ok"].to_numpy(dtype=bool) if "_fac_ok" in H else np.zeros(len(H), bool)
        p_con = np.where(ok, H["dep_p_factores"].to_numpy(dtype=float), np.nan)
        pA = axis_A_two_designs(p_sin, p_con)
    else:
        ok = np.zeros(len(H), bool)
        p_con = np.full(len(H), np.nan)
        pA = p_sin
    A, q = axis_A(pA, artefact, q_level)
    H["eje_A"], H["dep_q"], H["dep_p_A"] = A, q, pA
    # IT10-1 (informativo, no cambia ejes ni clases): ¿replicaría con solo el diseño 1 de la
    # intersección-unión, con el mismo BY? Si sí y la IU no, los diseños discrepan.
    if "_p_d1" in H:
        p1 = H["_p_d1"].to_numpy(dtype=float)
        if fac:
            p1c = np.where(ok, H["_p_d1_factores"].to_numpy(dtype=float), np.nan)
            pA1 = axis_A_two_designs(p1, p1c)
        else:
            pA1 = p1
        A1, _ = axis_A(pA1, artefact, q_level)
        H["_iu_disagree"] = [a == "no_replicada" and a1 == "replicada" for a, a1 in zip(A, A1)]
    H["eje_B"] = [axis_B(b) for b in H["direction_basis"]]
    C = ["no_distinguible"] * len(H)
    H["dep_q_factores"] = np.nan
    if fac:
        fam = np.array([not a for a in artefact]) & np.isfinite(p_con)
        qf = np.full(len(H), np.nan)
        if fam.any():
            qf[fam] = by_qvalues(p_con[fam])
        H["dep_q_factores"] = qf   # informativo: BY del diseño con factores solo
        rep = np.array([a == "replicada" for a in A])
        # umbral de BY (step-up): q·R/(m·c_m), R = rechazos, m = familia del eje A
        famA = np.array([not a for a in artefact]) & np.isfinite(pA)
        nA = int(famA.sum())
        cut = (q_level * int(rep.sum()) / (nA * float(np.sum(1.0 / np.arange(1, nA + 1))))
               if rep.any() else -np.inf)
        m = np.isfinite(p_sin).astype(int) + np.isfinite(p_con).astype(int)
        for i in np.flatnonzero(rep & ok):
            rej_con = min(1.0, m[i] * p_con[i]) <= cut
            rej_sin = min(1.0, m[i] * p_sin[i]) <= cut
            if not rej_con:
                C[i] = "indicada[factores]"
            elif rej_sin:
                C[i] = "descartada[factores]"
                # IT10-6: sin testigo Y, un confusor local no pervasivo no queda excluido.
                yw = H["_y_witness"].iloc[i] if "_y_witness" in H else np.nan
                if isinstance(yw, (bool, np.bool_)) and not yw:
                    C[i] = "no_distinguible[sin_testigo_y]"
                    fl = str(H["flags"].iloc[i] or "")
                    fl = "" if fl == "nan" else fl
                    H.iat[i, H.columns.get_loc("flags")] = f"{fl};sin_testigo_y" if fl else "sin_testigo_y"
                # IT10-10: en series con rezago ≥ 1, el pasado de la fuente predice t dado Z ∪ {s}:
                # Markov local violado (confusor persistente o padre omitido).
                lm = H["_lm_p"].iloc[i] if "_lm_p" in H else np.nan
                if C[i] == "descartada[factores]" and np.isfinite(lm) and lm < LM_ALPHA:
                    C[i] = "no_distinguible[markov_local]"
                    fl = str(H["flags"].iloc[i] or "")
                    fl = "" if fl == "nan" else fl
                    tag = "markov_local_rechazado"
                    H.iat[i, H.columns.get_loc("flags")] = f"{fl};{tag}" if fl else tag
                # IT10-11 (intersección-unión): también debe rechazar con el ajuste no lineal
                # por Z, al mismo umbral BY de la fila.
                nl = H["_nl_p"].iloc[i] if "_nl_p" in H else np.nan
                if C[i] == "descartada[factores]" and np.isfinite(nl) and min(1.0, m[i] * nl) > cut:
                    C[i] = "no_distinguible[no_lineal]"
                    fl = str(H["flags"].iloc[i] or "")
                    fl = "" if fl == "nan" else fl
                    tag = "ajuste_no_lineal_no_rechaza"
                    H.iat[i, H.columns.get_loc("flags")] = f"{fl};{tag}" if fl else tag
                # IT10-12: también debe rechazar sin los posibles colisionadores en Z (tabular).
                rp = H["_red_p"].iloc[i] if "_red_p" in H else np.nan
                if C[i] == "descartada[factores]" and np.isfinite(rp) and min(1.0, m[i] * rp) > cut:
                    C[i] = "no_distinguible[z_sin_colisionadores]"
                    fl = str(H["flags"].iloc[i] or "")
                    fl = "" if fl == "nan" else fl
                    tag = "z_sin_colisionadores_no_rechaza"
                    H.iat[i, H.columns.get_loc("flags")] = f"{fl};{tag}" if fl else tag
            else:
                # 8b (guardia de factores): la dependencia solo aparece al condicionar en un
                # puntaje estimado (posible colisionador o error de medida): no descarta nada.
                C[i] = "no_distinguible[solo_con_factores]"
    C = _invariance_route(H, C, A, artefact, pA, q_level)
    for i, c in enumerate(C):
        if c.startswith("indicada"):
            alt = class2_alternatives(H.iloc[i])
            if alt:
                C[i] = c[:-1] + f";alternativa={'+'.join(alt)}]"
    H["eje_C"] = C
    H["clase"] = [edge_class(a, b, c) for a, b, c in zip(H.eje_A, H.eje_B, H.eje_C)]
    # IT10-7: la clase 1 exige q_BY ≤ q_level/CLASS1_Q_DIV (FDR propia de la clase 1 ≤ q/5).
    weak = (H["clase"].to_numpy() == 1) & ~(H["dep_q"].to_numpy(dtype=float) <= q_level / CLASS1_Q_DIV)
    for i in np.flatnonzero(weak):
        H.iat[i, H.columns.get_loc("clase")] = 3
        fl = str(H["flags"].iloc[i] or "")
        fl = "" if fl == "nan" else fl
        tag = "evidencia_clase1_insuficiente"
        H.iat[i, H.columns.get_loc("flags")] = f"{fl};{tag}" if fl else tag
    H["clase_label"] = [CLASS_LABELS[c] for c in H.clase]
    return H


ALT_ALPHA = 0.05
POWER_MIN = 0.80          # TEORIA §9 / N46: por debajo, la clase 5 es «insufficient_power»
POWER_Z_ALPHA = 1.6448536  # prueba unilateral a 0.05
POWER_Z_SHRINK = 1.2815516  # IT9-10: z₀.₉₀, límite inferior unilateral al 80 % del efecto en D


def class5_substate(r) -> str:
    """TEORIA §9: subestado de una fila de la clase 5 ('' en las demás). Orden (el primero que se
    cumple): artifact_suspected (eje A = artefacto); not_evaluable (sin p finito o sin datos para
    calcular la potencia); invalid_test (series: Ljung–Box de residuos p < 0.01, la prueba no es
    válida); insufficient_power (potencia < 0.80 para el límite inferior al 80 % del efecto
    estandarizado visto en D, con el error estándar de C; IT9-10); not_replicated (potencia suficiente y aun así no se replica). Nunca se
    afirma «no replicada» sin haber podido calcular la potencia."""
    if pd.isna(r.get("clase")) or int(r["clase"]) != 5:
        return ""
    if str(r.get("eje_A", "")).startswith("artefacto"):
        return "artifact_suspected"
    p = r.get("dep_p_A", r.get("dep_p", np.nan))
    if not (pd.notna(p) and np.isfinite(float(p))):
        return "not_evaluable"
    lb = r.get("_lb_p", np.nan)
    if pd.notna(lb) and float(lb) < 0.01:
        return "invalid_test"
    if str(r.get("invariance_status", "")) == "no_invariante":
        return "unstable_mechanism"  # IT10-1: el mecanismo cambia entre entornos o épocas
    if bool(r.get("_iu_disagree", False)):
        return "designs_disagree"    # IT10-1: replica con Z₁ = pa_D(t)∖{s}, no con la IU
    sD, se = r.get("strength_D", np.nan), r.get("_se_std", np.nan)
    if not (pd.notna(sD) and pd.notna(se) and float(se) > 0):
        return "not_evaluable"
    # IT9-10: efecto conservador. |β_D| sale de una arista elegida por ser fuerte en D (maldición
    # del ganador); se usa su límite inferior unilateral al 80 % (|β_D| − z₀.₉₀·se, con
    # se_D ≈ se_C porque D y C son mitades iguales con el mismo diseño). Así «not_replicated»
    # exige potencia suficiente aun con el efecto pesimista.
    eff = max(0.0, abs(float(sD)) - POWER_Z_SHRINK * float(se))
    power = float(stats.norm.cdf(eff / float(se) - POWER_Z_ALPHA))
    return "insufficient_power" if power < POWER_MIN else "not_replicated"
# §8.5-1: un aviso o una falla en estos supuestos amenaza la dependencia misma (tamaño de la
# prueba del eje A o dependencia falsa), no solo la dirección ⇒ la fila baja a la clase 4.
GATE_TO_4 = ("ruido_blanco", "estacionariedad", "sin_seleccion")


def class2_alternatives(r) -> list[str]:
    """§8.5-3: imitadores de la señal ``indicada`` que el pipeline puede comprobar. No linealidad
    (RESET o HSIC en el propio sentido, p < 0.05) y cambio del mecanismo de t (CUSUM-κ de los
    residuos de t dado s, p < 0.05)."""
    def low(k):
        v = r.get(k, np.nan)
        return pd.notna(v) and float(v) < ALT_ALPHA
    alt = []
    if low("_reset_p") or low("_hsic_p"):
        alt.append("no_linealidad")
    if low("_mech_p"):
        alt.append("cambio_mecanismo_t")
    return alt


def class1_gate(sup: str) -> tuple[int, list[str]]:
    """§8.5-1: la clase 1 exige que ningún supuesto verificable de la fila esté en ``falla`` ni en
    ``aviso``. Devuelve (clase final, supuestos que la bloquean).

    La triangulación con otra fuente independiente (F1–F5) que §8.5-1 admite como excepción para
    los ``aviso`` no está implementada: ningún aviso se exime (opción más estricta).
    ``hub_observado`` no bloquea: es una advertencia de interpretación y la guardia de hub (d2)
    ya entra en el token ``sin_confusor_dado``."""
    bad = []
    for tok in str(sup or "").split(";"):
        name, _, state = tok.strip().partition("=")
        if name == "hub_observado":
            continue
        if "aviso(" in state or "falla(" in state or ":aviso" in state or ":falla" in state:
            bad.append(name)
    if not bad:
        return 1, []
    return (4 if any(b in GATE_TO_4 for b in bad) else 3), bad


def _gate_class1(H: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """Aplica ``class1_gate`` a cada fila de la clase 1 con sus supuestos de la clase 1."""
    for i in np.flatnonzero(H["clase"].to_numpy() == 1):
        r = H.iloc[i].to_dict()
        new, bad = class1_gate(_plan.row_assumptions(r, ctx))
        if new != 1:
            H.iat[i, H.columns.get_loc("clase")] = new
            fl = str(r.get("flags", "") or "")
            tag = f"clase1_bloqueada[{','.join(bad)}]"
            H.iat[i, H.columns.get_loc("flags")] = f"{fl};{tag}" if fl and fl != "nan" else tag
    H["clase_label"] = [CLASS_LABELS[int(c)] for c in H.clase]
    return H


def _rank(H: pd.DataFrame) -> pd.DataFrame:
    """§4: clase primero; dentro de 1 y 3, |efecto ajustado por el confusor de referencia|;
    la firma simétrica (§4.2c) baja un puesto dentro de la clase."""
    adj = H.effect_adj_k1.abs().where(H.clase.isin([1, 3])).fillna(-1.0)
    H = H.assign(_adj=adj, _abs=H.effect_confirm.abs().fillna(-1)).sort_values(
        ["clase", "_adj", "adjacency_freq", "_abs", "source", "target", "lag"],
        ascending=[True, False, False, False, True, True, True], kind="mergesort").reset_index(drop=True)
    order = list(range(len(H)))
    sym = H["flags"].astype(str).str.contains("firma_simetrica").to_numpy()
    cl = H["clase"].to_numpy()
    i = 0
    while i < len(order) - 1:
        a, b = order[i], order[i + 1]
        if sym[a] and not sym[b] and cl[a] == cl[b]:
            order[i], order[i + 1] = b, a
            i += 2
        else:
            i += 1
    return H.iloc[order].reset_index(drop=True)


def _finalize(H: pd.DataFrame, q_level: float, mode: str, res, fm=None,
              ctx: dict | None = None) -> tuple[pd.DataFrame, list[list[dict]]]:
    """Ladder deprecada, ejes y clases, orden (§4), texto, ``supuestos`` y plan (R64′, R67).
    Devuelve (tabla, acciones del plan por fila, en el orden de la tabla)."""
    H = _deprecated_ladder(H, q_level, mode)
    H = _axes(H, q_level, fm)
    if ctx is None:
        ctx = _plan.context(mode=mode, fm=fm, footprints=[], breaks={}, unit="observaciones",
                            tier0=[], f4=False, zero_frac={}, unit_root=[], transform="none",
                            c_date=str)
    H = _gate_class1(H, ctx)
    H = _rank(H)
    H["rank_evidence"] = np.arange(1, len(H) + 1)
    H["rank_novelty"] = H["novelty"].rank(ascending=False, method="min") if H["novelty"].notna().any() \
        else np.nan
    H["hypothesis_text"] = [_text(r, mode) for r in H.to_dict("records")]
    H["ejes"] = [f"A={a};B={b};C={c}" for a, b, c in zip(H.eje_A, H.eje_B, H.eje_C)]
    plans: list[list[dict]] = []
    _plan.attach_factor_edges(H, ctx["footprints"], mode)
    recs = H.to_dict("records")
    H["supuestos"] = [_plan.row_assumptions(r, ctx) for r in recs]
    split = [_plan.split_assumptions(s) for s in H["supuestos"]]
    H["supuestos_requeridos"] = [a for a, _ in split]
    H["diagnosticos_fallidos"] = [b for _, b in split]
    H["subestado_clase5"] = [class5_substate(r) for r in recs]
    txts = []
    for r in recs:
        t_, a_ = _plan.row_plan(r, ctx)
        txts.append(t_)
        plans.append(a_)
    H["plan_medicion"] = txts
    for c in HYP_COLUMNS:
        if c not in H.columns:
            H[c] = np.nan
    return H[HYP_COLUMNS], plans

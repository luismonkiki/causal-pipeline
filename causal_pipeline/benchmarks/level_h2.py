"""
Nivel H2 del banco: validación de las clases 1–5 (REDISENO_PIPELINE §6).

Casos P0 (evaluables con la vuelta P0 del rediseño): HF1, HF2, HF3, HN2, HR1 y H10′ (H10p).
Casos que dependen de requisitos P1 (HN1: R68; HB1 y HB2: R69; HP1: R70; HA1: R71) quedan
registrados en SKIP, no P0, con la razón.

**H10′** (regla decidida por Luis): agrupa las aristas de los casos H2 y de H1–H9 (si el
nivel H no corrió en el mismo proceso, H10′ corre H1–H9 para obtenerlas). Si la clase 1 tiene
menos de ``H10P_MIN_CLASS1`` relaciones en total, H10′ es **NO EVALUABLE** y bloquea
``--strict`` (nunca un NaN que pasa). Con ≥ 5: precisión de la clase 1 ≥ 0.90 y la clase 1
no contiene más del 10 % de las espurias por latente.

Configuración: ``latent_check=False`` y ``split_halves=False`` en todos los casos H2, porque
solo alimentan columnas informativas o la escalera deprecada, no los ejes ni la clase (ver
DESVIACIONES, «Iteración 8b»).
"""
from __future__ import annotations

import logging
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Callable

import numpy as np
import pandas as pd

from .. import generate_hypotheses
from . import hgen, level_h
from .level_a import CaseResult

logger = logging.getLogger("causal_pipeline.benchmarks")

N_BOOT_H2 = 20
N_BOOT_H2_LARGE = 5           # p ≥ 30 (presupuesto de ~25 min con 2 núcleos; ver DESVIACIONES)
# IT9-0: por defecto, 3/4 de los núcleos lógicos (cada corrida usa casi siempre un solo hilo).
# El número de procesos no cambia los resultados (verificado con 2 y 6 en la 8b).
WORKERS = int(os.environ.get("CAUSAL_H2_WORKERS", str(max(2, (3 * (os.cpu_count() or 4)) // 4))))
H10P_MIN_CLASS1 = 5
EDGES2: list[dict] = []       # registros por arista de los casos H2 (clase, correcta, latente)
FAST = dict(latent_check=False, split_halves=False)


def _cr(case, metric, value, thr, comp, seeds, **kw) -> CaseResult:
    ops = {">=": np.greater_equal, "<=": np.less_equal, "==": np.equal, ">": np.greater}
    passed = bool(ops[comp](value, thr)) if np.isfinite(value) else False
    return CaseResult("H2", case, metric, float(value), float(thr), comp, passed, seeds, **kw)


def _gh(df, large=False, **kw):
    kw.setdefault("budget", level_h.bench_budget())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate_hypotheses(df, **{"n_bootstrap": N_BOOT_H2_LARGE if large else N_BOOT_H2,
                                          **FAST, **kw})


def _job(spec):
    """Una corrida (en un proceso aparte): genera los datos y devuelve (h, factores_comunes)."""
    kind, s, kw = spec
    kw = dict(kw)
    large = kw.pop("large", True)
    if kind == "HF3":
        df = hgen.var_hidden(level_h.sd(s), noise="gauss")[0]
    elif kind == "HN2p":
        df = hgen.gauss_pair(level_h.sd(s), kw.pop("pair_kind"))[0]
    elif kind == "HF1":
        df = hgen.factor_var(level_h.sd(s), k=10)[0]
    elif kind == "HF2":
        df = hgen.hub_var(level_h.sd(s), lag=kw.pop("hub_lag"))[0]
    elif kind == "HH1":
        df = hgen.hetero_common(level_h.sd(s))[0]
    elif kind == "HH2":
        df = hgen.nonlin_common(level_h.sd(s))[0]
    elif kind == "HE1":
        df, _, _, env, _ = hgen.env_tabular(level_h.sd(s))
        kw["environments"] = env
    elif kind == "HN2":
        df = hgen.gen_tabular(1000, 30, "gauss", 0.0, 0.15, 30_000 + level_h.sd(s))[0]
    elif kind == "HR1":
        df = hgen.realistic32(level_h.sd(s))
        if "budget_ratio" in kw:
            kw["budget"] = level_h.bench_budget(max_lag_param_ratio=kw.pop("budget_ratio"))
        kw["domains"] = hgen.REAL32_DOMAINS
    else:
        raise ValueError(kind)
    r = _gh(df, large=large, **kw)
    return r.hypotheses, r.factores_comunes()


# IT9-7: caché de corridas ya hechas (las llena ``prefetch``). Cada corrida es independiente y
# determinista, así que tomarla del caché da el mismo resultado que correrla en el caso.
_JOB_CACHE: dict[str, tuple] = {}
_SRC_CACHE: dict[str, tuple] = {}


def _key(spec) -> str:
    kind, s, kw = spec
    return repr((kind, s, sorted(kw.items())))


def reset_cache() -> None:
    _JOB_CACHE.clear()
    _SRC_CACHE.clear()


def _pmap(specs):
    """Corre las corridas que no están en el caché en ``WORKERS`` procesos (``spawn``); con 1,
    en serie. Devuelve los resultados en el orden de ``specs``."""
    miss = [sp for sp in specs if _key(sp) not in _JOB_CACHE]
    if WORKERS <= 1 or len(miss) <= 1:
        outs = [_job(sp) for sp in miss]
    else:
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context("spawn")) as ex:
            outs = list(ex.map(_job, miss))
    fresh = {_key(sp): o for sp, o in zip(miss, outs)}
    return [fresh[_key(sp)] if _key(sp) in fresh else _JOB_CACHE[_key(sp)] for sp in specs]


def _rec(case, h: pd.DataFrame, correct, latent, exists):
    """Como ``level_h._record``: correcta = existe y con la dirección (y rezago) correctos;
    ``exists`` (solo informativo) ignora la dirección; una espuria por latente nunca es un par
    conectado en la verdad."""
    for r, c, lt, ex in zip(h.to_dict("records"), correct, latent, exists):
        ex = bool(ex) or bool(c)
        EDGES2.append({"case": case, "clase": int(r["clase"]), "correct": bool(c), "exists": ex,
                       "latent": bool(lt) and not ex, "source": r["source"], "target": r["target"],
                       "lag": int(r["lag"]),
                       "subestado_clase5": str(r.get("subestado_clase5", "") or "")})


def _specs_HF1(n):
    return [("HF1", s, dict(mode="timeseries", seed=level_h.sd(s))) for s in range(n)]


def _specs_HF2(n, lag=1):
    return [("HF2", s, dict(mode="timeseries", seed=level_h.sd(s), hub_lag=lag)) for s in range(n)]


def _specs_HF3(n):
    return [("HF3", s, dict(mode="timeseries", seed=level_h.sd(s), large=False)) for s in range(n)]


def _specs_HN2(n):
    specs = [("HN2", s, dict(mode="tabular", seed=level_h.sd(s))) for s in range(n)]
    return specs + [("HN2p", s, dict(mode="tabular", seed=level_h.sd(s), large=False, pair_kind=k))
                    for s in range(n) for k in HN2_PAIR_KINDS]


def _specs_HR1(n):
    return [("HR1", s, dict(seed=0, **kw)) for s in range(n) for kw in HR1_CONFIGS.values()]


def _specs_HH(kind):
    return lambda n: [(kind, s, dict(mode="tabular", seed=level_h.sd(s), large=False)) for s in range(n)]


HN2_PAIR_KINDS = ("causa", "confusor", "causa_confusor")
SPEC_BUILDERS: dict[str, Callable] = {"HF1": _specs_HF1, "HF2": _specs_HF2, "HF3": _specs_HF3,
                                      "HN2": _specs_HN2, "HR1": _specs_HR1,
                                      "HH1": _specs_HH("HH1"), "HH2": _specs_HH("HH2"),
                                      "HE1": _specs_HH("HE1")}


def _task(t):
    kind, arg = t
    return _source_job(arg) if kind == "src" else _job(arg)


def prefetch(case_seeds: dict[str, int], sources=()) -> None:
    """IT9-7: corre de una vez, en una sola cola de ``WORKERS`` procesos, todas las corridas de
    los casos H2 pedidos y los casos de origen de H que H10′ necesitará. Los casos después solo
    leen el caché. No cambia los resultados (cada corrida es independiente y determinista); con
    ``WORKERS`` ≤ 1 no hace nada."""
    if WORKERS <= 1:
        return
    tasks = [("src", k) for k in sources if k not in _SRC_CACHE]
    tasks += [("job", sp) for k, n in case_seeds.items() if k in SPEC_BUILDERS
              for sp in SPEC_BUILDERS[k](n) if _key(sp) not in _JOB_CACHE]
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context("spawn")) as ex:
        for t, out in zip(tasks, ex.map(_task, tasks)):
            if t[0] == "src":
                _SRC_CACHE[t[1]] = out
            else:
                _JOB_CACHE[_key(t[1])] = out


def _frac(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.mean()) if len(x) else float("nan")


# ── HF1: factor pervasivo ───────────────────────────────

def case_HF1(n_seeds=5):
    spur, true_ok, fac_ok, n_true = [], 0, 0, 0
    outs = _pmap(_specs_HF1(n_seeds))
    for s, (h, ft) in enumerate(outs):
        _, links, loaded = hgen.factor_var(level_h.sd(s), k=10)
        names = [f"X{i}" for i in range(30)]
        ix = {n: i for i, n in enumerate(names)}
        lo = set(loaded)
        truth = {(i, j, l) for (i, j, l) in links if i != j}
        corr = [(ix[a], ix[b], int(l)) in truth for a, b, l in zip(h.source, h.target, h.lag)]
        lat = [(ix[a] in lo and ix[b] in lo and not c) for a, b, c in zip(h.source, h.target, corr)]
        _rec("HF1", h, corr, lat, level_h.adjacent(h, truth, names))
        spur += list(h.clase[np.asarray(lat, bool)].isin([1, 3])) if len(h) else []
        for (i, j, l) in truth:
            n_true += 1
            m = h[(h.source == names[i]) & (h.target == names[j]) & (h.lag == l)]
            true_ok += bool(len(m) and m.clase.isin([1, 3]).any())
        best = max((len(set(str(x).split(";")) & {names[i] for i in loaded})
                    for x in ft.series_cargadas), default=0)
        fac_ok += best >= 8
    note = f"espurias entre cargadas candidatas={len(spur)}; verdaderas={n_true}"
    return [_cr("HF1", "spurious_loaded_frac_class13", _frac(spur), 0.20, "<=", n_seeds, notes=note),
            _cr("HF1", "true_frac_class13", true_ok / max(n_true, 1), 0.90, ">=", n_seeds, notes=note),
            _cr("HF1", "seeds_factor_with_ge8_of_10_loaded", fac_ok, n_seeds, ">=", n_seeds)]


# ── HF2: hub observado ──────────────────────────────────

def case_HF2(n_seeds=5, lag=1):
    ok, tot, zero_fac = 0, 0, 0
    outs = _pmap(_specs_HF2(n_seeds, lag))
    for s, (h, ft) in enumerate(outs):
        _, links = hgen.hub_var(level_h.sd(s), lag=lag)
        names = [f"X{i}" for i in range(30)]
        ix = {n: i for i, n in enumerate(names)}
        truth = {(i, j, l) for (i, j, l) in links if i != j}
        corr = [(ix[a], ix[b], int(l)) in truth for a, b, l in zip(h.source, h.target, h.lag)]
        _rec("HF2", h, corr, [False] * len(h), level_h.adjacent(h, truth, names))
        for (i, j, l) in truth:
            tot += 1
            m = h[(h.source == names[i]) & (h.target == names[j]) & (h.lag == l)]
            ok += bool(len(m) and m.clase.isin([1, 3]).any())
        zero_fac += len(ft) == 0
    return [_cr("HF2", "hub_edges_frac_class13", ok / max(tot, 1), 0.90, ">=", n_seeds,
                notes=f"hub X0 → X1..X9 con rezago {lag}; aristas={tot}"),
            _cr("HF2", "seeds_zero_factors", zero_fac, int(np.ceil(0.8 * n_seeds)), ">=", n_seeds)]


# ── HF3: latente no pervasivo (k = 2), gaussiano ────────

def case_HF3(n_seeds=5):
    cls1, plan_ok, found = [], 0, 0
    outs = _pmap(_specs_HF3(n_seeds))
    for s in range(n_seeds):
        df, links, (a, b) = hgen.var_hidden(level_h.sd(s), noise="gauss")
        h = outs[s][0]
        names = list(df.columns)
        ix = {n: i for i, n in enumerate(names)}
        corr = [(ix[x], ix[y], int(l)) in links for x, y, l in zip(h.source, h.target, h.lag)]
        lat = [frozenset((ix[x], ix[y])) == frozenset((a, b)) and not c
               for x, y, c in zip(h.source, h.target, corr)]
        _rec("HF3", h, corr, lat, level_h.adjacent(h, links, names))
        sp = h[np.asarray(lat, bool)] if len(h) else h
        cls1 += list(sp.clase == 1)
        # 8b (teórico): la «espuria» no tiene rezago verdadero (L es AR): cuenta el par latente
        # con cualquier rezago y orientación, en la clase 3 o 4, siempre con plan RV + entorno.
        # Si el par ni siquiera es candidato, la semilla falla (decisión de Luis).
        key = sp
        found += len(key) > 0
        plan_ok += bool(len(key) and (key.clase.isin([3, 4])
                                      & key.plan_medicion.str.contains("RV", case=False)
                                      & key.plan_medicion.str.contains("entorno", case=False)).any())
    note = (f"par latente (a, b) candidato en {found}/{n_seeds} (cualquier rezago); "
            f"filas del par latente={len(cls1)}")
    return [_cr("HF3", "latent_rows_frac_class1", _frac(cls1) if cls1 else 0.0, 0.0, "<=", n_seeds,
                notes=note),
            _cr("HF3", "seeds_class34_plan_rv_entorno", plan_ok, n_seeds, ">=", n_seeds, notes=note)]


# ── HN2: gaussiano (pares de R01 y SCM tabular con latentes) ──

def case_HN2(n_seeds=5):
    conf1, cause1 = [], []
    kinds = HN2_PAIR_KINDS
    allout = _pmap(_specs_HN2(n_seeds))
    outs, pairs = allout[:n_seeds], allout[n_seeds:]
    for s in range(n_seeds):
        for ki, kind in enumerate(kinds):
            df, causal = hgen.gauss_pair(level_h.sd(s), kind)
            h = pairs[s * len(kinds) + ki][0]
            corr = [causal and a == "x" and b == "y" for a, b in zip(h.source, h.target)]
            lat = [not causal] * len(h)
            _rec(f"HN2_{kind}", h, corr, lat,
                 [causal and {a, b} == {"x", "y"} for a, b in zip(h.source, h.target)])
            (cause1 if causal else conf1).extend(list(h.clase == 1))
        df, W, latp, _ = hgen.gen_tabular(1000, 30, "gauss", 0.0, 0.15, 30_000 + level_h.sd(s))
        h = outs[s][0]
        ix = {c: i for i, c in enumerate(df.columns)}
        adj = [W[ix[a], ix[b]] != 0 or W[ix[b], ix[a]] != 0 for a, b in zip(h.source, h.target)]
        corr = [W[ix[a], ix[b]] != 0 for a, b in zip(h.source, h.target)]
        lat = [(not d) and frozenset((ix[a], ix[b])) in latp for a, b, d in zip(h.source, h.target, adj)]
        _rec("HN2_scm30", h, corr, lat, adj)
        cl = h.clase.to_numpy() == 1
        cause1 += list(cl[np.asarray(adj, bool)])
        conf1 += list(cl[np.asarray(lat, bool)])
    note = f"filas de confusores={len(conf1)}; filas causales={len(cause1)}"
    return [_cr("HN2", "confounder_rows_frac_class1", _frac(conf1) if conf1 else 0.0, 0.05, "<=",
                n_seeds, notes=note),
            _cr("HN2", "causal_rows_frac_class1", _frac(cause1) if cause1 else 0.0, 0.05, "<=",
                n_seeds, notes=note)]


# ── HR1: caso realista (validation/11_descubrimiento.py) ─

HR1_CONFIGS = {"A_por_defecto": {},
               "B_recomendada": dict(transform="auto", deseasonalize=True, fdr=True),
               "C_recomendada_tau3": dict(transform="auto", deseasonalize=True, fdr=True, tau_max=3,
                                          budget_ratio=0.6)}


def case_HR1(n_seeds=2):
    lat = set(hgen.REAL32_LATENT)
    truth = hgen.REAL32_PLANTED | hgen.REAL32_WITHIN
    runs_ok, runs, top5_bad, literal23 = 0, 0, 0, 0
    detail = []
    outs = iter(_pmap(_specs_HR1(n_seeds)))
    for s in range(n_seeds):
        for cname in HR1_CONFIGS:
            h, ft = next(outs)
            corr = [(a, b, int(l)) in truth for a, b, l in zip(h.source, h.target, h.lag)]
            isl = [frozenset((a, b)) <= lat and a != b for a, b in zip(h.source, h.target)]
            _rec(f"HR1_{cname}", h, corr, isl, level_h.adjacent(h, truth))
            sp = h[np.asarray(isl, bool)] if len(h) else h
            fac = any(len(set(str(x).split(";")) & lat) >= 2 for x in ft.series_cargadas)
            no1 = bool((sp.clase != 1).all())
            in23 = bool(sp.clase.isin([2, 3]).all()) if len(sp) else True
            literal23 += bool(fac or in23)
            runs += 1
            runs_ok += bool(fac or no1)
            top5 = h[h.clase == 1].head(5)
            top5_bad += int(sum(frozenset((a, b)) <= lat for a, b in zip(top5.source, top5.target)))
            detail.append(f"s{s}/{cname}: factor={'sí' if fac else 'no'}, espurias="
                          f"{sp.clase.value_counts().sort_index().to_dict()}")
    note = ("criterio: factor con ≥ 2 de las 3 series del latente en factores_comunes, o ninguna "
            f"espuria del latente en la clase 1; lectura literal (todas en 2–3): {literal23}/{runs}. "
            + " | ".join(detail))
    return [_cr("HR1", "runs_latent_factor_or_not_class1", runs_ok, 4, ">=", runs, notes=note),
            _cr("HR1", "latent_spurious_in_top5_class1", top5_bad, 0, "<=", runs)]


# ── Casos que dependen de requisitos P1 ─────────────────

# ── HH1 / HH2 (IT10-2): heterocedasticidad y confusión no lineal observada ──
# IT10-14 (decisión de Luis, 18 dic): sus aristas entran a H10′ (EDGES2). EDGES_INFO se conserva
# para el desglose informativo de las clases 1/3.
EDGES_INFO: list[dict] = []


def _info(case, metric, value, n_seeds, notes):
    return CaseResult("H2", case, metric, float(value), float("nan"), "", False, n_seeds, p0=False,
                      status_override="INFO", notes=notes)


def _case_HH(case, gen, n_seeds, what):
    outs = _pmap(SPEC_BUILDERS[case](n_seeds))
    null13, tp13, n13, n_true, found = 0, 0, 0, 0, 0
    n_null = 0
    for s, (h, _) in enumerate(outs):
        df, W = gen(level_h.sd(s))
        ix = {c: i for i, c in enumerate(df.columns)}
        n_true += int((W != 0).sum())
        for r in h.to_dict("records"):
            a, b = ix[r["source"]], ix[r["target"]]
            adj = W[a, b] != 0 or W[b, a] != 0
            corr = W[a, b] != 0
            in13 = int(r["clase"]) in (1, 3)
            rec = {"case": case, "clase": int(r["clase"]), "correct": bool(corr),
                   "exists": bool(adj) or bool(corr), "latent": False, "source": r["source"],
                   "target": r["target"], "lag": int(r["lag"]),
                   "subestado_clase5": str(r.get("subestado_clase5", "") or "")}
            EDGES_INFO.append(rec)
            EDGES2.append(dict(rec))   # IT10-14: H10′
            n_null += int(not adj)
            null13 += int(in13 and not adj)
            n13 += int(in13)
            tp13 += int(in13 and corr)
            found += int(in13 and corr)
    p = df.shape[1]
    pairs = n_seeds * (p * (p - 1) // 2) - n_true
    note = (f"{what}. INFO, sin piso (agregar uno es decisión de Luis). Pares nulos (no "
            f"adyacentes en la verdad) = {pairs}; filas en clases 1/3 = {n13}; candidatas nulas = {n_null}")
    return [_info(case, "null_pairs_frac_class13", null13 / max(pairs, 1), n_seeds, note),
            _info(case, "precision_class13", tp13 / n13 if n13 else float("nan"), n_seeds, note),
            _info(case, "recall_class13", found / max(n_true, 1), n_seeds, note)]


def case_HH1(n_seeds=5):
    return _case_HH("HH1", hgen.hetero_common, n_seeds,
                    "Heterocedasticidad: Z0 causa común con errores de escala exp(0.8·Z0)")


def case_HH2(n_seeds=5):
    return _case_HH("HH2", hgen.nonlin_common, n_seeds,
                    "Confusión no lineal observada: X1…X6 dependen de Z0 y Z0²")


def case_HE1(n_seeds=10):
    """IT11-6 (INFO): DAG lineal gaussiano con latentes y 3 entornos del usuario que desplazan
    nodos observados (y a veces un latente). Mide la clase 1, en especial la vía de invarianza."""
    from statsmodels.stats.proportion import proportion_confint
    outs = _pmap(SPEC_BUILDERS["HE1"](n_seeds))
    n1 = ok1 = rev1 = lat1 = 0
    n1_inv = ok1_inv = 0
    tgt = hit = 0
    for s, (h, _) in enumerate(outs):
        df, W, latp, _, shifted = hgen.env_tabular(level_h.sd(s))
        ix = {c: i for i, c in enumerate(df.columns)}
        c1 = set()
        for r in h.to_dict("records"):
            a, b = ix[r["source"]], ix[r["target"]]
            adj = W[a, b] != 0 or W[b, a] != 0
            corr = W[a, b] != 0
            lat = (not adj) and frozenset((a, b)) in latp
            EDGES_INFO.append({"case": "HE1", "clase": int(r["clase"]), "correct": bool(corr),
                               "exists": bool(adj), "latent": bool(lat), "source": r["source"],
                               "target": r["target"], "lag": int(r["lag"]),
                               "subestado_clase5": str(r.get("subestado_clase5", "") or ""),
                               "eje_C": str(r.get("eje_C", ""))})
            if int(r["clase"]) == 1:
                c1.add((a, b))
                n1 += 1; ok1 += int(corr); rev1 += int(W[b, a] != 0); lat1 += int(lat)
                if str(r.get("eje_C", "")) == "descartada[invarianza]":
                    n1_inv += 1; ok1_inv += int(corr)
        for a, b in np.argwhere(W != 0):
            if int(a) in shifted:
                tgt += 1; hit += int((int(a), int(b)) in c1)
    lo, hi = proportion_confint(ok1, n1, method="wilson") if n1 else (np.nan, np.nan)
    note = (f"clase 1: {ok1}/{n1} correctas (invertidas {rev1}, latentes {lat1}); vía invarianza: "
            f"{ok1_inv}/{n1_inv}; recall en aristas con fuente desplazada: {hit}/{tgt}; "
            f"Wilson 95 % [{lo:.3f}, {hi:.3f}]")
    return [_info("HE1", "class1_edges", n1, n_seeds, note),
            _info("HE1", "precision_class1", ok1 / n1 if n1 else float("nan"), n_seeds, note),
            _info("HE1", "precision_class1_wilson_lo95", lo, n_seeds, note),
            _info("HE1", "class1_reversed", rev1, n_seeds, note),
            _info("HE1", "recall_class1_shifted_source", hit / tgt if tgt else float("nan"), n_seeds, note)]


def _skip(case, req, why):
    def fn(n_seeds=5):
        return [CaseResult("H2", case, "-", float("nan"), float("nan"), "", False, n_seeds,
                           p0=False, skip=True, notes=f"no P0: necesita {req} (P1). {why}")]
    return fn


# ── H10′: calibración por clase ─────────────────────────

H_SOURCES = ("H1", "H2", "H3", "H4", "H5", "H6", "H6b", "H7", "H8", "H9")
H2_SOURCES = ("HF1", "HF2", "HF3", "HN2", "HR1", "HH1", "HH2")  # IT10-14: HH1/HH2 entran a H10′
# IT10-5 (decisión de Luis): H10′ junta las semillas del banco con bloques de semillas nuevas.
# Cada bloque corre en un subproceso con CAUSAL_BENCH_SEED_OFFSET=offset. "" apaga los bloques
# (tests y el propio subproceso).
HOLDOUT_OFFSETS = tuple(int(x) for x in os.environ.get("CAUSAL_BENCH_HOLDOUT", "100").replace(
    " ", "").split(",") if x)
HOLDOUT_EDGES: list[dict] = []
# Estado de cada caso de origen de H10′ en este proceso: «ok» o «error». Lo llena
# ``report.run_cases`` y, para los que faltan, ``_collect_sources``.
SOURCE_STATUS: dict[str, str] = {}


def mark_source(name: str, results=None, exc: BaseException | None = None) -> None:
    """Anota si un caso de origen de H10′ terminó bien (sin excepción ni filas ERROR)."""
    if name not in H_SOURCES + H2_SOURCES:
        return
    bad = exc is not None or any(str(r.notes).startswith("ERROR") for r in (results or []))
    SOURCE_STATUS[name] = "error" if bad else "ok"


def _source_job(k: str):
    """Un caso de H en un proceso aparte: (resultados, aristas registradas, error o None)."""
    # En serie corre en el proceso principal: se guardan y restauran las aristas ya registradas.
    saved = list(level_h.EDGES)
    level_h.EDGES.clear()
    try:
        res = level_h.CASES[k](level_h.DEFAULT_SEEDS.get(k, 5))
        return res, list(level_h.EDGES), None
    except Exception as exc:  # se reporta como fuente fallida (H10′ NO EVALUABLE)
        return None, list(level_h.EDGES), f"{type(exc).__name__}: {exc}"
    finally:
        level_h.EDGES[:] = saved


def _pmap_sources(keys):
    if not keys:
        return []
    if WORKERS <= 1 or len(keys) <= 1:
        return [_source_job(k) for k in keys]
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(keys)), mp_context=get_context("spawn")) as ex:
        return list(ex.map(_source_job, keys))


def _collect_sources() -> tuple[list[dict], list[str]]:
    """Aristas con clase de los casos de origen y la lista de casos que fallaron.

    Corre los casos de origen que no corrieron en este proceso. Un caso que lanza una excepción
    o deja filas ERROR queda en la lista de problemas: H10′ será NO EVALUABLE."""
    # IT9-0: los casos de H que faltan corren en procesos aparte; cada uno devuelve sus aristas y
    # se juntan en el orden fijo de H_SOURCES (el resultado no depende del número de procesos).
    miss_h = [k for k in H_SOURCES if k not in SOURCE_STATUS]
    todo = [k for k in miss_h if k not in _SRC_CACHE]
    fresh = dict(zip(todo, _pmap_sources(todo)))
    for k in miss_h:
        res, edges, exc = fresh[k] if k in fresh else _SRC_CACHE[k]
        level_h.EDGES.extend(edges)
        if exc is not None:
            logger.warning("H10′: %s falló: %s", k, exc)
            mark_source(k, exc=RuntimeError(exc))
        else:
            mark_source(k, res)
    for k in H2_SOURCES:
        if k in SOURCE_STATUS:
            continue
        try:
            mark_source(k, CASES[k](DEFAULT_SEEDS.get(k, 5)))
        except Exception as exc:
            logger.warning("H10′: %s falló: %s", k, exc)
            mark_source(k, exc=exc)
    bad = [k for k in H_SOURCES + H2_SOURCES if SOURCE_STATUS.get(k) != "ok"]
    recs = [e for e in level_h.EDGES if "clase" in e and not e["case"].startswith("H10")]
    return EDGES2 + recs, bad


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """IC de Wilson (95 % por defecto) de una proporción k/n (N01)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


TRUTH_CATS = ("causal_correcta", "causal_otra_direccion", "latente", "sin_relacion")


def truth_category(E: pd.DataFrame) -> pd.Series:
    """N06: verdad de cada arista registrada. Correcta = existe con la dirección (y el rezago)
    correctos; otra dirección = el par está conectado en la verdad pero no así; latente = espuria
    por un confusor plantado; sin relación = ninguna de las anteriores."""
    cat = np.where(E["correct"].astype(bool), TRUTH_CATS[0],
                   np.where(E["exists"].astype(bool), TRUTH_CATS[1],
                            np.where(E["latent"].astype(bool), TRUTH_CATS[2], TRUTH_CATS[3])))
    return pd.Series(cat, index=E.index)


def _pooled_edges() -> pd.DataFrame:
    """Aristas con clase de todos los casos registrados en este proceso (las de H10′)."""
    recs = EDGES2 + [e for e in level_h.EDGES if "clase" in e and not e["case"].startswith("H10")]
    E = pd.DataFrame([{**r, "bloque": "estandar"} for r in recs] + HOLDOUT_EDGES)
    if E.empty:
        return E
    if "exists" not in E:
        E["exists"] = E["correct"]
    E["exists"] = E["exists"].fillna(E["correct"]).astype(bool) | E["correct"].astype(bool)
    E["latent"] = E["latent"].fillna(False).astype(bool)
    return E


def confusion_table() -> pd.DataFrame:
    """N06: matriz verdad × clase (conteos) con el recall de la clase «ideal» por fila. Ideal:
    causal_correcta → 1 (o 3); otra dirección → 4; latente → 2; sin relación → 5."""
    E = _pooled_edges()
    if E.empty or "clase" not in E:
        return pd.DataFrame()
    E = E.assign(verdad=truth_category(E))
    M = (pd.crosstab(E.verdad, E.clase).reindex(index=list(TRUTH_CATS), columns=[1, 2, 3, 4, 5])
         .fillna(0).astype(int))
    return M


def class5_substate_table() -> pd.DataFrame:
    """IT9-6: filas de la clase 5 por verdad × subestado (TEORIA §9). Muestra cuántas relaciones
    verdaderas quedan en la clase 5 por falta de potencia y cuántas por no replicarse."""
    E = _pooled_edges()
    if E.empty or "clase" not in E:
        return pd.DataFrame()
    E = E[E.clase == 5]
    if E.empty:
        return pd.DataFrame()
    sub = E.get("subestado_clase5", pd.Series("", index=E.index)).fillna("").replace("", "sin_dato")
    E = E.assign(verdad=truth_category(E), subestado=sub)
    return (pd.crosstab(E.verdad, E.subestado).reindex(index=list(TRUTH_CATS)).fillna(0)
            .astype(int))


def _no_eval(metric, value, thr, comp, why) -> CaseResult:
    return CaseResult("H2", "H10p", metric, float(value), float(thr), comp, False, 1,
                      status_override="NO_EVALUABLE", notes=f"NO EVALUABLE: {why}; bloquea la aprobación")


def _holdout_block(offset: int) -> tuple[list[dict], str]:
    """IT10-5: corre las fuentes de H10′ con ``offset`` en un subproceso aislado y devuelve
    (aristas de H10′ con ``bloque``, motivo de fallo o "")."""
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "CAUSAL_BENCH_SEED_OFFSET": str(offset), "CAUSAL_BENCH_HOLDOUT": "",
               "PYTHONIOENCODING": "utf-8"}
        cmd = [sys.executable, "-m", "causal_pipeline.cli", "bench", "--level", "H2", "--cases",
               ",".join(H2_SOURCES + ("H10p",)), "--out", d]
        pr = subprocess.run(cmd, env=env, cwd=str(root), capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
        ep, rp = Path(d) / "edges_h10p.csv", Path(d) / "results.csv"
        if not ep.exists() or not rp.exists():
            return [], f"bloque offset {offset}: el subproceso no dejó resultados (código {pr.returncode})"
        R = pd.read_csv(rp)
        h = R[R.case == "H10p"]
        if h.empty or (h.metric == "sources_ok").any() or (R.status == "ERROR").any():
            return [], f"bloque offset {offset}: fallaron casos de origen"
        E = pd.read_csv(ep)
        E["bloque"] = f"offset{offset}"
        return E.to_dict("records"), ""


def case_H10p(n_seeds=1):
    """H10′ (decisiones de Luis, CLAUDE.md): NO EVALUABLE si falla cualquier caso de origen, si la
    clase 1 tiene < 5 relaciones o si no hay espurias por latente; si no, precisión de la clase 1
    ≥ 0.90 (correcta = existe y con la dirección correcta) y a lo más el 10 % de las espurias por
    latente en la clase 1. La precisión por solo existencia es informativa."""
    recs, bad = _collect_sources()
    if bad:
        return [_no_eval("sources_ok", len(H_SOURCES) + len(H2_SOURCES) - len(bad),
                         len(H_SOURCES) + len(H2_SOURCES), "==",
                         f"fallaron o no corrieron los casos de origen {', '.join(bad)}")]
    HOLDOUT_EDGES.clear()
    for off in HOLDOUT_OFFSETS:
        hr, err = _holdout_block(off)
        if err:
            return [_no_eval("sources_ok", 0, 1, "==", err)]
        HOLDOUT_EDGES.extend(hr)
    E = pd.DataFrame([{**r, "bloque": "estandar"} for r in recs] + HOLDOUT_EDGES)
    if E.empty:
        return [_no_eval("class1_edges", 0, H10P_MIN_CLASS1, ">=", "no hay aristas registradas")]
    if "exists" not in E:
        E["exists"] = E["correct"]
    E["exists"] = E["exists"].fillna(E["correct"]).astype(bool) | E["correct"].astype(bool)
    c1 = E[E.clase == 1]
    n1 = len(c1)
    by_case = "; ".join(f"{k}: {v}" for k, v in c1.groupby("case").size().items()) or "ninguna"
    cls = "; ".join(f"clase {k}: {v}" for k, v in E.groupby("clase").size().items())
    note = f"aristas agrupadas={len(E)} ({cls}); clase 1 por caso: {by_case}"
    if n1 < H10P_MIN_CLASS1:
        return [_no_eval("class1_edges", n1, H10P_MIN_CLASS1, ">=",
                         f"la clase 1 tiene {n1} < {H10P_MIN_CLASS1} relaciones en todos los "
                         f"escenarios juntos. {note}")]
    rows = [_cr("H10p", "class1_edges", n1, H10P_MIN_CLASS1, ">=", 1, notes=note),
            _cr("H10p", "precision_class1", float(c1.correct.mean()), 0.90, ">=", 1,
                notes=f"clase 1: {n1} aristas, {int(c1.correct.sum())} correctas "
                      f"(existe y con la dirección correcta); " + by_case)]
    lat = E[E.latent.astype(bool)]
    if lat.empty:
        rows.append(_no_eval("latent_spurious_frac_in_class1", float("nan"), 0.10, "<=",
                             "no hay espurias por latente registradas para evaluar la condición"))
    else:
        rows.append(_cr("H10p", "latent_spurious_frac_in_class1", float((lat.clase == 1).mean()),
                        0.10, "<=", 1, notes=f"espurias por latente registradas={len(lat)}, en clase 1="
                                              f"{int((lat.clase == 1).sum())}"))
    k1 = int(c1.correct.sum())
    lo, hi = wilson(k1, n1)
    wnote = (f"N01 (informativo): {k1}/{n1}, IC de Wilson 95 % = [{lo:.3f}, {hi:.3f}]; el piso de "
             "0.90 se evalúa sobre la estimación puntual; para afirmarlo en la población el "
             "límite inferior debería ser ≥ 0.90. Binomial simple: no corrige la agrupación por "
             "réplica o DGP")
    for met, val in (("precision_class1_wilson_lo95", lo), ("precision_class1_wilson_hi95", hi)):
        rows.append(CaseResult("H2", "H10p", met, val, float("nan"), "", False, 1, p0=False,
                               status_override="INFO", notes=wnote))
    for b, g in c1.groupby("bloque", sort=False):  # IT10-5: precisión por bloque, informativa
        kb = int(g.correct.sum())
        rows.append(CaseResult("H2", "H10p", f"precision_class1_{b}", kb / len(g), float("nan"), "",
                               False, 1, p0=False, status_override="INFO",
                               notes=f"IT10-5 (informativo): bloque {b}: {kb}/{len(g)}"))
    rows.append(CaseResult("H2", "H10p", "precision_class1_exists_only", float(c1.exists.mean()),
                           float("nan"), "", False, 1, p0=False, status_override="INFO",
                           notes=f"informativo: {int(c1.exists.sum())}/{n1} aristas de la clase 1 "
                                 "existen en la verdad sin mirar la dirección"))
    return rows


CASES: dict[str, Callable[..., list[CaseResult]]] = {
    "HF1": case_HF1, "HF2": case_HF2, "HF3": case_HF3, "HN2": case_HN2, "HR1": case_HR1,
    "HN1": _skip("HN1", "R68", "clasificación por pares no gaussiana (HSIC de residuos)"),
    "HB1": _skip("HB1", "R69", "quiebres como entornos (prueba focal y TOST)"),
    "HB2": _skip("HB2", "R69", "quiebres como entornos (prueba focal y TOST)"),
    "HP1": _skip("HP1", "R70", "panel como entornos (unit_col)"),
    "HA1": _skip("HA1", "R71", "anclas exógenas declaradas (domains con exogeno=True)"),
    "HH1": case_HH1, "HH2": case_HH2, "HE1": case_HE1,
    "H10p": case_H10p,
}
DEFAULT_SEEDS = {"HR1": 2, "H10p": 1, "HE1": 10}


def class_table() -> pd.DataFrame:
    """Precisión por clase y caso (para report.md)."""
    E = pd.DataFrame(EDGES2)
    if E.empty:
        return E
    t = E.groupby(["case", "clase"]).agg(precision=("correct", "mean"), n=("correct", "size"),
                                         latentes=("latent", "sum")).reset_index()
    return t

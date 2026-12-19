"""
Módulo «qué medir después» (R67, REDISENO_PIPELINE §3), columna ``supuestos`` (R64′,
REDISENO_SECCION8 §8.4) y salidas separadas (§4.4–4.5).

Puntos del plan que se calculan en esta vuelta:

1. **Perfil del confusor** (R54): RV y «k veces más fuerte que {bench_var}», con k el menor
   múltiplo de la covariable observada de referencia que anula la estimación (``k_bench``).
   La referencia es siempre una covariable observada, nunca un puntaje de factor.
2. **Huella del factor**: series con |λ| > 0.3 (λ = corr(u_i, f_m) en las innovaciones de D),
   fechas de los 5 choques más grandes con |f_t| > 3σ (serie del factor en las innovaciones
   de la muestra completa) y correlación con cada dominio declarado.
4. **Entorno que la resolvería**: n_r ≥ 2(z_0.975 + z_0.8)² σ²_β / Δβ², con
   Δβ = |β|·(1 − 1/ρ_v), ρ_v = ``RHO_V`` (cambio de la varianza en un régimen) y σ²_β = n·ee(β̂)²
   del diseño de confirmación (y y s estandarizados). Lista los quiebres detectados en s (F3).
6. **Panel**: qué daría una dimensión de unidades.

Los puntos 3 (qué serie buscar) y 5 (anclas) solo se escriben como texto cuando aplican
(3: hay un factor que toca a s o a t; 5: el prior declara un tier 0 exógeno).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["factor_footprints", "row_plan", "row_assumptions", "factor_table", "plan_json",
           "RHO_V", "LOAD_ABS", "SHOCK_SIGMA", "N_SHOCKS", "FACTOR_COLUMNS"]

RHO_V = 2.0
LOAD_ABS = 0.3
SHOCK_SIGMA = 3.0
N_SHOCKS = 5
POWER_Z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
FACTOR_COLUMNS = ["factor", "n_cargadas", "series_cargadas", "cargas", "choques",
                  "aristas_que_explica", "n_aristas", "dominio_principal", "correlacion_dominios",
                  "motivo"]


def _std(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def _edge_name(r, mode: str) -> str:
    lag = f"(t−{int(r['lag'])})" if mode == "timeseries" and int(r["lag"]) else ""
    arrow = "—" if r.get("direction_basis") == "ninguna" else "→"
    return f"{r['source']}{lag}{arrow}{r['target']}"


def factor_footprints(fm, X_all: np.ndarray, names: list[str], mode: str, index=None,
                      offset: int = 0, domains: dict | None = None) -> list[dict]:
    """Huella de cada factor usado (punto 2). ``X_all``: muestra completa transformada."""
    if fm is None or not fm.available or fm.load_corr is None:
        return []
    X_all = np.asarray(X_all, dtype=float)
    tau = max(1, int(fm.tau))
    if mode == "timeseries":
        from .factors import var_innovations
        U = _std(var_innovations(X_all, tau))
        row0 = tau
    else:
        U, row0 = _std(X_all), 0
    _, W = fm.loadings(())
    Fs = _std(U @ W)
    out = []
    for m in range(fm.k):
        lc = fm.load_corr[:, m]
        order = np.argsort(-np.abs(lc))
        loaded = [(names[i], float(lc[i])) for i in order if abs(lc[i]) > LOAD_ABS]
        f = Fs[:, m]
        shocks = []
        if mode == "timeseries":
            big = np.flatnonzero(np.abs(f) > SHOCK_SIGMA)
            big = big[np.argsort(-np.abs(f[big]))][:N_SHOCKS]
            for i in sorted(big):
                pos = int(i) + row0 + int(offset)
                date = str(index[pos]) if index is not None and 0 <= pos < len(index) else str(pos)
                shocks.append({"fecha": date, "f": float(f[i])})
        dom = {}
        if domains:
            ix = {n: i for i, n in enumerate(names)}
            for d, cols in domains.items():
                js = [ix[c] for c in cols if c in ix]
                if js:
                    c = np.abs((U[:, js].T @ f) / len(f))
                    dom[str(d)] = float(np.mean(c))
        main = max(dom, key=dom.get) if dom else None
        out.append({"factor": f"F{m + 1}", "indice_innovaciones": int(fm.used_factors[m]),
                    "series_cargadas": loaded, "choques": shocks, "correlacion_dominios": dom,
                    "dominio_principal": main, "aristas_que_explica": []})
    return out


def _factors_touching(r, footprints: list[dict]) -> list[dict]:
    s, t = r["source"], r["target"]
    return [fp for fp in footprints if any(n in (s, t) for n, _ in fp["series_cargadas"])]


def attach_factor_edges(H: pd.DataFrame, footprints: list[dict], mode: str) -> None:
    """Aristas de la clase 2 que explica cada factor (el que carga en s o en t; si ninguno lo
    hace y solo hay un factor, ese)."""
    if not footprints:
        return
    for r in H[H.clase == 2].to_dict("records"):
        fps = _factors_touching(r, footprints) or (footprints if len(footprints) == 1 else [])
        for fp in fps:
            fp["aristas_que_explica"].append(_edge_name(r, mode))


def factor_table(footprints: list[dict], fm=None) -> pd.DataFrame:
    """``factores_comunes.csv``: una fila por factor descubierto (§4.4)."""
    rows = []
    for fp in footprints:
        rows.append({"factor": fp["factor"], "n_cargadas": len(fp["series_cargadas"]),
                     "series_cargadas": ";".join(n for n, _ in fp["series_cargadas"]),
                     "cargas": ";".join(f"{n}={c:+.2f}" for n, c in fp["series_cargadas"]),
                     "choques": ";".join(f"{s['fecha']}({s['f']:+.1f}σ)" for s in fp["choques"]),
                     "aristas_que_explica": ";".join(fp["aristas_que_explica"]),
                     "n_aristas": len(fp["aristas_que_explica"]),
                     "dominio_principal": fp["dominio_principal"] or "",
                     "correlacion_dominios": ";".join(f"{d}={v:.2f}" for d, v in
                                                      sorted(fp["correlacion_dominios"].items(),
                                                             key=lambda kv: -kv[1])),
                     "motivo": getattr(fm, "reason", "") if fm is not None else ""})
    return pd.DataFrame(rows, columns=FACTOR_COLUMNS)


def n_regime(beta: float, se: float, n: int, rho_v: float = RHO_V) -> float:
    """Observaciones por régimen para 80 % de potencia (punto 4)."""
    if not (np.isfinite(beta) and np.isfinite(se) and n and se > 0 and beta != 0):
        return float("nan")
    dbeta = abs(beta) * (1 - 1 / rho_v)
    var_b = se * se * n
    return float(math.ceil(2 * POWER_Z ** 2 * var_b / dbeta ** 2))


def row_plan(r: dict, ctx: dict) -> tuple[str, list[dict]]:
    """Plan de medición de una hipótesis (clases 1–4; vacío en 5).

    8b: la clase 4 (asociación replicada sin dirección) también lleva plan, marcado «sin
    dirección»: el perfil del confusor no depende de la dirección y el entorno se pide para las
    dos series (cualquiera de ellas puede ser la fuente)."""
    cls = int(r["clase"])
    if cls not in (1, 2, 3, 4):
        return "", []
    mode = ctx["mode"]
    s, t = r["source"], r["target"]
    acts: list[dict] = []
    txt: list[str] = []
    if cls == 4:
        acts.append({"punto": 0, "tipo": "sin_direccion"})
        txt.append(f"(0) Sin dirección: {s} — {t} es una asociación replicada cuya dirección no "
                   "está identificada; el plan sirve para cualquiera de los dos sentidos.")
    # 1. perfil del confusor
    rv, kb, bv = r.get("rv"), r.get("k_bench"), r.get("bench_var", "ninguna")
    if pd.notna(rv):
        frag = bool(pd.notna(kb) and np.isfinite(kb) and kb < 1)
        a = {"punto": 1, "tipo": "perfil_confusor", "rv": float(rv), "bench_var": bv,
             "k_bench": (float(kb) if pd.notna(kb) and np.isfinite(kb) else None), "fragil": frag}
        acts.append(a)
        line = (f"(1) Confusor: RV={rv:.0%}: haría falta una causa común que explique ≥ {rv:.0%} de "
                f"la varianza residual de {s} y de {t}")
        if bv != "ninguna" and pd.notna(kb):
            line += (f"; {kb:.1f} veces más fuerte que {bv}" if np.isfinite(kb) else
                     f"; ni 100 veces más fuerte que {bv} la anularía")
            if frag:
                line += " (frágil: un confusor más débil que una variable ya medida la anularía)"
        else:
            line += "; sin covariable observada de referencia"
        txt.append(line + ".")
    # 2 y 3. huella del factor
    fps = _factors_touching(r, ctx["footprints"])
    if cls == 2 and not fps and len(ctx["footprints"]) == 1:
        fps = ctx["footprints"]
    for fp in fps:
        acts.append({"punto": 2, "tipo": "huella_factor", "factor": fp["factor"],
                     "series_cargadas": [n for n, _ in fp["series_cargadas"]],
                     "choques": [c["fecha"] for c in fp["choques"]],
                     "dominio_principal": fp["dominio_principal"]})
        ser = ", ".join(n for n, _ in fp["series_cargadas"][:8])
        more = "…" if len(fp["series_cargadas"]) > 8 else ""
        sh = ", ".join(c["fecha"] for c in fp["choques"]) or "ninguno > 3σ"
        dom = f"; dominio más correlacionado: {fp['dominio_principal']}" if fp["dominio_principal"] else ""
        txt.append(f"(2) Huella del factor {fp['factor']}: cargan {ser}{more}; choques grandes: {sh}{dom}.")
        txt.append(f"(3) Busque una serie medida que correlacione con {fp['factor']}"
                   + (f" (empiece por el dominio {fp['dominio_principal']})" if fp["dominio_principal"]
                      else "") + " y vuelva a correr el ajuste.")
    # 4. entorno (en la clase 4, para las dos series)
    nr = n_regime(r.get("_beta_std", np.nan), r.get("_se_std", np.nan), r.get("_n_design", 0))
    unit = ctx.get("unit", "observaciones")
    nr_s = f"≈ {int(nr)} {unit}" if np.isfinite(nr) else "un número no calculable de observaciones"
    for src, dst in ([(s, t), (t, s)] if cls == 4 else [(s, t)]):
        brk = (ctx.get("breaks") or {}).get(src) or {}
        cand = [brk["fecha"]] if brk.get("quiebre") and brk.get("fecha") else []
        acts.append({"punto": 4, "tipo": "entorno", "serie": src, "rho_v": RHO_V,
                     "n_r": (float(nr) if np.isfinite(nr) else None), "unidad": unit,
                     "candidatos": cand})
        cand_s = (f"quiebre de varianza en {src} hacia {cand[0]}" if cand else
                  f"ningún quiebre detectado en {src}" if mode == "timeseries" else
                  "en tabular no hay regímenes temporales")
        txt.append(f"(4) Entorno que la resolvería: necesita {nr_s} en un régimen donde la varianza "
                   f"de {src} cambie ≥ {RHO_V:g}× (sin que cambie el mecanismo de {dst}); candidatos "
                   f"en sus datos: {cand_s}.")
    # 5. anclas (solo texto, si el prior declara un tier 0)
    tier0 = [v for v in ctx.get("tier0", []) if v not in (s, t)]
    if tier0:
        txt.append(f"(5) Ancla o instrumento candidato para {s}: {', '.join(tier0[:5])} (declarados "
                   "exógenos en el tier 0; exclusión no verificable, requiere juicio del investigador).")
    # 6. panel
    if ctx.get("f4"):
        acts.append({"punto": 6, "tipo": "panel", "unidades": ctx.get("f4_levels", [])})
        txt.append("(6) Panel: con las unidades o entornos declarados puede compararse la relación "
                   "entre unidades (la prueba focal entre unidades llega en R70).")
    else:
        acts.append({"punto": 6, "tipo": "panel", "unidades_minimas": 5})
        txt.append(f"(6) Panel: la misma relación medida en ≥ 5 unidades (países, productos) con "
                   f"distribuciones distintas de {s} permitiría la prueba de invarianza.")
    return " ".join(txt), acts


def split_assumptions(sup: str) -> tuple[str, str]:
    """Columnas ``supuestos_requeridos`` y ``diagnosticos_fallidos`` (skill auditoria-supuestos)
    derivadas de ``supuestos``: los nombres de todos los tokens que la fila usa, y los tokens
    completos cuyo diagnóstico avisa o falla (``aviso(...)``/``falla(...)`` en cualquier parte del
    estado, o una advertencia de hub observado). Con la clase 5 ambas quedan vacías."""
    sup = str(sup or "")
    if not sup or sup.startswith("ninguno"):
        return "", ""
    toks = [t.strip() for t in sup.split(";") if t.strip()]
    names = [t.split("=", 1)[0] for t in toks]
    bad = [t for t in toks if "aviso(" in t or "falla(" in t or ":aviso" in t or ":falla" in t
           or t.startswith("hub_observado=")]
    return ";".join(names), ";".join(bad)


def row_assumptions(r: dict, ctx: dict) -> str:
    """Columna ``supuestos`` (REDISENO_SECCION8 §8.4): ``token=estado`` separados por «;», solo
    los que la fila usa según su clase y su base (§8.1–8.2)."""
    cls = int(r["clase"])
    if cls == 5:
        return "ninguno: no se afirma ninguna relación (eje A no replicado o artefacto)"
    mode = ctx["mode"]
    B = r.get("eje_B", "ninguna")
    ts = mode == "timeseries"
    tok: list[str] = ["markov=nv"]
    if cls == 1 or B == "v_estructura":
        tok.append("fidelidad=nv")
    if B in ("no_gaussianidad", "v_estructura") or (cls == 1 and int(r["lag"]) == 0):
        tok.append(("aciclico_contemp" if ts else "aciclico") + "=nv")
    fm = ctx.get("fm")
    obs = [o for o in (getattr(fm, "observed", None) or []) if o.get("kind") == "serie"]
    if cls == 1:
        hub = f", hub saltado: {obs[0]['series']}" if obs else ", sin hub"
        tok.append(f"sin_confusor_dado[factor_estatico_pervasivo]=P(k̂={getattr(fm, 'k', 0)}{hub})")
    elif cls == 3:
        tok.append("confusor_no_descartado")
    elif cls == 2:
        tok.append("senal=factor_absorbe")
    if ts:
        lb = r.get("_lb_p", np.nan)
        tok.append("ruido_blanco=" + ("nv" if not pd.notna(lb) else "ok" if lb >= 0.01 else
                                      f"aviso(LB p={lb:.2g})"))
    zf = ctx.get("zero_frac", {})
    z = max(zf.get(r["source"], 0.0), zf.get(r["target"], 0.0))
    tok.append("sin_seleccion=" + (f"aviso(ceros={z:.0%})" if z > 0.2 else "nv"))
    if cls in (1, 2) or B == "no_gaussianidad":
        tok.append("sin_error_medicion=nv")
    if ts:
        ur = set(ctx.get("unit_root", []))
        tr = ctx.get("transform", "none")
        hit = [v for v in (r["source"], r["target"]) if v in ur]
        if hit and tr in ("diff", "auto"):
            tok.append("estacionariedad=ok(diferenciada)")
        elif hit:
            tok.append(f"estacionariedad=aviso(I(1): {', '.join(hit)})")
        else:
            tok.append("estacionariedad=ok")
    mp = r.get("_mech_p", np.nan)
    mech = ("ok" if not pd.notna(mp) or mp >= 0.05 else
            f"aviso(quiebre t≈{ctx['c_date'](int(r.get('_mech_row', -1)))})")
    if cls == 1 and ts:
        tok.append(f"mecanismo_estable={mech}")
    if "sin_solapamiento_factores" in str(r.get("flags", "")):
        tok.append(f"solapamiento=falla(R2_s|Z,F={r.get('_r2_sZF', np.nan):.3f}: ajuste por factores "
                   "no evaluable)")
    elif cls == 1:
        r2 = r.get("_r2_sZ", np.nan)
        tok.append("solapamiento=" + ("ok" if not pd.notna(r2) or r2 <= 0.9 else
                                      f"aviso(R2_s|Z={r2:.2f})"))
    if B == "tiempo":
        rho = r.get("rho_innov", np.nan)
        if "agregacion_temporal_posible" in str(r.get("flags", "")):
            tok.append("escala_muestreo=aviso(índice agregado)")
        elif pd.notna(rho) and abs(rho) > 0.3:
            tok.append(f"escala_muestreo=aviso(ρ_u={rho:.2f})")
        else:
            tok.append("escala_muestreo=ok")
    rp, hp = r.get("_reset_p", np.nan), r.get("_hsic_p", np.nan)
    if not pd.notna(rp) and not pd.notna(hp):
        lin = "nv"
    elif pd.notna(rp) and rp < 0.05:
        lin = f"aviso(RESET p={rp:.2g})"
    elif pd.notna(hp) and hp < 0.05:
        lin = f"aviso(HSIC p={hp:.2g})"
    else:
        lin = "ok"
    tok.append(f"linealidad={lin}")
    if cls == 2:
        lin_alt = "nv" if lin == "nv" else ("ok" if lin == "ok" else "aviso")
        mech_alt = ("nv" if not ts else "ok" if mech == "ok" else "aviso")
        tok.append(f"alternativas=no_linealidad:{lin_alt},cambio_mecanismo_t:{mech_alt},"
                   "hub_o_cadena_no_detectado:nv,seleccion:nv,error_medicion:nv")
    for o in obs:
        if o["series"] in (r["source"], r["target"]) or cls in (1, 2):
            tok.append(f"hub_observado={o['series']}(ρ={o['corr']:.2f}): si {o['series']} solo indica "
                       "una causa no medida, esta arista puede ser confusión")
            break
    return ";".join(tok)


def plan_json(H: pd.DataFrame, footprints: list[dict], id_map: dict, plans: list[list[dict]],
              mode: str) -> dict:
    """``plan.json`` (estructurado)."""
    hyp = []
    for r, acts in zip(H.to_dict("records"), plans):
        if not acts:
            continue
        hyp.append({"rank": int(r["rank_evidence"]), "source": r["source"], "target": r["target"],
                    "lag": int(r["lag"]), "clase": int(r["clase"]), "arista": _edge_name(r, mode),
                    "acciones": acts})
    return {"schema": "plan-1.0", "rho_v": RHO_V, "potencia": 0.8, "alfa": 0.05,
            "fuentes": (id_map or {}).get("fuentes", {}), "factores": footprints, "hipotesis": hyp}


def _short(text: str, n: int = 220) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def short_list(H: pd.DataFrame, footprints: list[dict], mode: str, n1: int = 10, n2: int = 5,
               n3: int = 10) -> list[str]:
    """Lista corta de §4.5: 10 de la clase 1, 5 de la clase 2 y 10 de la clase 3, cada una con
    su supuesto y su plan."""
    lines = [f"Lista corta: hasta {n1} de la clase 1, {n2} de la clase 2 y {n3} de la clase 3"]

    def block(cls: int, n: int, title: str) -> None:
        sub = H[H.clase == cls].head(n)
        lines.append(f"  Clase {cls} — {title}: {int((H.clase == cls).sum())}")
        for r in sub.to_dict("records"):
            sup = str(r.get("supuestos", ""))
            key = [t for t in sup.split(";") if t.startswith(("sin_confusor_dado", "confusor_no",
                                                              "senal", "escala_muestreo"))]
            lines.append(f"    #{int(r['rank_evidence'])} {_edge_name(r, mode)} | q={r['dep_q']:.3g}"
                         + (f" | RV={r['rv']:.2f}" if pd.notna(r.get("rv")) else "")
                         + (f" | supuesto: {'; '.join(key)}" if key else ""))
            if r.get("plan_medicion"):
                lines.append(f"       plan: {_short(str(r['plan_medicion']))}")

    block(1, n1, "causal bajo el supuesto nombrado (no es prueba de causalidad)")
    lines.append(f"  Factores comunes descubiertos: {len(footprints)}")
    for fp in footprints[:n2]:
        ser = ", ".join(n for n, _ in fp["series_cargadas"][:8])
        sh = ", ".join(c["fecha"] for c in fp["choques"]) or "ninguno > 3σ"
        lines.append(f"    {fp['factor']}: cargan {ser}; choques: {sh}; explica "
                     f"{len(fp['aristas_que_explica'])} relación(es)")
    block(2, n2, "relación absorbida por un factor común")
    block(3, n3, "candidata no distinguible de confusión")
    lines.append(f"  Clase 4 (asociación sin dirección): {int((H.clase == 4).sum())}; "
                 f"clase 5 (artefacto o no replicada): {int((H.clase == 5).sum())}")
    return lines


def context(**kw: Any) -> dict:
    return dict(kw)

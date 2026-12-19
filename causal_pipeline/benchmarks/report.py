"""
Ejecución del banco y reporte (R30, R33): ``results.csv`` + ``report.md``.
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from . import level_a, level_b, level_h, level_h2
from .level_a import CaseResult

logger = logging.getLogger("causal_pipeline.benchmarks")

COLUMNS = ["level", "case", "seed", "metric", "value", "threshold", "comparator", "status",
           "baseline_best", "baseline_value", "runtime_s", "notes", "p0"]
BLOCKING = ["FAIL", "ERROR", "NO_EVALUABLE"]
SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshot.json"
SNAPSHOT_TOL = 0.05
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "causal-learn", "lingam", "tigramite",
            "dowhy", "networkx", "gadjid", "CausalDisco", "pgmpy", "statsmodels"]


def _row(r: CaseResult) -> dict:
    return {"level": r.level, "case": r.case, "seed": f"n={r.seeds}", "metric": r.metric,
            "value": r.value, "threshold": r.threshold, "comparator": r.comparator,
            "status": r.status, "baseline_best": r.baseline_best, "baseline_value": r.baseline_value,
            "runtime_s": round(r.runtime_s, 2), "notes": r.notes, "p0": r.p0}


def run_cases(level: str, cases: Sequence[str] | None = None, seeds: int | None = None) -> pd.DataFrame:
    """Ejecuta los casos pedidos y devuelve la tabla de resultados (con columna auxiliar ``p0``)."""
    registry = {}
    if level in ("A", "all"):
        registry.update({k: (v, level_a.DEFAULT_SEEDS.get(k, 5)) for k, v in level_a.CASES.items()})
    if level in ("B", "all"):
        registry.update({k: (v, level_b.DEFAULT_SEEDS.get(k, 1)) for k, v in level_b.CASES.items()})
    if level in ("H", "H2", "all"):
        level_h.EDGES.clear()
        level_h2.SOURCE_STATUS.clear()
    if level in ("H", "all"):
        registry.update({k: (v, level_h.DEFAULT_SEEDS.get(k, 5)) for k, v in level_h.CASES.items()})
    if level in ("H2", "all"):
        level_h2.EDGES2.clear()
        level_h2.EDGES_INFO.clear()
        level_h2.HOLDOUT_EDGES.clear()
        registry.update({k: (v, level_h2.DEFAULT_SEEDS.get(k, 5)) for k, v in level_h2.CASES.items()})
    if cases:
        unknown = set(cases) - set(registry)
        if unknown:
            raise ValueError(f"Casos desconocidos para el nivel {level}: {sorted(unknown)}")
        registry = {k: registry[k] for k in cases}
    if level in ("H", "H2", "all"):
        level_h2.reset_cache()
    if level in ("H2", "all"):
        # IT9-7: todas las corridas de H2 (y las fuentes de H que H10′ correrá) en una sola cola.
        # Las fuentes solo se precargan si también corren casos H2 con corridas (banco completo);
        # con H10′ solo, se corren cuando H10′ las pida, como antes.
        full = "H10p" in registry and any(k in level_h2.SPEC_BUILDERS for k in registry)
        srcs = [k for k in level_h2.H_SOURCES if k not in registry] if full else []
        level_h2.prefetch({k: (seeds or d) for k, (_, d) in registry.items()}, srcs)
    rows = []
    for name, (fn, default_seeds) in registry.items():
        t0 = time.perf_counter()
        try:
            res = fn(seeds or default_seeds)
            level_h2.mark_source(name, res)
            dt = time.perf_counter() - t0
            for r in res:
                r.runtime_s = dt / max(len(res), 1)
                row = _row(r)
                if r.notes.startswith("ERROR"):
                    row["status"] = "ERROR"
                rows.append(row)
        except Exception as exc:  # el banco nunca aborta: el caso queda en ERROR
            logger.warning("Caso %s: %s", name, exc)
            level_h2.mark_source(name, exc=exc)
            rows.append({"level": "H2" if name in level_h2.CASES else name[0], "case": name, "seed": "", "metric": "-", "value": np.nan,
                         "threshold": np.nan, "comparator": "", "status": "ERROR", "baseline_best": "",
                         "baseline_value": np.nan, "runtime_s": round(time.perf_counter() - t0, 2),
                         "notes": f"{type(exc).__name__}: {exc} | " +
                                  traceback.format_exc(limit=2).replace("\n", " "), "p0": True})
    return pd.DataFrame(rows, columns=COLUMNS)


def apply_snapshot(df: pd.DataFrame, snapshot: dict | None, tol: float = SNAPSHOT_TOL) -> pd.DataFrame:
    """R33: una caída > ``tol`` en métricas de F1 o AUPRC respecto al snapshot marca FAIL."""
    if not snapshot:
        return df
    df = df.copy()
    for i, r in df.iterrows():
        key = f"{r['case']}::{r['metric']}"
        if key in snapshot and np.isfinite(r["value"]) and r["value"] < snapshot[key] - tol:
            df.at[i, "status"] = "FAIL"
            df.at[i, "notes"] = f"{r['notes']} | REGRESIÓN vs snapshot {snapshot[key]:.3f}".strip(" |")
    return df


def snapshot_metrics(df: pd.DataFrame) -> dict[str, float]:
    keep = df["metric"].str.contains("f1|auprc", case=False, regex=True) & df["value"].notna()
    return {f"{c}::{m}": float(v) for c, m, v in zip(df.case[keep], df.metric[keep], df.value[keep])}


def _versions() -> dict[str, str]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "no instalado"
    return out


def write_report(df: pd.DataFrame, out_dir: Path) -> None:
    """Escribe ``results.csv`` y ``report.md`` (empieza por «Dónde falla»)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(out_dir / "results.csv", index=False)
    bad = df[df.status.isin(BLOCKING + ["ROJO"])]
    lines = ["# Reporte del banco de validación", "", "## Dónde falla", ""]
    if bad.empty:
        lines.append("Ningún caso en FAIL, ROJO, ERROR o NO_EVALUABLE.")
    else:
        lines += ["| Caso | Métrica | Valor | Umbral | Estado | P0 | Nota de diagnóstico |",
                  "|---|---|---|---|---|---|---|"]
        for r in bad.itertuples(index=False):
            lines.append(f"| {r.case} | {r.metric} | {r.value:.4g} | {r.comparator} {r.threshold:.4g} | "
                         f"{r.status} | {'sí' if r.p0 else 'no'} | {str(r.notes).replace('|', '/')} |")
    lim = df[df.notes.astype(str).str.contains("LÍMITE CONOCIDO")]
    if not lim.empty:
        lines += ["", "## Límites conocidos del método", "",
                  "Pisos originales que no se alcanzan por un límite del método (decisión del REVISOR); "
                  "no bloquean `--strict`, pero sí sus guardianes de no-empeoramiento (filas GUARD_).", "",
                  "| Caso | Métrica | Valor | Piso original | Estado |", "|---|---|---|---|---|"]
        for r in lim.itertuples(index=False):
            lines.append(f"| {r.case} | {r.metric} | {r.value:.4g} | {r.comparator} {r.threshold:.4g} | "
                         f"{r.status} (límite conocido) |")
    for lvl in sorted(df.level.unique()):
        sub = df[df.level == lvl]
        lines += ["", f"## Nivel {lvl}", "",
                  "| Caso | Semillas | Métrica | Valor | Umbral | Estado | Línea base | Tiempo (s) | Notas |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sub.itertuples(index=False):
            base = f"{r.baseline_best}={r.baseline_value:.3g}" if r.baseline_best else ""
            lines.append(f"| {r.case} | {r.seed} | {r.metric} | {r.value:.4g} | {r.comparator} "
                         f"{r.threshold:.4g} | {r.status} | {base} | {r.runtime_s} | "
                         f"{str(r.notes).replace('|', '/')} |")
    pt = level_h.precision_table()
    if "H" in set(df.level) and not pt.empty:
        lines += ["", "## Nivel H: precisión por nivel de evidencia y escenario", "",
                  "Precisión = fracción de aristas verdaderas (en series, con el rezago exacto).", "",
                  "| Escenario | Nivel | Precisión | Aristas |", "|---|---|---|---|"]
        for r in pt.itertuples(index=False):
            lines.append(f"| {r.group} | {r.level} | {r.precision:.2f} | {r.n} |")
    ct = level_h2.class_table()
    if "H2" in set(df.level) and not ct.empty:
        lines += ["", "## Nivel H2: aristas por clase y caso", "",
                  "Precisión = fracción de aristas verdaderas (en series, con el rezago exacto); "
                  "latentes = espurias por un confusor plantado.", "",
                  "| Caso | Clase | Precisión | Aristas | Latentes |", "|---|---|---|---|---|"]
        for r in ct.itertuples(index=False):
            lines.append(f"| {r.case} | {r.clase} | {r.precision:.2f} | {r.n} | {int(r.latentes)} |")
    cm = level_h2.confusion_table()
    if "H2" in set(df.level) and not cm.empty:
        ideal = {"causal_correcta": (1, 3), "causal_otra_direccion": (4,), "latente": (2,),
                 "sin_relacion": (5,)}
        lines += ["", "## Nivel H2: matriz de confusión verdad × clase (N06, informativa)", "",
                  "Todas las aristas de H10′. Clase ideal: correcta → 1 (o 3 si no se descarta el "
                  "confusor); otra dirección → 4; latente → 2; sin relación → 5.", "",
                  "| Verdad | C1 | C2 | C3 | C4 | C5 | Total | En su clase ideal |",
                  "|---|---|---|---|---|---|---|---|"]
        for v, row in cm.iterrows():
            tot = int(row.sum())
            ok = int(sum(row[c] for c in ideal[v]))
            frac = f"{ok / tot:.2f}" if tot else "—"
            lines.append(f"| {v} | " + " | ".join(str(int(row[c])) for c in cm.columns)
                         + f" | {tot} | {frac} |")
        col = cm.sum(axis=0)
        lines.append("| **precisión de la columna** | " + " | ".join(
            (f"{cm.loc[[k for k, cs in ideal.items() if c in cs], c].sum() / col[c]:.2f}"
             if col[c] else "—") for c in cm.columns) + " | | |")
        cm.to_csv(Path(out_dir) / "confusion_classes.csv", encoding="utf-8")
    if "H2" in set(df.level):
        E = level_h2._pooled_edges()
        if not E.empty:  # IT9-9: aristas de H10′, para comparar corridas arista por arista
            E.to_csv(Path(out_dir) / "edges_h10p.csv", index=False, encoding="utf-8")
    c5 = level_h2.class5_substate_table()
    if "H2" in set(df.level) and not c5.empty:
        lines += ["", "## Nivel H2: clase 5 por verdad × subestado (IT9-6, informativa)", "",
                  "insufficient_power = la potencia aproximada en C es < 0.80; not_replicated = "
                  "con potencia suficiente, no se replicó; sin_dato = la fila no trae subestado.", "",
                  "| Verdad | " + " | ".join(c5.columns) + " | Total |",
                  "|---|" + "---|" * (len(c5.columns) + 1)]
        for v, row in c5.iterrows():
            lines.append(f"| {v} | " + " | ".join(str(int(x)) for x in row) + f" | {int(row.sum())} |")
        c5.to_csv(Path(out_dir) / "class5_substates.csv", encoding="utf-8")
    lines += ["", "## Versiones", ""] + [f"- {k}: {v}" for k, v in _versions().items()]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_bench(level: str, out_dir: Path, seeds: int | None = None, cases: Sequence[str] | None = None,
              strict: bool = False, save_snapshot: bool = False,
              snapshot_path: Path = SNAPSHOT_PATH) -> int:
    """Ejecuta el banco, escribe el reporte y devuelve el código de salida."""
    logging.getLogger("causal_pipeline").setLevel(logging.ERROR)
    df = run_cases(level, cases, seeds)
    snap = json.loads(snapshot_path.read_text(encoding="utf-8")) if snapshot_path.exists() and not save_snapshot else None
    df = apply_snapshot(df, snap)
    write_report(df, Path(out_dir))
    if save_snapshot:
        prev = json.loads(snapshot_path.read_text(encoding="utf-8")) if snapshot_path.exists() else {}
        prev.update(snapshot_metrics(df))
        snapshot_path.write_text(json.dumps(prev, indent=2, sort_keys=True), encoding="utf-8")
    block = df[df.p0.astype(bool) & df.status.isin(BLOCKING)]
    if strict and len(block):
        import sys
        for r in block.itertuples(index=False):
            print(f"BLOQUEA (--strict): {r.case} {r.metric} = {r.value:.4g} [{r.status}] "
                  f"{str(r.notes)[:200]}", file=sys.stderr)
        return 1
    return 0

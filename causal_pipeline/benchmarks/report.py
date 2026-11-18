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

from . import level_a, level_b, level_h
from .level_a import CaseResult

logger = logging.getLogger("causal_pipeline.benchmarks")

COLUMNS = ["level", "case", "seed", "metric", "value", "threshold", "comparator", "status",
           "baseline_best", "baseline_value", "runtime_s", "notes", "p0"]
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
    if level in ("H", "all"):
        level_h.EDGES.clear()
        registry.update({k: (v, level_h.DEFAULT_SEEDS.get(k, 5)) for k, v in level_h.CASES.items()})
    if cases:
        unknown = set(cases) - set(registry)
        if unknown:
            raise ValueError(f"Casos desconocidos para el nivel {level}: {sorted(unknown)}")
        registry = {k: registry[k] for k in cases}
    rows = []
    for name, (fn, default_seeds) in registry.items():
        t0 = time.perf_counter()
        try:
            res = fn(seeds or default_seeds)
            dt = time.perf_counter() - t0
            for r in res:
                r.runtime_s = dt / max(len(res), 1)
                row = _row(r)
                if r.notes.startswith("ERROR"):
                    row["status"] = "ERROR"
                rows.append(row)
        except Exception as exc:  # el banco nunca aborta: el caso queda en ERROR
            logger.warning("Caso %s: %s", name, exc)
            rows.append({"level": name[0], "case": name, "seed": "", "metric": "-", "value": np.nan,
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
    bad = df[df.status.isin(["FAIL", "ROJO", "ERROR"])]
    lines = ["# Reporte del banco de validación", "", "## Dónde falla", ""]
    if bad.empty:
        lines.append("Ningún caso en FAIL, ROJO o ERROR.")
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
    lines += ["", "## Versiones", ""] + [f"- {k}: {v}" for k, v in _versions().items()]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_bench(level: str, out_dir: Path, seeds: int | None = None, cases: Sequence[str] | None = None,
              strict: bool = False, save_snapshot: bool = False,
              snapshot_path: Path = SNAPSHOT_PATH) -> int:
    """Ejecuta el banco, escribe el reporte y devuelve el código de salida."""
    logging.getLogger("causal_pipeline").setLevel(logging.ERROR)
    df = run_cases(level, cases, seeds)
    snap = json.loads(snapshot_path.read_text()) if snapshot_path.exists() and not save_snapshot else None
    df = apply_snapshot(df, snap)
    write_report(df, Path(out_dir))
    if save_snapshot:
        prev = json.loads(snapshot_path.read_text()) if snapshot_path.exists() else {}
        prev.update(snapshot_metrics(df))
        snapshot_path.write_text(json.dumps(prev, indent=2, sort_keys=True))
    if strict and (df.p0 & df.status.isin(["FAIL", "ERROR"])).any():
        return 1
    return 0

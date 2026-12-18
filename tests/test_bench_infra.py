"""R30, R33: infraestructura del banco y snapshot."""
import json

import pandas as pd
from click.testing import CliRunner

from causal_pipeline import cli
from causal_pipeline.benchmarks import level_a, report


def test_report_written(tmp_path):
    res = CliRunner().invoke(cli.main, ["bench", "--level", "A", "--cases", "A13", "--out", str(tmp_path),
                                        "--strict"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "results.csv").exists() and (tmp_path / "report.md").exists()
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert md.splitlines()[2] == "## Dónde falla"
    df = pd.read_csv(tmp_path / "results.csv")
    assert list(df.columns) == report.COLUMNS and (df.status == "PASS").all()


def test_forced_failure_listed(tmp_path, monkeypatch):
    def bad(n_seeds=1):
        return [level_a._cr("A13", "forced_metric", 0.0, 1.0, ">=", 1, notes="forzado por monkeypatch")]
    monkeypatch.setitem(level_a.CASES, "A13", bad)
    code = report.run_bench("A", tmp_path, cases=["A13"], strict=True)
    assert code != 0
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    head = md.split("## Nivel")[0]
    assert "forced_metric" in head and "FAIL" in head


def test_error_case_reported(tmp_path, monkeypatch):
    monkeypatch.setitem(level_a.CASES, "A13", lambda n_seeds=1: 1 / 0)
    report.run_bench("A", tmp_path, cases=["A13"])
    df = pd.read_csv(tmp_path / "results.csv")
    assert df.status.tolist() == ["ERROR"] and "ZeroDivisionError" in df.notes[0]


def test_snapshot_regression(tmp_path):
    df = pd.DataFrame([{"level": "A", "case": "A5", "seed": "n=5", "metric": "skeleton_f1_mean",
                        "value": 0.80, "threshold": 0.7, "comparator": ">=", "status": "PASS",
                        "baseline_best": "", "baseline_value": float("nan"), "runtime_s": 1.0,
                        "notes": "", "p0": True}])
    out = report.apply_snapshot(df, {"A5::skeleton_f1_mean": 0.90})
    assert out.status.iloc[0] == "FAIL" and "REGRESIÓN" in out.notes.iloc[0]
    assert report.apply_snapshot(df, {"A5::skeleton_f1_mean": 0.83}).status.iloc[0] == "PASS"
    snap = tmp_path / "s.json"
    report.run_bench("A", tmp_path / "o1", cases=["A13"], save_snapshot=True, snapshot_path=snap)
    assert isinstance(json.loads(snap.read_text(encoding="utf-8")), dict)


def test_no_network_in_tests():
    import pathlib
    import re
    here = pathlib.Path(__file__).parent
    pat = re.compile(r"requests\.get|url" + "open")
    assert not [p for p in here.rglob("*.py") if pat.search(p.read_text(encoding="utf-8"))]


def test_h10p_no_evaluable_blocks_strict(tmp_path, monkeypatch, capsys):
    """H10′ con < 5 relaciones de clase 1 es NO EVALUABLE y bloquea --strict (nunca NaN que pasa)."""
    from causal_pipeline.benchmarks import level_h2
    recs = [dict(case="Hx", group="g", correct=True, clase=1, latent=False)] * 3
    recs += [dict(case="Hx", group="g", correct=False, clase=3, latent=True)] * 4
    monkeypatch.setattr(level_h2, "EDGES2", [])
    monkeypatch.setattr(level_h2, "_collect_sources", lambda: (list(recs), []))
    code = report.run_bench("H2", tmp_path, cases=["H10p"], strict=True)
    assert code != 0
    df = pd.read_csv(tmp_path / "results.csv")
    assert df.status.tolist() == ["NO_EVALUABLE"]
    assert "BLOQUEA" in capsys.readouterr().err
    # con >= 5 se evalúa de verdad: precisión 5/6 < 0.90 => FAIL, no NaN
    recs += [dict(case="Hx", group="g", correct=True, clase=1, latent=False)] * 2
    recs += [dict(case="Hx", group="g", correct=False, clase=1, latent=True)]
    code = report.run_bench("H2", tmp_path, cases=["H10p"], strict=True)
    df = pd.read_csv(tmp_path / "results.csv").set_index("metric")
    assert code != 0 and df.loc["precision_class1", "status"] == "FAIL"
    assert abs(df.loc["precision_class1", "value"] - 5 / 6) < 1e-9


def _h10p_rows(monkeypatch, recs, bad=()):
    from causal_pipeline.benchmarks import level_h2
    monkeypatch.setattr(level_h2, "_collect_sources", lambda: (list(recs), list(bad)))
    return {r.metric: r for r in level_h2.case_H10p()}


_GOOD = ([dict(case="Hx", clase=1, correct=True, exists=True, latent=False)] * 10
         + [dict(case="Hx", clase=3, correct=False, exists=False, latent=True)] * 10)


def test_h10p_passes_when_evidence_complete(monkeypatch):
    rows = _h10p_rows(monkeypatch, _GOOD)
    assert rows["precision_class1"].status == "PASS"
    assert rows["latent_spurious_frac_in_class1"].status == "PASS"
    assert rows["precision_class1_exists_only"].status == "INFO"
    assert not rows["precision_class1_exists_only"].p0


def test_h10p_source_failure_is_no_evaluable(monkeypatch):
    """IT8b-3 a): si falla cualquier caso de origen, H10′ no se evalúa con lo que quede."""
    rows = _h10p_rows(monkeypatch, _GOOD, bad=["H5"])
    assert [r.status for r in rows.values()] == ["NO_EVALUABLE"]
    assert "H5" in rows["sources_ok"].notes


def test_h10p_without_latent_spurious_is_no_evaluable(monkeypatch):
    """IT8b-3 b): sin espurias por latente la segunda condición no pasa por 0.0."""
    recs = [dict(case="Hx", clase=1, correct=True, exists=True, latent=False)] * 10
    rows = _h10p_rows(monkeypatch, recs)
    assert rows["latent_spurious_frac_in_class1"].status == "NO_EVALUABLE"
    assert rows["precision_class1"].status == "PASS"


def test_h10p_wrong_direction_is_not_correct(monkeypatch):
    """IT8b-3 c): correcta = existe y con la dirección correcta; existencia solo informa."""
    recs = ([dict(case="Hx", clase=1, correct=True, exists=True, latent=False)] * 8
            + [dict(case="Hx", clase=1, correct=False, exists=True, latent=False)] * 2
            + _GOOD[10:])
    rows = _h10p_rows(monkeypatch, recs)
    assert rows["precision_class1"].value == 0.8 and rows["precision_class1"].status == "FAIL"
    assert rows["precision_class1_exists_only"].value == 1.0


def test_record_direction_and_latent_flags():
    """Un par verdadero invertido existe pero no es correcto ni cuenta como espuria por latente."""
    from causal_pipeline.benchmarks import level_h
    h = pd.DataFrame(dict(source=["b", "a"], target=["a", "c"], lag=[1, 1], evidence_level=[0, 0],
                          clase=[1, 1]))
    truth = {("a", "b", 1)}
    ex = level_h.adjacent(h, truth)
    assert ex == [True, False]
    level_h.EDGES.clear()
    level_h._record("t", "g", h, [False, False], latent=[True, True], exists=ex)
    e = level_h.EDGES
    assert (e[0]["exists"], e[0]["correct"], e[0]["latent"]) == (True, False, False)
    assert (e[1]["exists"], e[1]["latent"]) == (False, True)
    level_h.EDGES.clear()


def test_run_cases_marks_sources(monkeypatch):
    from causal_pipeline.benchmarks import level_h, level_h2

    def boom(n):
        raise RuntimeError("x")
    monkeypatch.setitem(level_h.CASES, "H1", boom)
    report.run_cases("H", cases=["H1"])
    assert level_h2.SOURCE_STATUS == {"H1": "error"}


def test_cli_help_without_utf8_mode():
    """IT8b-2: la ayuda (con acentos) no truena con la salida redirigida y sin modo UTF-8."""
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    env["PYTHONUTF8"] = "0"
    for args in (["--help"], ["bench", "--help"]):
        r = subprocess.run([sys.executable, "-m", "causal_pipeline.cli", *args], capture_output=True,
                           env=env, timeout=120)
        assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
        assert "validación".encode("utf-8") in r.stdout or args == ["--help"]


def test_hash_seed_independence(tmp_path):
    """IT8b-8: el generador realista (sets de str) y el conjunto de ajuste de A12 (dowhy) no
    dependen de PYTHONHASHSEED. Se corre en subprocesos con dos semillas de hash."""
    import os
    import subprocess
    import sys
    code = ("import hashlib, warnings; warnings.simplefilter('ignore');"
            "from causal_pipeline.benchmarks import hgen, level_a;"
            "x = hgen.realistic32(0).to_numpy().tobytes();"
            "r = level_a.case_A12(1)[1].value;"
            "print(hashlib.md5(x).hexdigest(), repr(r))")
    outs = []
    for s in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=s)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, env=env, timeout=600)
        assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
        outs.append(r.stdout.strip())
    assert outs[0] == outs[1]


def test_wilson_interval_n01():
    import pytest
    from causal_pipeline.benchmarks.level_h2 import wilson
    lo, hi = wilson(20, 22)
    assert abs(lo - 0.722) < 1e-3 and abs(hi - 0.975) < 1e-3
    assert wilson(0, 0) != wilson(0, 0)  # NaN
    lo, hi = wilson(10, 10)
    assert hi == pytest.approx(1.0) and 0.69 < lo < 0.73


def test_confusion_table_n06(monkeypatch):
    from causal_pipeline.benchmarks import level_h, level_h2
    recs = [dict(case="X", clase=1, correct=True, exists=True, latent=False),
            dict(case="X", clase=4, correct=False, exists=True, latent=False),
            dict(case="X", clase=2, correct=False, exists=False, latent=True),
            dict(case="X", clase=5, correct=False, exists=False, latent=False),
            dict(case="X", clase=1, correct=False, exists=False, latent=True)]
    monkeypatch.setattr(level_h2, "EDGES2", recs)
    monkeypatch.setattr(level_h, "EDGES", [])
    M = level_h2.confusion_table()
    assert M.loc["causal_correcta", 1] == 1 and M.loc["causal_otra_direccion", 4] == 1
    assert M.loc["latente", 2] == 1 and M.loc["latente", 1] == 1 and M.loc["sin_relacion", 5] == 1
    assert int(M.values.sum()) == 5


def test_class5_substate_table_it96(monkeypatch):
    from causal_pipeline.benchmarks import level_h, level_h2
    recs = [dict(case="X", clase=5, correct=True, exists=True, latent=False,
                 subestado_clase5="insufficient_power"),
            dict(case="X", clase=5, correct=False, exists=False, latent=False,
                 subestado_clase5="not_replicated"),
            dict(case="X", clase=3, correct=True, exists=True, latent=False, subestado_clase5=""),
            dict(case="X", clase=5, correct=True, exists=True, latent=False)]
    monkeypatch.setattr(level_h2, "EDGES2", recs)
    monkeypatch.setattr(level_h, "EDGES", [])
    T = level_h2.class5_substate_table()
    assert T.loc["causal_correcta", "insufficient_power"] == 1
    assert T.loc["causal_correcta", "sin_dato"] == 1
    assert T.loc["sin_relacion", "not_replicated"] == 1
    assert int(T.values.sum()) == 3


def test_source_job_keeps_existing_edges(monkeypatch):
    """Revisor IT9: en serie, _source_job no borra las aristas ya registradas."""
    from causal_pipeline.benchmarks import level_h, level_h2
    monkeypatch.setattr(level_h, "EDGES", [{"case": "prev"}])

    def fake(n):
        level_h.EDGES.append({"case": "new"})
        return []
    monkeypatch.setitem(level_h.CASES, "HX", fake)
    res, edges, err = level_h2._source_job("HX")
    assert err is None and edges == [{"case": "new"}]
    assert level_h.EDGES == [{"case": "prev"}]


def test_hh_generators_it102():
    """IT10-2: Z0 es causa de X1…X9 (HH1) o de X1…X6 (HH2); W es reproducible por semilla."""
    import numpy as np
    from causal_pipeline.benchmarks import hgen, level_h2
    df, W = hgen.hetero_common(3)
    assert df.shape == (1000, 10) and (W[0, 1:] != 0).all() and int((W[1:, 1:] != 0).sum()) == 4
    df2, W2 = hgen.nonlin_common(3)
    assert (W2[0, 1:7] != 0).all() and (W2[0, 7:] == 0).all() and int((W2[1:, 1:] != 0).sum()) == 3
    assert np.array_equal(W, hgen.hetero_common(3)[1])
    # IT10-14 (decisión de Luis): HH1 y HH2 entran a H10′
    assert {"HH1", "HH2"} <= set(level_h2.CASES) and {"HH1", "HH2"} <= set(level_h2.H2_SOURCES)


def test_seed_offset_it104(monkeypatch):
    """IT10-4: sin la variable de entorno el banco usa sus semillas de siempre; con offset,
    datos y semilla del pipeline se desplazan juntos."""
    import os
    from causal_pipeline.benchmarks import level_h, level_h2

    if "CAUSAL_BENCH_SEED_OFFSET" not in os.environ:
        assert level_h.SEED_OFFSET == 0
    monkeypatch.setattr(level_h, "SEED_OFFSET", 0)
    assert level_h.sd(3) == 3
    assert level_h2.SPEC_BUILDERS["HH1"](2)[1][2]["seed"] == 1
    monkeypatch.setattr(level_h, "SEED_OFFSET", 100)
    assert level_h.sd(3) == 103
    assert level_h2.SPEC_BUILDERS["HH1"](2)[1] == ("HH1", 1, dict(mode="tabular", seed=101, large=False))


def test_h10p_holdout_pooled_it105(monkeypatch):
    """IT10-5: H10′ junta el bloque estándar con los de semillas nuevas; un bloque que falla
    deja H10′ NO EVALUABLE."""
    from causal_pipeline.benchmarks import level_h2
    hold = ([dict(case="Hx", clase=1, correct=False, exists=False, latent=True, bloque="offset100")] * 3
            + [dict(case="Hx", clase=1, correct=True, exists=True, latent=False, bloque="offset100")] * 7)
    monkeypatch.setattr(level_h2, "HOLDOUT_OFFSETS", (100,))
    monkeypatch.setattr(level_h2, "_holdout_block", lambda off: (list(hold), ""))
    rows = _h10p_rows(monkeypatch, _GOOD)
    assert abs(rows["precision_class1"].value - 17 / 20) < 1e-9
    assert rows["precision_class1"].status == "FAIL"
    assert rows["precision_class1_estandar"].value == 1.0
    assert abs(rows["precision_class1_offset100"].value - 0.7) < 1e-9
    monkeypatch.setattr(level_h2, "_holdout_block", lambda off: ([], "bloque offset 100: falló"))
    rows = _h10p_rows(monkeypatch, _GOOD)
    assert rows["sources_ok"].status == "NO_EVALUABLE"

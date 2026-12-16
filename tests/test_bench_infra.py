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
    monkeypatch.setattr(level_h2, "_h_records", lambda: list(recs))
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

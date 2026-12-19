"""R25: nivel de evidencia honesto y conjuntos de ajuste vacíos."""
import numpy as np
import pandas as pd

from causal_pipeline import cli
from causal_pipeline.estimation import causal_estimators as ce
from causal_pipeline.graph import CausalGraph, Edge
from causal_pipeline.robustness.refutation import EvidenceLevel, assess_evidence_level


def test_no_refutations_caps_level():
    level, msg = assess_evidence_level(has_discovery=True, has_identification=True,
                                       has_estimation=True, refutations_passed=0,
                                       total_refutations=0, triangulation_agrees=True,
                                       external_validation=True)
    assert level == EvidenceLevel.ESTIMATED_UNREFUTED
    assert level.label == "ESTIMADA SIN REFUTAR"
    level2, _ = assess_evidence_level(has_discovery=True, has_identification=False,
                                      has_estimation=True)
    assert level2 == EvidenceLevel.DISCOVERED_STRUCTURE


def test_dowhy_failure_no_silent_all_controls(monkeypatch):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((300, 4)), columns=["T", "Y", "A", "B"])
    dag = CausalGraph(list(df.columns), [Edge("T", "Y"), Edge("A", "T")])
    calls = []
    monkeypatch.setattr(ce, "identify_with_dowhy",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("dowhy roto")))
    monkeypatch.setattr(ce, "estimate_dml", lambda *a, **k: calls.append(a) or None)
    monkeypatch.setattr(ce, "estimate_ols_adjusted", lambda *a, **k: calls.append(a) or None)
    cfg = {"estimand": {"treatment": "T", "outcome": "Y"}, "estimation": {"dml": {}}}
    out = cli.stage_6_7_estimation(df, [dag], cfg)
    assert calls == [] and out["estimates"] == [] and not out["has_identification"]
    assert any("ABORTA" in w for w in out["warnings"])


def test_empty_adjustment_set_valid():
    rng = np.random.default_rng(1)
    n = 2000
    t = rng.standard_normal(n); x = rng.standard_normal(n)
    y = 1.5 * t + 0.7 * x + rng.standard_normal(n)
    df = pd.DataFrame({"T": t, "X": x, "Y": y})
    dag = CausalGraph(list(df.columns), [Edge("T", "Y"), Edge("X", "Y")])
    res = ce.estimate_over_compatible_dags(df, "T", "Y", [dag], list(df.columns), {})
    assert res["n_dags_evaluated"] == 1 and res["adjustment_sets"] == [()]
    assert abs(res["effect_min"] - 1.5) < 0.1 and res["effect_min"] <= res["effect_max"]

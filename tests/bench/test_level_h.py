"""R48: nivel H (marca bench). H1 y H3 con 2 semillas; H4 con 5 (es barato) para sus guardianes."""
import pytest

from causal_pipeline.benchmarks import level_h

pytestmark = pytest.mark.bench


@pytest.mark.parametrize("case,seeds", [("H1", 2), ("H3", 2), ("H4", 5)])
def test_level_h_case(case, seeds):
    rows = level_h.CASES[case](seeds)
    bad = [(r.metric, r.value, r.comparator, r.threshold) for r in rows if r.p0 and r.status != "PASS"]
    assert not bad, f"{case}: {bad}"
    if case == "H4":
        assert any(r.metric.startswith("GUARD_") for r in rows)


@pytest.mark.xfail(strict=True, reason="Pisos originales de R48 para H4: límite conocido del método "
                   "(sin entornos FCI no discrimina; medido 0.13 y AUC 0.50 con 5 semillas, "
                   "review_05 §2). strict=True: si algún día pasan, hay que revisar la decisión.")
def test_H4_original_floors():
    rows = {r.metric: r for r in level_h.CASES["H4"](5)}
    assert rows["latent_pairs_frac_level_le1"].status == "PASS"
    assert rows["auc_level_true_vs_latent"].status == "PASS"

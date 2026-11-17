"""R48: nivel H (marca bench): H1, H3 y H4 con 2 semillas."""
import pytest

from causal_pipeline.benchmarks import level_h

pytestmark = pytest.mark.bench


@pytest.mark.parametrize("case", ["H1", "H3", "H4"])
def test_level_h_case(case):
    rows = level_h.CASES[case](2)
    bad = [(r.metric, r.value, r.comparator, r.threshold) for r in rows if r.p0 and r.status != "PASS"]
    assert not bad, f"{case}: {bad}"

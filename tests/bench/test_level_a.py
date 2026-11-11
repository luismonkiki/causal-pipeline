"""R31: Nivel A del banco (marca bench). Un test por caso."""
import pytest

from causal_pipeline.benchmarks.level_a import CASES, DEFAULT_SEEDS

pytestmark = pytest.mark.bench


def _run(case):
    rows = CASES[case](DEFAULT_SEEDS.get(case, 5))
    bad = [(r.metric, r.value, r.comparator, r.threshold, r.status) for r in rows if r.status != "PASS"]
    assert not bad, f"{case}: {bad}"


def test_A1(): _run("A1")
def test_A2(): _run("A2")
def test_A3(): _run("A3")
def test_A4(): _run("A4")
def test_A5(): _run("A5")
def test_A6(): _run("A6")
def test_A6b(): _run("A6b")
def test_A7(): _run("A7")
def test_A8(): _run("A8")
def test_A9(): _run("A9")
def test_A10(): _run("A10")
def test_A11(): _run("A11")
def test_A12(): _run("A12")
def test_A13(): _run("A13")
def test_A14(): _run("A14")

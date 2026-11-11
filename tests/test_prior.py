"""R15: conocimiento previo efectivo."""
import numpy as np
import pandas as pd
import pytest

from causal_pipeline import PriorKnowledge, discover


@pytest.fixture(scope="module")
def chain():
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.standard_normal(n); y = 0.8 * x + rng.standard_normal(n); z = 0.8 * y + rng.standard_normal(n)
    return pd.DataFrame({"X": x, "Y": y, "Z": z})


def _cons(r):
    return r.edges[r.edges.in_consensus]


def test_forbidden(chain):
    r = discover(chain, prior=PriorKnowledge(forbidden=[("X", "Y")]), n_bootstrap=5)
    c = _cons(r)
    assert not ((c.source == "X") & (c.target == "Y") & (c.edge_type == "-->")).any()


def test_required(chain):
    r = discover(chain, prior=PriorKnowledge(required=[("Z", "X")]), n_bootstrap=5)
    row = r.edges[(r.edges.source == "Z") & (r.edges.target == "X")]
    assert len(row) == 1 and row.iloc[0].prior_status == "required" and row.iloc[0].edge_type == "-->"
    assert row.iloc[0].in_consensus


def test_tiers(chain):
    r = discover(chain, prior=PriorKnowledge(tiers=[["Z"], ["X", "Y"]]), n_bootstrap=5)
    c = _cons(r)
    bad = c[(c.lag == 0) & (c.target == "Z") & c.source.isin(["X", "Y"])]
    assert bad.empty


def test_unknown_name(chain):
    with pytest.raises(ValueError):
        discover(chain, prior=PriorKnowledge(forbidden=[("X", "nope")]))


def test_prior_translations():
    pk = PriorKnowledge(forbidden=[("a", "b")], tiers=[["c"], ["a", "b"]])
    names = ["a", "b", "c"]
    M = pk.to_lingam_matrix(names)
    assert M[1, 0] == 0 and M[2, 0] == 0 and M[2, 1] == 0
    la = pk.to_link_assumptions(names, 1)
    assert (0, 0) not in la[1] or la[1][(0, 0)] == "<?-"
    assert la[2].get((0, 0)) == "<?-"  # a no causa a c en lag 0
    bk = pk.to_background_knowledge(names)
    from causallearn.graph.GraphNode import GraphNode
    assert bk.is_forbidden(GraphNode("a"), GraphNode("b"))


def test_prior_from_config():
    pk = PriorKnowledge.from_config({"prior_knowledge": {
        "forbidden_edges": [["a", "b"]], "required_edges": [["b", "c"]], "tier_ordering": [["a"], ["b"]]}})
    assert pk.forbidden == [("a", "b")] and pk.required == [("b", "c")] and pk.tiers == [["a"], ["b"]]


def test_cli_prior_reaches_discover(tmp_path, monkeypatch):
    import yaml
    from click.testing import CliRunner
    from causal_pipeline import cli
    import causal_pipeline.api as api

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((200, 3)), columns=["A", "B", "C"])
    data = tmp_path / "d.csv"; df.to_csv(data, index=False)
    cfg = {"prior_knowledge": {"forbidden_edges": [["A", "B"]], "tier_ordering": [["C"], ["A", "B"]]}}
    cfgp = tmp_path / "c.yaml"; cfgp.write_text(yaml.safe_dump(cfg))
    seen = {}
    real = api.discover

    def spy(data, **kw):
        seen["prior"] = kw.get("prior")
        return real(data, **{**kw, "n_bootstrap": 0, "algorithms": ["pc"]})
    monkeypatch.setattr(api, "discover", spy)
    res = CliRunner().invoke(cli.main, ["discover", str(data), "--config", str(cfgp),
                                        "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert seen["prior"].forbidden == [("A", "B")]
    assert seen["prior"].tiers == [["C"], ["A", "B"]]

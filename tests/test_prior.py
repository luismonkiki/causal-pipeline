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


@pytest.fixture(scope="module")
def collider():
    rng = np.random.default_rng(0)
    n = 2000
    x, y = rng.standard_normal((2, n))
    z = 0.8 * x + 0.8 * y + rng.standard_normal(n)
    return pd.DataFrame({"X": x, "Y": y, "Z": z})


def _cons(r):
    return r.edges[r.edges.in_consensus]


def _has(df, s, t):
    return bool(((df.source == s) & (df.target == t) & (df.edge_type == "-->") & (df.lag == 0)).any())


def test_forbidden(collider):
    base = discover(collider, n_bootstrap=5)
    assert _has(_cons(base), "X", "Z")  # sin prior la arista sale orientada
    r = discover(collider, prior=PriorKnowledge(forbidden=[("X", "Z")]), n_bootstrap=5)
    assert not _has(_cons(r), "X", "Z")
    row = r.edges[(r.edges.source == "X") & (r.edges.target == "Z")]
    assert len(row) == 1 and row.iloc[0].prior_status == "forbidden"
    assert any("X-->Z" in w and "forbidden" in w for w in r.warnings)
    assert r.per_algorithm["pc"].edge("X", "Z") is None or \
        r.per_algorithm["pc"].edge("X", "Z").source != "X" or \
        r.per_algorithm["pc"].edge("X", "Z").edge_type != "-->"


def test_tiers(collider):
    base = discover(collider, n_bootstrap=5)
    assert _has(_cons(base), "X", "Z") and _has(_cons(base), "Y", "Z")
    r = discover(collider, prior=PriorKnowledge(tiers=[["Z"], ["X", "Y"]]), n_bootstrap=5)
    c = _cons(r)
    assert c[(c.lag == 0) & (c.target == "Z") & c.source.isin(["X", "Y"]) & (c.edge_type == "-->")].empty
    viol = r.edges[(r.edges.target == "Z") & r.edges.source.isin(["X", "Y"])]
    assert len(viol) == 2 and (viol.prior_status == "tier_violation").all()
    assert sum("tier_violation" in w for w in r.warnings) == 2
    pc = r.per_algorithm["pc"]
    for a in ("X", "Y"):
        e = pc.edge(a, "Z")
        assert e is None or not (e.edge_type == "-->" and e.source == a)


def test_required_cycle_raises(chain):
    with pytest.raises(ValueError, match="ciclo"):
        discover(chain, prior=PriorKnowledge(required=[("X", "Y"), ("Y", "Z"), ("Z", "X")]))


def test_required(chain):
    r = discover(chain, prior=PriorKnowledge(required=[("Z", "X")]), n_bootstrap=5)
    row = r.edges[(r.edges.source == "Z") & (r.edges.target == "X")]
    assert len(row) == 1 and row.iloc[0].prior_status == "required" and row.iloc[0].edge_type == "-->"
    assert row.iloc[0].in_consensus


def test_tiers_chain_undirected(chain):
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
    cfgp = tmp_path / "c.yaml"; cfgp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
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

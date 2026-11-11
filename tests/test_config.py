"""R26: CLI sin KeyError y configuración sin claves fantasma."""
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from causal_pipeline import cli
from causal_pipeline.config import load_config, validate

ROOT = Path(__file__).resolve().parents[1]


def test_default_yaml_no_ghost_keys():
    assert validate(load_config(ROOT / "configs/default.yaml")) == []
    assert validate(load_config(ROOT / "configs/demo_synthetic.yaml")) == []
    assert validate({"identification": {"strategies": ["iv"]}}) == ["identification"]


def test_run_default_exits_2_without_keyerror(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(cli.main, ["run", str(ROOT / "configs/default.yaml")])
    assert res.exit_code == 2
    assert "estimand.treatment 'policy_rate_shock' no está en las columnas" in res.output
    assert not isinstance(res.exception, KeyError)


def test_cli_discover_writes(tmp_path):
    from causal_pipeline.simulation.dgp import generate_static_dgp
    p = tmp_path / "d.csv"
    generate_static_dgp(n=300, p=5, seed=0).data.to_csv(p, index=False)
    out = tmp_path / "out"
    res = CliRunner().invoke(cli.main, ["discover", str(p), "--mode", "tabular", "--out", str(out),
                                        "--n-bootstrap", "2", "--algorithms", "pc,ges"])
    assert res.exit_code == 0, res.output
    assert (out / "edges.csv").exists() and (out / "result.json").exists()
    assert len(pd.read_csv(out / "edges.csv")) > 0


def test_discover_kwargs_mapping():
    from causal_pipeline.discovery.ensemble import discover_kwargs_from_config
    cfg = {"discovery": {"ensemble": {"min_agreement": 0.7, "bootstrap_repetitions": 12},
                         "timeseries_algorithms": {"pcmciplus": {}, "bagged_pcmciplus": {"n_bootstrap": 9}}},
           "prior_knowledge": {"forbidden_edges": [["a", "b"]]}}
    kw = discover_kwargs_from_config(cfg, "timeseries")
    assert kw["min_stability"] == 0.7 and kw["n_bootstrap"] == 9 and kw["algorithms"] == ["pcmciplus"]
    assert kw["prior"].forbidden == [("a", "b")]
    assert discover_kwargs_from_config(cfg, "tabular")["n_bootstrap"] == 12

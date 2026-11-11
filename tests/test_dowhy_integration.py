"""R2: identificación con DoWhy sobre el DAG verdadero."""
from causal_pipeline.estimation.causal_estimators import (estimate_over_compatible_dags,
                                                          identify_with_dowhy)
from causal_pipeline.graph import CausalGraph, Edge
from causal_pipeline.simulation.dgp import generate_bad_controls_dgp

DML_FAST = {"dml": {"n_folds": 2, "n_rep": 1,
                    "learners": {"ml_l": ["elastic_net"], "ml_m": ["elastic_net"]}}}


def bad_controls_dag(names):
    return CausalGraph(names, [Edge(a, b) for a, b in
                               [("C", "T"), ("C", "Y"), ("T", "M"), ("M", "Y"), ("T", "Y"), ("T", "K")]])


def test_identify_bad_controls_true_dag():
    r = generate_bad_controls_dgp(n=20_000, seed=0)
    dag = bad_controls_dag(list(r.data.columns))
    out = identify_with_dowhy(r.data, "T", "Y", graph=dag)
    assert set(out["backdoor_vars"]) == {"C"}
    res = estimate_over_compatible_dags(r.data, "T", "Y", [dag], list(r.data.columns), DML_FAST)
    assert abs(res["effect_mean"] - 1.62) < 0.1

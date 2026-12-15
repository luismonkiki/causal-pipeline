"""R42–R43: nivel de evidencia ordinal y banderas."""
import numpy as np
import pandas as pd
import pytest

from causal_pipeline import generate_hypotheses
from causal_pipeline.hypotheses import CAPS, PENALTIES, evidence_level

BASE4 = dict(stable=True, replicated=True, shift_ok=True, lead_fail=False,
             invariance_status="invariante", icp_parent=np.nan)


@pytest.mark.parametrize("kw,flags,expected", [
    (dict(stable=False), [], 0),
    (dict(replicated=False), [], 1),
    (dict(shift_ok=False), [], 1),
    (dict(lead_fail=True), [], 2),
    (dict(invariance_status="sin_entornos"), [], 3),
    (dict(invariance_status="no_informativo"), [], 3),
    (dict(invariance_status="insuficiente"), [], 3),
    (dict(icp_parent=False), [], 3),
    (dict(icp_parent=True), [], 4),
    ({}, [], 4),
    ({}, ["deterministic"], 0),
    ({}, ["prior_violation"], 0),
    ({}, ["bidireccional_pag"], 1),
    ({}, ["no_invariante"], 2),
    ({}, ["confirmacion_insuficiente"], 1),
    ({}, ["posible_confusor"], 3),
    ({}, ["posible_confusor", "desacuerdo_mitades"], 3),  # VALF-2: desacuerdo solo informa
    ({}, ["no_invariante", "posible_confusor"], 1),
    ({}, ["bidireccional_pag", "estacionalidad_comun", "entornos_estimados"], 0),
    ({}, ["retroalimentacion_o_confusor", "agregacion_temporal_posible"], 4),
    (dict(invariance_status="sin_entornos"), ["desacuerdo_mitades"], 3),
])
def test_ladder_table(kw, flags, expected):
    lvl, why = evidence_level(**{**BASE4, **kw}, flags=flags)
    assert lvl == expected, why


@pytest.mark.parametrize("flag", list(CAPS) + list(PENALTIES))
def test_flags_apply(flag):
    lvl, why = evidence_level(**BASE4, flags=[flag])
    exp = CAPS[flag] if flag in CAPS else 3
    assert lvl == exp and flag in why


def test_no_env_max3_and_reasons():
    rng = np.random.default_rng(0)
    n = 1500
    X = rng.standard_normal((n, 4))
    X[:, 1] += 0.8 * X[:, 0]; X[:, 2] += 0.8 * X[:, 1] + 0.6 * X[:, 3]
    r = generate_hypotheses(pd.DataFrame(X, columns=list("ABCD")), n_bootstrap=3,
                            algorithms=["pc", "ges"], latent_check=False)
    h = r.hypotheses
    assert len(h) and (h.evidence_level <= 3).all()
    assert (h.evidence_reasons.str.len() > 0).all()
    assert h["flags"].notna().all()

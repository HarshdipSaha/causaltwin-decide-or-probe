import numpy as np
import pytest

from causaltwin.engine import CFG, decide


@pytest.fixture(autouse=True)
def margin(monkeypatch):
    monkeypatch.setitem(CFG, "margin", 0.25)


CANDS = [("u_chw", 1.0, 1.0), ("u_chw", 1.3, 1.3)]


def test_margin_reports_risk_of_returned_action():
    p = np.array([[0.8, 0.01, 0.015], [0.7, 0.02, 0.005]])
    d = decide([None, None], [0.5, 0.5], p, CANDS)
    assert d.fix == CANDS[1]
    assert d.p_weighted == pytest.approx(0.01)
    assert d.p_worst == pytest.approx(0.015)


@pytest.mark.parametrize("upgraded", [[0.04, 0.04], [0.0, 0.06], [0.06, 0.0]])
def test_unsafe_margin_keeps_validated_action(upgraded):
    p = np.array([[0.8, 0.01, upgraded[0]], [0.8, 0.01, upgraded[1]]])
    d = decide([None, None], [0.9, 0.1], p, CANDS)
    assert d.kind == "DECIDE"
    assert d.fix == CANDS[0]
    assert d.p_weighted == pytest.approx(0.01)


def test_margin_must_also_pass_no_harm_check():
    p = np.array([[0.0, 0.0, 0.04]])
    d = decide([None], [1.0], p, CANDS, max_weighted=0.1, max_worst=0.1, no_harm=0.02)
    assert d.fix == CANDS[0]


def test_diffuse_weights_still_enforce_no_harm():
    p = np.tile([0.0, 0.04], (25, 1))
    d = decide([None] * 25, np.full(25, 0.04), p, CANDS[:1],
               max_weighted=0.1, max_worst=0.1, no_harm=0.02)
    assert d.kind != "DECIDE"


def test_small_weight_worlds_still_count_towards_weighted_risk():
    p = np.array([[0.8, 0.0], [0.8, 1.0]])
    d = decide([None, None], [0.96, 0.04], p, CANDS[:1])
    assert d.kind == "UNVERIFIED"
    assert d.p_weighted == pytest.approx(0.04)


def test_nonfinite_forecast_cannot_be_treated_as_zero_failure_risk():
    from causaltwin.engine import fail_prob
    with pytest.raises(ValueError,match='finite'):
        fail_prob(np.full((1,2,3,9),np.nan))


@pytest.mark.parametrize('value',[np.nan,np.inf,-0.1,1.1])
def test_invalid_risk_cannot_produce_a_recommendation(value):
    with pytest.raises(ValueError):
        decide([None],[1.0],np.array([[.8,value]]),CANDS[:1])

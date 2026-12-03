import numpy as np

from causaltwin.engine import fix_candidates, orientations


def test_thermal_incident_defaults_do_not_reduce_cooling():
    assert all(c[1] > 0 for c in fix_candidates(None))
    assert any(c[1] < 0 for c in fix_candidates(None, sign_both=True))


def test_orientation_order_does_not_depend_on_input_set_iteration():
    edges = [frozenset((("s_chw",0),("u_chw",0))),frozenset((("s_air",0),("u_air",0)))]
    a=orientations(set(),edges,rng=np.random.default_rng(3))
    b=orientations(set(),list(reversed(edges)),rng=np.random.default_rng(3))
    assert a == b

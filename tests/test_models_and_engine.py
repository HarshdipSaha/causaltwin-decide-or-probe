import numpy as np

from causaltwin import guard, notes
from causaltwin.engine import (MAINT_KEYS, World, normalise, orientations, reweight_from_matrix)
from causaltwin.plant import NODES, make_scenario


def test_pi_sums_to_one_for_every_reader_path():
    for pt, pd_ in [({"pump": 1.0}, 0.95), ({"none_or_unclear": 1.0}, 0.9), ({"chiller": 0.3, "fan": 0.7}, 0.2)]:
        pi = notes._pi_from_probs(pt, pd_)
        assert abs(sum(pi.values()) - 1) < 1e-9
        assert set(pi) == set(NODES + ["none"])


def test_keyword_reader_unclear_goes_uniformish():
    pi = notes.read_keyword("Routine visit.")
    assert max(pi.values()) < 0.5


def test_uniform_pi_matches_no_note_ordering():
    worlds = [World(f"E{i}", "ext", {}, [], 1.0 / 3) for i in range(3)]
    S = np.array([[-10.0] * len(MAINT_KEYS), [-12.0] * len(MAINT_KEYS), [-11.0] * len(MAINT_KEYS)])
    uni = {k: 1 / len(MAINT_KEYS) for k in MAINT_KEYS}
    w = reweight_from_matrix(worlds, S, uni, temper=0.05)
    assert np.argmax(w) == 0 and abs(w.sum() - 1) < 1e-9


def test_wrong_note_cannot_zero_a_world():
    worlds = [World(f"E{i}", "ext", {}, [], 0.5) for i in range(2)]
    S = np.zeros((2, len(MAINT_KEYS)))
    S[1, :] = -400.0                                   # world 1 fits terribly under every target
    S[1, MAINT_KEYS.index("s_chw")] = 0.0              # except the one a wrong note points to
    pi = {k: 0.0 for k in MAINT_KEYS}; pi["s_pump"] = 1.0
    w = reweight_from_matrix(worlds, S, pi, temper=0.05)
    assert w[1] > 0                                    # floor keeps it alive


def test_guard_fails_closed(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")
    monkeypatch.setattr(guard, "jev_ask", boom)
    veto, p = guard.vetoed("u_chw", ["No changes during audit."])
    assert veto and p == 1.0


def test_orientations_are_acyclic_and_nonempty():
    und = {frozenset((("s_chw", 0), ("u_chw", 0))), frozenset((("s_air", 0), ("u_air", 0)))}
    outs = orientations(set(), und)
    assert len(outs) == 4


def test_scenario_is_deterministic_and_calibrated():
    a, b = make_scenario(3), make_scenario(3)
    assert a.ok and np.allclose(a.df["rk"].values, b.df["rk"].values)
    assert 0.6 <= a.p_fail_nothing <= 0.97
    assert normalise(np.array([0.0, -1.0])).sum() == 1.0 or abs(normalise(np.array([0.0, -1.0])).sum() - 1) < 1e-12

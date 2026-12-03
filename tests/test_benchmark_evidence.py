from types import SimpleNamespace

import numpy as np

from causaltwin import pipeline
from causaltwin.bench import summarise


def test_map_selects_best_supported_extension_without_hidden_truth(monkeypatch):
    worlds = [SimpleNamespace(kind="ext", weight=0.1), SimpleNamespace(kind="latent", weight=0.7),
              SimpleNamespace(kind="ext", weight=0.2)]
    prep = SimpleNamespace(worlds=worlds, A=np.zeros((4, 9)), sc=SimpleNamespace(hist=np.zeros((1, 4, 9))))
    selected = []
    def matrix(ws, *args, **kwargs):
        selected.extend(ws)
        return np.zeros((1, len(pipeline.CANDS) + 1))
    monkeypatch.setattr(pipeline, "pfail_matrix", matrix)
    monkeypatch.setattr(pipeline, "_result", lambda *args, **kwargs: {})
    pipeline.single_policy(prep, 3, "single_map")
    assert selected == [worlds[2]]


def test_summary_separates_verification_best_guess_and_abstention():
    rows = []
    for kind, fix in [("DECIDE", ["u_chw", 1]), ("UNVERIFIED", ["u_air", 2]), ("ABSTAIN", None)]:
        rows.append(dict(policy="p", seed=len(rows), kind=kind, fix=fix, fix_cost=1 if fix else 0,
                         success=kind == "DECIDE", harm=False, p_fail=0.1, total_cost=1,
                         probe_min=0, failed_probe=False))
    s = summarise([dict(oracle_feasible=True, rows=rows)], ["p"])["p"]
    assert s["verified_n"] == s["best_guess_n"] == s["abstain_n"] == 1
    assert s["verified_coverage"] == 1 / 3
    assert s["action_coverage"] == 2 / 3
    assert s["fix_cost"] == 2 / 3

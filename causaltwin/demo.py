"""Single-incident walkthrough used by the Streamlit app: runs the whole pipeline once and returns plain data."""
from __future__ import annotations

import numpy as np

from . import notes as N
from .engine import CFG, TAU, decide, pfail_matrix
from .pipeline import CANDS, prepare, robust_policy
from .plant import HORIZON, IDX, LEVERS, NODES, SENSOR, make_scenario


def run_case(seed: int, with_notes: bool = True, reader: str = "jev"):
    sc = make_scenario(seed)
    if not sc.ok:
        return {"ok": False, "reason": f"incident not dangerous enough (p={sc.p_fail_nothing:.2f})"}
    prep = prepare(sc, seed)
    A = prep.A
    tgt = sc.params.maint["target"]
    note_text, style = N.write_note(seed, tgt)
    pis = {"jev": N.read_jev, "keyword": N.read_keyword, "groq": N.read_groq}
    pi = pis[reader](note_text) if with_notes else None
    res = robust_policy(prep, seed, "dop", "evsi", pi=pi)
    W0 = np.array([w.weight for w in prep.worlds])
    P = pfail_matrix(prep.worlds, A[-TAU:], CANDS, HORIZON, seed=seed)
    fix = res["fix"]
    j = None
    if fix:
        j = next(i for i, c in enumerate(CANDS) if c[0] == fix[0] and abs(c[1] - fix[1]) < 0.011)
    worlds = []
    for k, w in enumerate(prep.worlds):
        flips = []
        for lv in LEVERS:
            s = SENSOR[lv]
            if (s, lv) in w.edges0():
                flips.append(f"{s} -> {lv}")
            elif (lv, s) in w.edges0():
                flips.append(f"{lv} -> {s}")
        worlds.append({"name": w.name, "kind": w.kind, "prior": float(W0[k]), "p_nothing": float(P[k, 0]),
                       "p_fix": float(P[k, j + 1]) if j is not None else None, "lever_links": flips})
    d = {"kind": res["kind"], "p_weighted": 0.0, "p_worst": res.get("p_worst", 1.0), "k_ok": res.get("k_ok", 0),
         "n_worlds": res.get("n_worlds", len(prep.worlds)),
         "fix_text": ("No fix" if not fix else f"Raise {fix[0]} cooling effort by {fix[1]:.2f} units"
                      if fix[1] > 0 else f"Lower {fix[0]} cooling effort by {abs(fix[1]):.2f} units")}
    if j is not None:
        d["p_weighted"] = float((W0 @ P[:, j + 1]))
    df = sc.df
    tail = df.iloc[-90:]
    return {"ok": True, "seed": seed, "result": res, "worlds": worlds, "decision": d, "p_nothing": sc.p_fail_nothing,
            "probes": res.get("trace", []) and [t for t in res.get("trace", [])][:-1], "note_text": note_text,
            "note_style": style, "note_target": tgt, "pi": pi, "timeline": tail[NODES].reset_index(drop=True),
            "ambiguity": sc.params.ambiguity, "n_probes": res["n_probes"], "probe_min": res["probe_min"]}

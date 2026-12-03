"""Build key-free interactive replays from corrected, frozen benchmark incidents."""
import numpy as np

from .engine import CFG, MIN_WORLD_WEIGHT, TAU, fail_prob, forced_for, rollout_world
from .pipeline import CANDS, eval_fix, prepare_cached
from .plant import HORIZON, IDX, LEVERS, NODES, SENSOR


def pick_examples(results):
    eligible = [r for r in results if r.get("oracle_feasible")]
    def robust(r):
        return next(x for x in r["rows"] if x["policy"] == "zero_probe_robust")
    rules = [("Successful recommendation", lambda x: x["kind"] == "DECIDE" and x["success"]),
             ("Uncertain best guess", lambda x: x["kind"] == "UNVERIFIED"),
             ("Failed recommendation", lambda x: x["kind"] == "DECIDE" and not x["success"])]
    chosen = []
    for label, rule in rules:
        match = next((r for r in eligible if rule(robust(r))), None)
        if match is None:
            raise ValueError(f"No example for {label}; do not mislabel another case.")
        chosen.append((label, match))
    return chosen


def build_replay(label, run):
    seed = run["seed"]
    prep = prepare_cached(seed)
    W = np.array([w.weight for w in prep.worlds])
    base = {lv: float(prep.A[-1, IDX[lv]]) for lv in LEVERS}
    forced = forced_for(CANDS, base)
    risks, means, worlds = [], [], []
    variables = ["rk", "s_chw", "s_pump", "s_air"]
    for w in prep.worlds:
        trajectories = rollout_world(w, prep.A[-TAU:], HORIZON, forced, CFG["M"], seed, len(CANDS) + 1)
        risks.append(fail_prob(trajectories))
        means.append(trajectories.mean(axis=1)[..., [IDX[v] for v in variables]])
        links = []
        for lv in LEVERS:
            sn = SENSOR[lv]
            if (sn, lv) in w.edges0():
                links.append(f"{sn} → {lv}")
            elif (lv, sn) in w.edges0():
                links.append(f"{lv} → {sn}")
        worlds.append({"name": w.name, "weight": float(w.weight), "links": links,
                       "checked": bool(w.weight >= MIN_WORLD_WEIGHT)})
    if not any(w["checked"] for w in worlds):
        for w in worlds:
            w["checked"] = True
    P, means = np.array(risks), np.array(means)
    expected = np.einsum("w,wctv->ctv", W, means)
    checked = np.array([w["checked"] for w in worlds])
    actions = []
    for i, cand in enumerate([None] + CANDS):
        truth = eval_fix(prep.sc, prep.sc.hist, cand, HORIZON, seed)
        actions.append({"fix": list(cand) if cand else None, "risk": float(W @ P[:, i]),
            "worst": float(P[checked, i].max()), "world_risks": P[:, i].tolist(),
            "forecast": {v: expected[i, :, k].round(4).tolist() for k, v in enumerate(variables)},
            "rack_world_mean_min": means[:, i, :, 0].min(axis=0).round(4).tolist(),
            "rack_world_mean_max": means[:, i, :, 0].max(axis=0).round(4).tolist(),
            "true_risk": truth, "success": truth <= .15,
            "harm": truth > float(run["rows"][0]["p_nothing"]) + .05})
    recommendation = next(x for x in run["rows"] if x["policy"] == "zero_probe_robust")
    return {"seed": seed, "label": label, "ambiguity": run["amb"], "variables": variables,
            "worlds": worlds, "actions": actions, "recommendation": recommendation,
            "policies": run["rows"], "cfg": dict(CFG), "min_world_weight": MIN_WORLD_WEIGHT,
            "timeline": {v: prep.A[-90:, IDX[v]].round(4).tolist() for v in NODES}}

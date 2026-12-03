"""Per-scenario pipeline and the decision policies compared in CausalTwin-Bench.

Every policy is scored by applying its fix to the hidden plant (Monte Carlo, common random numbers).
Probes are applied to the plant too, so they consume real minutes and can fail the rack.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .engine import (CFG, RANGE, TAU, World, apply_posterior, build_worlds, decide, discover, evsi_scores, fix_candidates,
                     maintenance_matrix, oracle_graph, pfail_matrix, probe_candidates, reweight_from_matrix)
from .plant import FAIL_DEV, HORIZON, IDX, LEVER_COST, LEVERS, NODES, Scenario, make_scenario

PROBE_BUDGET_MIN = 10
MAX_PROBES = 3
CANDS = fix_candidates(None)
OK_P = 0.15            # "fix success" threshold on the true plant


# ---------------------------------------------------------------------------------------------- prep
@dataclass
class Prepared:
    sc: Scenario
    A: np.ndarray
    dep: np.ndarray
    worlds: list
    t_maint: int
    graph: dict = field(default_factory=dict)
    maint_S: np.ndarray | None = None


def discover_stable(df, n_sub=3, tau_max=1):
    """Full-data PCMCI+ plus sub-window runs; an orientation is kept only if all runs that contain the edge agree."""
    d, u, lag = discover(df, tau_max=tau_max)
    runs = [(d, u)]
    n = len(df)
    for k in range(n_sub):
        lo = int((n - 1000) * k / max(n_sub - 1, 1)) if n > 1000 else 0
        dd, uu, _ = discover(df.iloc[lo: lo + 1000], tau_max=tau_max)
        runs.append((dd, uu))
    directed, undirected = set(), {frozenset(e) for e in u}
    for (a, b) in d:
        votes_f, votes_r, seen = 0, 0, 0
        for (dd, uu) in runs:
            if (a, b) in dd: votes_f += 1; seen += 1
            elif (b, a) in dd: votes_r += 1; seen += 1
            elif frozenset((a, b)) in uu: seen += 1
        if votes_f >= 0.8 * len(runs) and votes_r == 0:
            directed.add((a, b))
        else:
            undirected.add(frozenset((a, b)))
    return directed, undirected, lag


def prepare_cached(seed: int, use_oracle=False):
    import pickle
    from pathlib import Path
    # Prior caches used unordered graph enumeration and must not silently survive this change.
    f = Path(__file__).resolve().parent.parent / "results" / "cache_prep" / f"{seed}_{int(use_oracle)}_ordered1.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    sc = make_scenario(seed)
    if not sc.ok:
        return None
    prep = prepare(sc, seed, use_oracle=use_oracle)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(prep))
    return prep


def prepare(sc: Scenario, seed: int, use_oracle=False, stable=True) -> Prepared:
    df = sc.df
    A = df[NODES].values.astype(float)
    dep = df["ev_deploy"].values.astype(float)
    tm = sc.params.maint["t"]
    if use_oracle:
        d, u, lag = oracle_graph(sc.params)
    else:
        d, u, lag = discover_stable(df) if stable else discover(df, tau_max=1)
    pre = np.arange(150, tm)
    post = np.arange(tm + 60, len(df))
    worlds = build_worlds(d, u, lag, A, dep, pre, post, seed=seed)
    return Prepared(sc, A, dep, worlds, tm, {"directed": d, "undirected": u, "lag": lag})


# ------------------------------------------------------------------------------------- plant helpers
def plant_state(sc: Scenario):
    return sc.hist.copy()


def base_levels(hist):
    return {lv: float(hist[0, -1, IDX[lv]]) for lv in LEVERS}


def eval_fix(sc, hist, fix, h_rem, seed, K=160):
    """True failure probability on the hidden plant if `fix` (lever, delta, cost) is applied now."""
    if h_rem <= 0:
        return 1.0
    forced = None
    if fix is not None:
        lv, d, _ = fix
        forced = {lv: base_levels(hist)[lv] + d}
    return sc.plant.p_fail(hist, h_rem, K, seed + 5, forced=forced)


def run_probe_on_plant(sc, hist, probe, seed, k):
    lv, step, dur = probe
    forced = {lv: base_levels(hist)[lv] + step}
    rng = np.random.default_rng(seed * 100 + 17 + k)
    traj, h2 = sc.plant.rollout(hist, dur, 1, rng, forced=forced)
    rows = traj[0]
    failed = bool((rows[:, 8] > FAIL_DEV).any())
    return rows[:, :9], h2, failed


def oracle_fix(sc, seed, K=96):
    base = base_levels(sc.hist)
    best = None
    for (lv, d, c) in CANDS:
        pf = sc.plant.p_fail(sc.hist, HORIZON, K, seed + 5, forced={lv: base[lv] + d})
        if pf <= 0.10 and (best is None or c < best[2]):
            best = (lv, d, c, pf)
    return best


# ------------------------------------------------------------------------------------------ policies
def _result(prep, name, seed, fix, kind, hist, elapsed, probes, failed_probe, cost_probe, extra=None):
    sc = prep.sc
    h_rem = HORIZON - elapsed
    pf = 1.0 if failed_probe else eval_fix(sc, hist, fix, h_rem, seed)
    pf0 = eval_fix(sc, sc.hist, None, HORIZON, seed)
    fix_cost = fix[2] if fix else 0.0
    out = {"policy": name, "seed": seed, "amb": sc.params.ambiguity, "kind": kind,
           "fix": None if fix is None else (fix[0], round(float(fix[1]), 2)), "fix_cost": fix_cost,
           "probe_min": sum(p[2] for p in probes), "n_probes": len(probes), "probe_cost": cost_probe,
           "failed_probe": failed_probe, "p_fail": pf, "p_nothing": pf0,
           "success": (not failed_probe) and pf <= OK_P, "harm": pf > pf0 + 0.05, "total_cost": fix_cost + cost_probe}
    if extra:
        out.update(extra)
    return out


def _probe_cost(probe):
    lv, step, dur = probe
    return 0.04 * dur + 0.02 * abs(step) * LEVER_COST[lv] * dur


def robust_policy(prep, seed, name="dop", probes_mode="evsi", pi=None, weights0=None, max_probes=MAX_PROBES, cands=None):
    """Worlds -> (optional note reweight) -> decide, else probe (EVSI or random) -> decide."""
    started = perf_counter()
    cands = CANDS if cands is None else cands
    sc = prep.sc
    worlds = prep.worlds
    W = np.array([w.weight for w in worlds]) if weights0 is None else np.asarray(weights0, float)
    if pi is not None:
        if prep.maint_S is None:
            prep.maint_S = maintenance_matrix(worlds, prep.A, prep.dep, prep.t_maint)
        W = reweight_from_matrix(worlds, prep.maint_S, pi)
    A = prep.A.copy()
    hist = plant_state(sc)
    elapsed, probes, failed, pcost = 0, [], False, 0.0
    rng = np.random.default_rng(seed + 4242)
    trace = []
    dec = None
    p_model_nothing = None
    for k in range(max_probes + 1):
        h_rem = HORIZON - elapsed
        P = pfail_matrix(worlds, A[-TAU:], cands, h_rem, seed=seed)
        dec = decide(worlds, W, P, cands)
        if p_model_nothing is None:
            p_model_nothing = float(W @ P[:, 0])
        trace.append({"weights": W.round(3).tolist(), "decision": dec.kind})
        if dec.kind == "DECIDE" or k == max_probes:
            break
        left = PROBE_BUDGET_MIN - elapsed
        if probes_mode == "none" or left < 2:
            break
        if probes_mode == "evsi":
            sc_list = evsi_scores(worlds, W, A[-TAU:], cands, P, h_rem, seed=seed)
            ok = [s for s in sc_list if not s["unsafe"] and s["probe"][2] <= left and s["evsi"] > CFG["min_evsi"]]
            if not ok:
                break
            pr = max(ok, key=lambda s: s["score"])["probe"]
        else:
            opts = [p for p in probe_candidates() if p[2] <= left]
            pr = opts[int(rng.integers(0, len(opts)))]
        rows, hist, f = run_probe_on_plant(sc, hist, pr, seed, k)
        W = apply_posterior(worlds, W, A, rows, pr[0])
        A = np.vstack([A, rows])
        elapsed += pr[2]; probes.append(pr); pcost += _probe_cost(pr)
        if f:
            failed = True
            break
    fix = dec.fix if dec else None
    return _result(prep, name, seed, fix, dec.kind if dec else "NONE", hist, elapsed, probes, failed, pcost,
                   {"k_ok": dec.k_ok if dec else 0, "n_worlds": len(worlds), "p_worst": dec.p_worst if dec else 1.0,
                    "w_max": float(W.max()), "trace": trace, "p_model_nothing": p_model_nothing,
                    "p_model_after": float(dec.p_weighted) if dec else None,
                    "applied_probes": [list(p) for p in probes],
                    "recommendation_s": perf_counter() - started})


def matched_probe_map(prep, seed, source):
    """Analysis control: MAP final decision after exactly the source policy's experiments.

    Uses the same full world family, measured paths, noise indices, elapsed time and probe
    cost. This is not an independent probe planner and has no comparable standalone latency.
    """
    worlds=prep.worlds
    W=np.array([w.weight for w in worlds])
    A=prep.A.copy(); hist=plant_state(prep.sc)
    used=[]; elapsed=0; failed=False; pcost=0.
    for k,p in enumerate(source['applied_probes']):
        pr=(p[0],float(p[1]),int(p[2]))
        rows,hist,failed=run_probe_on_plant(prep.sc,hist,pr,seed,k)
        W=apply_posterior(worlds,W,A,rows,pr[0])
        A=np.vstack([A,rows]); elapsed+=pr[2]; used.append(pr); pcost+=_probe_cost(pr)
        if failed: break
    wi=int(np.argmax(W))
    P=pfail_matrix([worlds[wi]],A[-TAU:],CANDS,HORIZON-elapsed,seed=seed)
    dec=decide([worlds[wi]],np.array([1.]),P,CANDS)
    return _result(prep,'matched_map_probes',seed,dec.fix,dec.kind,hist,elapsed,used,failed,pcost,
        {'p_model_nothing':float(P[0,0]),'p_model_after':float(dec.p_weighted),'p_worst':float(dec.p_worst),
         'selected_world':worlds[wi].name,'matched_source_policy':source['policy'],
         'applied_probes':[list(p) for p in used],
         'runtime_scope':'Shares source probe planner; standalone recommendation latency not reported.'})


def single_policy(prep, seed, name="single_random", probes=0, cands=None):
    """One graph (random Meek-consistent extension), decide on it. With probes: random probes, then MAP world."""
    started = perf_counter()
    cands = CANDS if cands is None else cands
    sc = prep.sc
    ext = [w for w in prep.worlds if w.kind == "ext"]
    rng = np.random.default_rng(seed + 99)
    W = np.array([w.weight if w.kind == "ext" else 0.0 for w in prep.worlds]); W = W / W.sum()
    A = prep.A.copy(); hist = plant_state(sc)
    elapsed, used, failed, pcost = 0, [], False, 0.0
    if probes:
        for k in range(probes):
            left = PROBE_BUDGET_MIN - elapsed
            opts = [p for p in probe_candidates() if p[2] <= left]
            if not opts:
                break
            pr = opts[int(rng.integers(0, len(opts)))]
            rows, hist, f = run_probe_on_plant(sc, hist, pr, seed, k)
            W = apply_posterior(prep.worlds, W, A, rows, pr[0])
            A = np.vstack([A, rows]); elapsed += pr[2]; used.append(pr); pcost += _probe_cost(pr)
            if f:
                failed = True; break
        wi = int(np.argmax(W))
    elif name == "single_map":
        wi = int(np.argmax(W))
    else:
        wi = prep.worlds.index(ext[int(rng.integers(0, len(ext)))])
    w = prep.worlds[wi]
    P = pfail_matrix([w], A[-TAU:], cands, HORIZON - elapsed, seed=seed)
    dec = decide([w], np.array([1.0]), P, cands, max_weighted=max(CFG["max_w"], 0.0), max_worst=CFG["max_worst"])
    return _result(prep, name, seed, dec.fix, dec.kind, hist, elapsed, used, failed, pcost,
                   {"p_model_nothing": float(P[0, 0]), "p_model_after": float(dec.p_weighted),
                    "p_worst": float(dec.p_worst), "selected_world": w.name if hasattr(w, "name") else str(wi),
                    "recommendation_s": perf_counter() - started})


def correlational_policy(prep, seed, name="correlational"):
    """Standard ML pipeline: gradient boosting predicts the max rack temp over the next 30 min; pick the cheapest
    lever change the model says avoids failure."""
    from sklearn.ensemble import GradientBoostingRegressor
    sc = prep.sc
    A = prep.A
    H = HORIZON
    idx = np.arange(200, len(A) - H - 1, 3)
    X = A[idx]
    y = np.array([A[i + 1: i + 1 + H, IDX["rk"]].max() for i in idx])
    m = GradientBoostingRegressor(n_estimators=120, max_depth=3, random_state=seed).fit(X, y)
    x0 = A[-1].copy()
    best, best_pred = None, None
    for (lv, d, c) in CANDS:
        x = x0.copy(); x[IDX[lv]] += d
        pred = float(m.predict(x[None])[0])
        if pred <= FAIL_DEV - 0.5 and (best is None or c < best[2]):
            best = (lv, d, c)
        if best_pred is None or pred < best_pred[0]:
            best_pred = (pred, (lv, d, c))
    fix = best or best_pred[1]
    return _result(prep, name, seed, fix, "DECIDE" if best else "BEST_GUESS", plant_state(sc), 0, [], False, 0.0)


def oracle_policy(prep, seed):
    o = oracle_fix(prep.sc, seed)
    return _result(prep, "oracle", seed, (o[0], o[1], o[2]) if o else None, "ORACLE" if o else "NONE",
                   plant_state(prep.sc), 0, [], False, 0.0, {"oracle_feasible": bool(o)})

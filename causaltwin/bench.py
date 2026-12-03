"""CausalTwin-Bench runner. `python -m causaltwin.bench --seeds 0-29 --jobs 6 --out results/gate.json`"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from .pipeline import (correlational_policy, matched_probe_map, oracle_policy, prepare_cached, robust_policy, single_policy)
from .plant import make_scenario

POLICIES = ["oracle", "correlational", "single_random", "single_map", "single_map_probes", "dop", "random_probes_robust",
            "zero_probe_robust"]
NOTE_POLICIES = ["dop_note_keyword", "dop_note_groq", "dop_note_jev", "dop_note_true",
                 "dop_note_jev_wrong25", "dop_note_jev_wrong50", "zero_note_true", "zero_note_none"]


def run_seed(seed, policies=POLICIES, use_oracle=False, cfg=None):
    t0 = time.time()
    if cfg:
        from . import engine
        engine.CFG.update(cfg)
    prep = prepare_cached(seed, use_oracle=use_oracle)
    preparation_s = time.time() - t0
    if prep is None:
        return {"seed": seed, "skipped": True, "reason": "no dangerous incident"}
    sc = prep.sc
    out = {"seed": seed, "amb": sc.params.ambiguity, "extra_conf": sc.params.extra_conf,
           "maint": sc.params.maint["target"], "n_worlds": len(prep.worlds),
           "n_undirected": len(prep.graph["undirected"]), "rows": []}
    orc = oracle_policy(prep, seed)
    notes_ctx = {}
    if any(p.startswith(("dop_note", "zero_note")) for p in policies):
        from . import notes as N
        tgt = sc.params.maint["target"]
        text, style = N.write_note(seed, tgt)
        pis = {"keyword": N.read_keyword(text), "groq": N.read_groq(text), "jev": N.read_jev(text), "true": N.read_true(tgt)}
        r = np.random.default_rng(seed + 555)
        wrong = [t for t in ("chiller", "pump", "fan", "heat_exchange") if t != tgt]
        for q in (25, 50):
            pis[f"jev_wrong{q}"] = N.read_true(wrong[int(r.integers(0, 3))]) if r.random() < q / 100 else pis["jev"]
        notes_ctx = {"pis": pis, "text": text, "style": style, "tgt": tgt,
                     "acc": {k: N.argmax_target(v) == tgt for k, v in pis.items()}}
        out["note"] = {"text": text, "style": style, "target": tgt, "acc": notes_ctx["acc"]}
    out["oracle_feasible"] = orc.get("oracle_feasible", False)
    fns = {
        "oracle": lambda: orc,
        "correlational": lambda: correlational_policy(prep, seed),
        "single_random": lambda: single_policy(prep, seed, "single_random", 0),
        "single_map": lambda: single_policy(prep, seed, "single_map", 0),
        "single_map_probes": lambda: single_policy(prep, seed, "single_map_probes", 3),
        "dop": lambda: robust_policy(prep, seed, "dop", "evsi"),
        "random_probes_robust": lambda: robust_policy(prep, seed, "random_probes_robust", "random"),
        "zero_probe_robust": lambda: robust_policy(prep, seed, "zero_probe_robust", "none"),
    }
    def legacy_map():
        from .engine import fix_candidates
        row = single_policy(prep, seed, "single_map", cands=fix_candidates(None, sign_both=True))
        row["policy"] = "legacy_single_map"
        return row
    def legacy_robust():
        from .engine import fix_candidates
        return robust_policy(prep, seed, "legacy_robust", "none", cands=fix_candidates(None, sign_both=True))
    fns.update({"legacy_single_map": legacy_map, "legacy_robust": legacy_robust})
    def matched():
        source=next((r for r in out['rows'] if r.get('policy')=='dop' and 'error' not in r),None)
        if source is None:
            source=robust_policy(prep,seed,'dop','evsi')
        return matched_probe_map(prep,seed,source)
    fns['matched_map_probes']=matched
    for rd in ("keyword", "groq", "jev", "true", "jev_wrong25", "jev_wrong50"):
        fns[f"dop_note_{rd}"] = (lambda rd=rd: robust_policy(prep, seed, f"dop_note_{rd}", "evsi", pi=notes_ctx["pis"][rd]))
    fns["zero_note_true"] = lambda: robust_policy(prep, seed, "zero_note_true", "none", pi=notes_ctx["pis"]["true"])
    fns["zero_note_none"] = lambda: robust_policy(prep, seed, "zero_note_none", "none")
    for p in policies:
        try:
            r = fns[p]()
            r["oracle_cost"] = orc["fix_cost"] if orc.get("oracle_feasible") else None
            out["rows"].append(r)
        except Exception as e:  # keep the benchmark going; record the failure
            out["rows"].append({"policy": p, "seed": seed, "error": repr(e), "tb": traceback.format_exc()[-600:]})
    out["secs"] = round(time.time() - t0, 1)
    out["preparation_s"] = preparation_s
    import psutil
    mem = psutil.Process().memory_info()
    out["worker_peak_rss_mb"] = getattr(mem, "peak_wset", mem.rss) / 1024 ** 2
    return out


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def summarise(results, policies=POLICIES + NOTE_POLICIES):
    eligible = [x for x in results if not x.get("skipped") and x.get("oracle_feasible")]
    rows = [r for res in results if not res.get("skipped") and res.get("oracle_feasible") for r in res["rows"] if "error" not in r]
    summ = {}
    for p in policies:
        pr = [r for r in rows if r["policy"] == p]
        if not pr:
            continue
        g = lambda k: float(np.mean([r[k] for r in pr]))
        summ[p] = {"n": len(pr), "success": g("success"), "harm": g("harm"), "p_fail": g("p_fail"),
                   "total_cost": g("total_cost"), "probe_min": g("probe_min"), "failed_probe": g("failed_probe"),
                   "unverified": float(np.mean([r["kind"] in ("UNVERIFIED", "ABSTAIN", "BEST_GUESS") for r in pr]))}
        attempted = [r for x in eligible for r in x["rows"] if r["policy"] == p]
        denominator = len(attempted)
        causal_verification = p not in ("oracle", "correlational")
        verified = [r for r in pr if r["kind"] == "DECIDE"] if causal_verification else []
        summ[p].update({"verified_n": len(verified),
                        "attempted_n": denominator, "errors": sum("error" in r for r in attempted),
                        "best_guess_n": sum(r["kind"] in ("UNVERIFIED", "BEST_GUESS") for r in pr),
                        "abstain_n": sum(r["kind"] == "ABSTAIN" for r in pr),
                        "verified_coverage": len(verified) / denominator if causal_verification else None,
                        "action_coverage": sum(r.get("fix") is not None for r in pr) / denominator,
                        "verified_success": float(np.mean([r["success"] for r in verified])) if verified else None,
                        "fix_cost": g("fix_cost")})
    return summ


def paired_ci(results, a, b, key, n_boot=2000, seed=0, confidence=.95):
    if not 0 < confidence < 1:
        raise ValueError('confidence must lie between zero and one')
    rows = {}
    for res in results:
        if res.get("skipped") or not res.get("oracle_feasible"):
            continue
        d = {r["policy"]: r for r in res["rows"] if "error" not in r}
        if a in d and b in d:
            rows[res["seed"]] = float(d[a][key]) - float(d[b][key])
    v = np.array(list(rows.values()))
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    tail=(1-confidence)*50
    return {"mean": float(v.mean()), "lo": float(np.percentile(bs, tail)), "hi": float(np.percentile(bs, 100-tail)), "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results/run.json")
    ap.add_argument("--oracle-graph", action="store_true")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--cfg", default="", help="e.g. max_w=0.04,max_worst=0.08,M=64,net=1")
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    cfg = {}
    for kv in filter(None, a.cfg.split(",")):
        k, v = kv.split("="); cfg[k] = bool(int(v)) if k in ("net", "ar_lik") else float(v)
    if "M" in cfg: cfg["M"] = int(cfg["M"])
    pol = a.policies.split(",")
    from joblib import Parallel, delayed
    t = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_seed)(s, pol, a.oracle_graph, cfg) for s in seeds)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    s = summarise(res, pol)
    print(f"\n{len(seeds)} seeds in {time.time()-t:.0f}s; feasible+ok: {sum(1 for r in res if not r.get('skipped') and r.get('oracle_feasible'))}")
    print(f"{'policy':22s} {'n':>3s} {'success':>8s} {'harm':>6s} {'p_fail':>7s} {'cost':>6s} {'probe_min':>9s} {'unverif':>7s}")
    for p, v in s.items():
        print(f"{p:22s} {v['n']:3d} {v['success']:8.2f} {v['harm']:6.2f} {v['p_fail']:7.2f} {v['total_cost']:6.2f} {v['probe_min']:9.1f} {v['unverified']:7.2f}")
    errs = [r for x in res if not x.get("skipped") for r in x["rows"] if "error" in r]
    if errs:
        print("ERRORS:", len(errs), errs[0]["error"], errs[0]["tb"])


if __name__ == "__main__":
    main()

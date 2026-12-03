"""Evidence summaries for saved benchmark runs; never changes the raw results."""
from collections import Counter

import numpy as np

from .bench import paired_ci, summarise


def calibration(rows):
    """Compare model risk with hidden-plant Monte Carlo risk, separately by verdict.

    Failed probes are excluded: their p_fail=1 is an incurred failure, not the
    conditional remaining-horizon risk estimated by the final action model.
    """
    out = {}
    for kind in ("DECIDE", "UNVERIFIED", "ABSTAIN", "BEST_GUESS"):
        selected = [r for r in rows if r.get("kind") == kind and not r.get("failed_probe")
                    and r.get("p_model_after") is not None]
        if not selected:
            continue
        p = np.array([r["p_model_after"] for r in selected])
        y = np.array([r["p_fail"] for r in selected])
        bins = []
        for lo, hi in zip([0, .02, .05, .15, .5], [.02, .05, .15, .5, 1.000001]):
            mask = (p >= lo) & (p < hi)
            if mask.any():
                bins.append({"lo": lo, "hi": min(1, hi), "n": int(mask.sum()),
                             "predicted": float(p[mask].mean()), "true": float(y[mask].mean())})
        out[kind] = {"n": len(selected), "mae": float(np.abs(p - y).mean()),
                     "bias_predicted_minus_true": float((p - y).mean()), "bins": bins}
    return out


def build_report(results):
    eligible = [x for x in results if not x.get("skipped") and x.get("oracle_feasible")]
    policies = sorted({r["policy"] for x in results for r in x.get("rows", [])})
    summary = summarise(results, policies)
    paired = {}
    for a, b in [("zero_probe_robust", "single_random"), ("zero_probe_robust", "single_map"),
                 ("zero_probe_robust", "legacy_robust"), ("single_map", "legacy_single_map"),
                 ("dop", "zero_probe_robust"), ("dop", "single_map"),
                 ("dop", "random_probes_robust"), ("dop", "single_map_probes"),
                 ("dop", "matched_map_probes"), ("dop_note_jev", "dop"),
                 ("dop_note_groq", "dop"), ("dop_note_keyword", "dop"), ("dop_note_true", "dop")]:
        for metric in ("success", "harm", "p_fail", "fix_cost", "total_cost", "probe_min"):
            ci = paired_ci(results, a, b, metric)
            if ci:
                paired[f"{a} - {b} [{metric}]"] = ci
    cal, performance, verdicts = {}, {}, {}
    for p in policies:
        rows = [r for x in eligible for r in x["rows"] if r["policy"] == p and "error" not in r]
        cal[p] = calibration(rows)
        verdicts[p] = dict(Counter(r["kind"] for r in rows))
        secs = [r["recommendation_s"] for r in rows if "recommendation_s" in r]
        if secs:
            performance[p] = {"n": len(secs), "median_s": float(np.median(secs)),
                              "p95_s": float(np.percentile(secs, 95))}
    return {"summary": summary, "paired": paired, "calibration": cal,
            "performance": performance, "verdicts": verdicts,
            "counts": {"seeds": len(results), "eligible": len(eligible),
                       "skipped": sum(bool(x.get("skipped")) for x in results),
                       "oracle_infeasible": sum(not x.get("skipped") and not x.get("oracle_feasible") for x in results),
                       "errors": sum("error" in r for x in results for r in x.get("rows", []))},
            "worker_peak_rss_mb": max((x["worker_peak_rss_mb"] for x in results if "worker_peak_rss_mb" in x), default=None),
            "preparation_median_s": float(np.median([x["preparation_s"] for x in results if "preparation_s" in x]))
            if any("preparation_s" in x for x in results) else None}

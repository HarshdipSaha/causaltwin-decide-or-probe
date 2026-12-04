"""Lightweight views: saved numerical evidence only; no model libraries or keys."""
import json

import numpy as np
import pandas as pd
import streamlit as st

from app.telemetry import BASELINE, INTERVENTION, MEASURED, PLOT_CONFIG, model_risk_chart, temperature_chart

NAMES = {"oracle": "Oracle (hidden plant)", "correlational": "Predict then optimise",
         "single_random": "Random single graph", "single_map": "Best-supported single graph (MAP)",
         "zero_probe_robust": "Robust decisions · no probes", "dop": "Decide-or-Probe",
         "single_map_probes": "Single graph + random probes", "random_probes_robust": "Robust + random probes",
         "dop_note_jev": "Decide-or-Probe + Jev notes", "dop_note_true": "Decide-or-Probe + true note target",
         "zero_note_none": "Robust · no notes"}
NAMES.update({"legacy_robust": "Robust · legacy bidirectional grid",
              "legacy_single_map": "MAP · legacy bidirectional grid",
              "matched_map_probes": "MAP · identical DoP probe observations",
              "dop_note_keyword": "Decide-or-Probe + keyword notes",
              "dop_note_groq": "Decide-or-Probe + Groq notes"})
VERDICTS = {"DECIDE": "Numerical model checks passed", "UNVERIFIED": "Uncertain best guess",
            "BEST_GUESS": "Uncertain best guess", "ABSTAIN": "Abstain · no action recommended"}
LEVERS = {"u_chw": "Chilled-water cooling", "u_pump": "Pump cooling", "u_air": "Air cooling"}


def read(root, name):
    path = root / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def incident(root):
    demo_dir = "signed_demo" if (root / "signed_demo/index.json").exists() else "corrected_demo"
    index = read(root, f"{demo_dir}/index.json")
    if not index:
        st.info("Corrected interactive examples are being prepared. Historical runs remain on the Scoreboard.")
        return
    st.subheader("1 · Incident arrives")
    setup, sensor = st.columns([1, 2.25], gap="large")
    with setup:
        label = st.selectbox("Choose an example", [x["label"] for x in index])
        item = next(x for x in index if x["label"] == label)
        case = read(root, f'{demo_dir}/{item["seed"]}.json')
        seed, rec = case["seed"], case["recommendation"]
        st.write(f"{len(case['worlds'])} rival explanations fit these logs. They can predict different effects from the same change.")
        st.caption(f"Seed {seed} · Prepared simulation replay. Examples were chosen to illustrate different outcomes. "
                   "Numerical outcomes stay hidden until you reveal them.")
    with sensor:
        rack = np.array(case["timeline"]["rk"]) + 26
        history = temperature_chart(range(1 - len(rack), 1), [("Rack inlet", rack, MEASURED)], observed=True)
        st.plotly_chart(history, theme=None, config=PLOT_CONFIG, width="stretch", key="rack_history")

    st.subheader("2 · Try a setpoint change")
    f = rec.get("fix")
    default_lv = f[0] if f else "u_chw"
    default_pct = max(1, min(30, round(abs(f[1]) / 12 * 100))) if f else 10
    c1, c2 = st.columns(2)
    lv = c1.selectbox("Cooling lever", list(LEVERS), index=list(LEVERS).index(default_lv),
                      format_func=LEVERS.get, key=f"lever_{seed}")
    pct = c2.slider("Increase cooling effort (% of operating range)", 1, 30, default_pct, key=f"size_{seed}")
    idx = next(i for i, a in enumerate(case["actions"]) if a["fix"] and a["fix"][0] == lv
               and abs(a["fix"][1] - pct / 100 * 12) < 1e-8)
    selected, baseline = case["actions"][idx], case["actions"][0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted failure risk", f'{selected["risk"]:.1%}')
    c2.metric("Worst checked world", f'{selected["worst"]:.1%}')
    c3.metric("Intervention cost (illustrative)", f'{selected["fix"][2]:.2f}')
    forecast = temperature_chart(range(1, 31), [
        ("No change", np.array(baseline["forecast"]["rk"]) + 26, BASELINE),
        ("Your change", np.array(selected["forecast"]["rk"]) + 26, INTERVENTION),
    ])
    st.plotly_chart(forecast, theme=None, config=PLOT_CONFIG, width="stretch", key="rack_forecast")
    st.caption("Weighted mean model trajectories. Failure risk concerns any threshold crossing in a simulated future; a mean trajectory is not a risk bound.")
    with st.expander("Downstream sensor predictions"):
        st.line_chart(pd.DataFrame({v: selected["forecast"][v] for v in ["s_chw", "s_pump", "s_air"]},
                                  index=range(1, 31)), x_label="Minutes after decision", y_label="Deviation from nominal")
    world_rows = [{"World": w["name"], "Weight": w["weight"], "Worst-case checked": w["checked"],
                   "No-change risk": baseline["world_risks"][i], "Your-change risk": selected["world_risks"][i],
                   "Lever directions": ", ".join(w["links"])} for i, w in enumerate(case["worlds"])]
    st.markdown("#### Where the models disagree")
    st.caption("Paired failure-risk estimates for the selected action in each simulated world. "
               "Hover over a point to read its risk and model weight.")
    view = st.radio("Model comparison view", ["2D", "3D"], horizontal=True)
    st.plotly_chart(model_risk_chart(world_rows, spatial=view == "3D"), theme=None, config=PLOT_CONFIG,
                    width="stretch", key=f"model_risk_{seed}_{view}")
    with st.expander("Why the explanations disagree"):
        st.dataframe(pd.DataFrame(world_rows).round(3), hide_index=True, width="stretch")

    st.subheader("3 · Review the engine's recommendation")
    report = read(root, "signed_summary.json" if demo_dir == "signed_demo" else "corrected_summary.json")
    cal = (report or {}).get("calibration", {}).get("zero_probe_robust", {}).get("DECIDE")
    if cal:
        pred = sum(b['predicted'] * b['n'] for b in cal['bins']) / cal['n']
        actual = sum(b['true'] * b['n'] for b in cal['bins']) / cal['n']
        st.warning("Risk calibration on this version's benchmark requires operator review. "
                   f'Across {cal["n"]} DECIDE outputs, average predicted risk was '
                   f'{pred:.1%} versus {actual:.1%} hidden-plant risk. '
                   "Operator review remains necessary.")
    title = VERDICTS.get(rec["kind"], rec["kind"])
    if rec["kind"] == "DECIDE":
        st.success(title)
    elif rec["kind"] == "ABSTAIN":
        st.error(title)
    else:
        st.warning(title + " · requires operator review")
    if f:
        st.write(f'Increase {LEVERS[f[0]].lower()} by {abs(f[1]):.2f} effort units. '
                 f'Model risk: {rec["p_model_after"]:.1%}; worst checked world: {rec["p_worst"]:.1%}.')
    st.caption("DECIDE passes model checks for the final action: weighted risk ≤2%; worst risk ≤5% and no increase above 5 percentage points "
               "in worlds weighted at least 5% (all worlds if none meets that cutoff). All worlds enter weighted risk. "
               "These checks do not guarantee safety in the real plant. UNVERIFIED is a best guess; ABSTAIN proposes no fix.")

    from causaltwin.operator import explain_incident
    from app.explanation_view import operator_explanation
    explanation = explain_incident({
        'kind': rec['kind'], 'raw_model_kind': rec['kind'], 'fix': rec.get('fix'),
        'model_risk': rec['p_model_after'], 'worst_checked_risk': rec['p_worst'],
        'worlds': case['worlds'], 'actions': case['actions'],
        'latest_rack_deviation': case['timeline']['rk'][-1],
        'data_source': 'prepared simulation replay',
    })
    operator_explanation(explanation)
    st.download_button('Download operator explanation JSON', json.dumps(explanation, indent=2),
                       f'operator_explanation_{seed}.json', 'application/json')

    st.subheader("4 · Reveal the simulated outcome")
    if st.checkbox("Reveal hidden-plant outcome", key=f"reveal_{seed}_{idx}"):
        st.write(f'**Your trial:** true simulated failure risk {selected["true_risk"]:.1%}; '
                 f'{"success" if selected["success"] else "target missed"}; '
                 f'{"made it worse" if selected["harm"] else "no measured harm"}.')
        st.write(f'**Engine recommendation:** true simulated failure risk {rec["p_fail"]:.1%}; '
                 f'{"success" if rec["success"] else "target missed"}. '
                 f'**Doing nothing:** {rec["p_nothing"]:.1%}.')
        st.caption("Success = risk ≤15%. Harm = more than 5 percentage points worse than doing nothing. Outcomes use hidden-plant Monte Carlo estimates.")
        with st.expander("All methods on this incident"):
            rows = [{"Method": NAMES.get(r["policy"], r["policy"]), "Verdict": r["kind"],
                     "Fix": str(r["fix"]), "True risk": r["p_fail"], "Success": r["success"],
                     "Harm": r["harm"], "Fix cost": r["fix_cost"]} for r in case["policies"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f'Evaluation commit: {case["evaluation_commit"][:12]}. Prepared replay; interactive controls select precomputed interventions.')


def scoreboard(root):
    from app.trajectory_view import trajectory_evidence
    trajectory_evidence(root)
    st.subheader('Earlier immediate-action policy and probe benchmarks')
    rounds = {"Prospective confirmation · seeds 500–699": "confirmation_summary.json",
              "Live synthetic notes · seeds 700–723": "live_notes_summary.json",
              "Cooling controls v2 · seeds 400–499": "signed_summary.json",
              "Earlier corrected v1 · seeds 300–399": "corrected_summary.json",
              "Historical · seeds 200–299 (pre-fix)": "historical_200-299_summary.json",
              "Historical · seeds 0–99 (pre-fix)": "historical_0-99_summary.json"}
    available = {k: v for k, v in rounds.items() if (root / v).exists()}
    if not available:
        st.info("Benchmark summaries are being prepared.")
        return
    label = st.selectbox("Benchmark round", list(available))
    report = read(root, available[label])
    counts = report["counts"]
    st.write(f'{counts["eligible"]} oracle-feasible incidents from {counts["seeds"]} seeds · '
             f'{counts["skipped"]} without dangerous incidents · {counts["oracle_infeasible"]} without an oracle fix · '
             f'{counts["errors"]} policy errors')
    st.caption("Simulated plant, paired seeds and noise. Results below condition on an oracle fix existing. Raw files retain excluded incidents. Different rounds use different seeds and cannot isolate the effect of the fix.")
    if label.startswith("Historical"):
        st.warning("Historical pre-fix behavior: margin increases were not revalidated. Model risk fields may refer to the smaller action. These results are preserved for transparency.")
    rows = []
    for p, r in report["summary"].items():
        rows.append({"Method": NAMES.get(p, p), "n": r["n"], "Success": r["success"], "Harm": r["harm"],
                     "True risk": r["p_fail"], "Fix cost": r["fix_cost"], "Total cost": r["total_cost"],
                     "Verified coverage": r["verified_coverage"], "Verified success": r["verified_success"],
                     "Best guesses": r["best_guess_n"], "Errors": r["errors"],
                     "Abstentions": r["abstain_n"], "Action coverage": r["action_coverage"]})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.caption("Verified coverage counts causal DECIDE outputs, not real-world safety. Single-graph checks use only the selected graph. "
               "Oracle and predict-then-optimise have no comparable causal verification status. Best guesses are included in overall success. Costs are illustrative units.")
    st.subheader("Does the observed difference hold up?")
    if report.get("primary_risk_comparisons"):
        primary = [{"Primary comparison": k, "Risk difference": v["mean"],
                    "97.5% interval": f'[{v["lo"]:+.3f}, {v["hi"]:+.3f}]',
                    "Excludes zero": v["lo"] > 0 or v["hi"] < 0}
                   for k, v in report["primary_risk_comparisons"].items()]
        st.dataframe(pd.DataFrame(primary), hide_index=True, width="stretch")
        st.caption("Two prespecified primary risk comparisons; 97.5% percentile intervals use Bonferroni adjustment for nominal family-wise 95% coverage. Negative differences favor Decide-or-Probe. All comparisons below are secondary, pointwise 95% intervals.")
    if "matched_map_probes" in report["summary"]:
        st.caption("Matched MAP receives the exact experiments and observations chosen by DoP, then chooses one posterior-best world. It is an analysis control sharing the probe planner, not an independent policy or latency comparison.")
    comparisons = [{"Comparison": k, "Difference": v["mean"], "95% interval": f'[{v["lo"]:+.3f}, {v["hi"]:+.3f}]',
                    "Excludes zero": v["lo"] > 0 or v["hi"] < 0} for k, v in report["paired"].items()]
    st.dataframe(pd.DataFrame(comparisons), hide_index=True, width="stretch")
    st.caption("Paired percentile bootstrap, 2,000 resamples. An interval including zero does not establish superiority. Lower observed harm can still be reported as a descriptive result.")
    with st.expander("Model calibration and measured performance"):
        if label.startswith("Historical"):
            st.write("Historical calibration is omitted because model estimates may be stale.")
        else:
            cal = [{"Method": NAMES.get(p, p), "Verdict": k, "n": c["n"], "Mean absolute risk error": c["mae"],
                    "Bias (predicted − true)": c["bias_predicted_minus_true"]}
                   for p, kinds in report["calibration"].items() for k, c in kinds.items()]
            st.dataframe(pd.DataFrame(cal).round(3), hide_index=True, width="stretch")
            bins = [{"Method": NAMES.get(p, p), "Verdict": k, **b}
                    for p, kinds in report["calibration"].items() for k, c in kinds.items() for b in c["bins"]]
            st.dataframe(pd.DataFrame(bins).round(3), hide_index=True, width="stretch")
            st.caption("Model versus estimated hidden-plant risk, split by verdict. Failed probes are excluded from conditional final-risk calibration, retained in outcome scoring. Negative bias means overconfidence.")
        perf = [{"Method": NAMES.get(p, p), **v} for p, v in report["performance"].items()]
        if perf:
            st.dataframe(pd.DataFrame(perf).round(3), hide_index=True, width="stretch")
            prep, rss = report.get("preparation_median_s"), report.get("worker_peak_rss_mb")
            if prep is not None and rss is not None:
                st.write(f'Preparation median: {prep:.2f} s. Largest worker lifetime peak RSS: {rss:.0f} MB.')
        st.caption("Recommendation timing excludes discovery and hidden-plant scoring; probe execution is included. Concurrent workers affect latency; see each run manifest. "
                   "RSS includes discovery/scoring and can span multiple seeds; it is not per-policy memory. Oracle and correlational recommendation timings were not instrumented.")
    from app.benchmark_evidence import external_and_scaling
    external_and_scaling(root)

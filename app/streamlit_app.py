"""CausalTwin: Decide-or-Probe, demo app.
Cloud mode replays precomputed live runs (no keys, light dependencies). Set CAUSALTWIN_LIVE=1 locally for live runs.
Run: streamlit run app/streamlit_app.py"""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
NAVY, ORANGE, GREY, RED, GREEN = "#1F3864", "#E07B20", "#8A8F98", "#C0392B", "#2E7D32"
LIVE = os.environ.get("CAUSALTWIN_LIVE") == "1"

st.set_page_config(page_title="CausalTwin: Decide-or-Probe", layout="wide")
st.markdown(f"<h2 style='color:{NAVY};margin-bottom:0'>CausalTwin: Decide-or-Probe</h2>"
            f"<div style='color:{GREY}'>SNH'26 · AI track · SNH-AI-01. Keep every plausible explanation, pick the smallest fix that is safe in all of them.</div>",
            unsafe_allow_html=True)
st.info("**What is real and what is simulated.** The cooling plant here is a **simulation** (a fix can only be scored if the true outcome is known). "
        "The maintenance notes are **synthetic**. The UCI Hydraulic Systems rig on the 'Real data' tab is **real**.", icon="ℹ️")

tab_case, tab_board, tab_real, tab_models = st.tabs(["Incident", "Scoreboard", "Real data", "Language-model checks"])


def load_json(name):
    f = RES / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


# ------------------------------------------------------------------------------------------------ incident
with tab_case:
    idx = load_json("demo_cases/index.json") or []
    case = None
    if LIVE:
        mode = st.radio("Mode", ["Replay", "Live run (full stack)"], horizontal=True)
    else:
        mode = "Replay"
    if mode == "Replay":
        if not idx:
            st.warning("No precomputed incidents found (results/demo_cases).")
        else:
            labels = {f"seed {c['seed']} · {c['ambiguity']} of 3 levers in supervisor loops · verdict {c['kind']}": c["seed"] for c in idx}
            pick = st.selectbox("Incident (each was run live, then saved)", list(labels))
            case = load_json(f"demo_cases/{labels[pick]}.json")
    else:
        c1, c2 = st.columns([1, 3])
        seed = c1.number_input("Plant seed", 0, 5000, 3, 1)
        if c2.button("Run incident", type="primary"):
            from causaltwin.demo import run_case
            from causaltwin.explain import narrate, verdict_card
            with st.spinner("Discovering structure, building rival worlds, deciding..."):
                raw = run_case(int(seed), True)
            if raw.get("ok"):
                card = verdict_card(raw)
                story, used = narrate(card)
                st.session_state["live"] = {"seed": int(seed), "ambiguity": raw["ambiguity"], "p_nothing": raw["p_nothing"],
                                            "card": card, "story": story, "story_by_llm": used, "note_text": raw["note_text"],
                                            "note_style": raw["note_style"], "note_target": raw["note_target"], "pi": raw["pi"],
                                            "worlds": raw["worlds"], "n_probes": raw["n_probes"], "probe_min": raw["probe_min"],
                                            "timeline": {c: list(map(float, raw["timeline"][c])) for c in raw["timeline"].columns},
                                            "policies": {}}
            else:
                st.warning(raw["reason"])
        case = st.session_state.get("live")

    if case:
        card = case["card"]
        left, right = st.columns([3, 2])
        with left:
            tl = pd.DataFrame(case["timeline"])
            fig, ax = plt.subplots(figsize=(7, 3.1))
            ax.plot(tl["rk"], color=NAVY, lw=2, label="rack inlet (deviation from 26 C)")
            ax.axhline(6, color=RED, ls="--", lw=1); ax.text(0, 6.15, "failure at 32 C", color=RED, fontsize=8)
            ax.axhline(3, color=ORANGE, ls=":", lw=1); ax.text(0, 3.15, "alarm", color=ORANGE, fontsize=8)
            ax.set_xlabel("minutes (last 90 before the alarm)"); ax.set_ylabel("deg C above nominal")
            ax.legend(loc="upper left", fontsize=7, frameon=False)
            st.pyplot(fig)
        with right:
            colour = {"DECIDE": GREEN, "UNVERIFIED": ORANGE, "ABSTAIN": RED}.get(card["kind"], NAVY)
            st.markdown(f"<div style='border-left:6px solid {colour};padding:8px 12px;background:#F4F6FA'>"
                        f"<b style='color:{colour}'>{card['kind']}</b><br>{card['fix']}<br>"
                        f"<span style='color:{GREY}'>failure risk {card['failure_before']:.0%} to {card['failure_after_model']:.0%} (model) "
                        f"· worst plausible world {card['worst_world']:.0%} · fix works in {card['worlds_ok']} worlds</span></div>",
                        unsafe_allow_html=True)
            st.caption(("Worded by Groq, numbers checked in code: " if case["story_by_llm"] else "Template wording: ") + case["story"])
            st.caption(f"Probes run: {case['n_probes']} ({case['probe_min']} min).")
        if case.get("policies"):
            st.subheader("How every method did on this incident (applied to the hidden plant)")
            rows = []
            names = {"oracle": "Oracle (true plant)", "correlational": "Standard ML", "single_random": "Single graph",
                     "single_map_probes": "Single graph + random probes (MAP)", "dop": "Decide-or-Probe",
                     "random_probes_robust": "Robust + random probes", "zero_probe_robust": "Robust over worlds, no probes",
                     "zero_note_none": "Robust, no notes", "dop_note_jev": "Decide-or-Probe + Jev notes", "dop_note_true": "Decide-or-Probe + true target"}
            for k, v in case["policies"].items():
                f = v["fix"]
                rows.append({"method": names.get(k, k), "fix": "none" if not f else f"{f[0]} {f[1]:+.2f}", "true failure risk after fix": v["p_fail"],
                             "success": "yes" if v["success"] else "no", "made it worse": "yes" if v["harm"] else "no"})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption(f"Failure risk if nothing is done on this incident: {case['p_nothing']:.0%}. Success = true failure risk after the fix at most 15%.")
        st.subheader("Technician note and what Jev made of it (synthetic note)")
        n1, n2 = st.columns([2, 3])
        n1.markdown(f"> {case['note_text']}")
        n1.caption(f"Style: {case['note_style']} · true change: {case['note_target']}")
        if case.get("pi"):
            pi = {k: v for k, v in case["pi"].items() if v > 0.02}
            fig, ax = plt.subplots(figsize=(5, 2.2))
            ax.barh(list(pi.keys()), list(pi.values()), color=ORANGE)
            ax.set_xlabel("probability the change was here"); ax.invert_yaxis()
            n2.pyplot(fig)
        st.subheader("Rival explanations (worlds)")
        wd = pd.DataFrame(case["worlds"])
        wd["lever_links"] = wd["lever_links"].apply(lambda x: ", ".join(x))
        for c in ("prior", "p_nothing", "p_fix"):
            if c in wd:
                wd[c] = pd.to_numeric(wd[c], errors="coerce").round(2)
        st.dataframe(wd.rename(columns={"p_nothing": "fail if nothing", "p_fix": "fail with fix", "lever_links": "lever / zone-sensor directions"}),
                     width="stretch", hide_index=True)

# ---------------------------------------------------------------------------------------------- scoreboard
with tab_board:
    hs = load_json("heldout_summary.json")
    if not hs:
        st.info("No held-out summary found.")
    else:
        st.subheader("Held-out benchmark: simulated plant, seeds 0-99, never used for tuning")
        names = {"oracle": "Oracle (true plant)", "correlational": "Standard ML (gradient boosting)", "single_random": "Single graph",
                 "single_map_probes": "Single graph + 3 random probes (MAP)", "dop": "Decide-or-Probe",
                 "random_probes_robust": "Robust + random probes", "zero_probe_robust": "Robust over worlds, no probes",
                 "zero_note_none": "Robust, no notes (same as above)", "dop_note_jev": "Decide-or-Probe + Jev notes",
                 "dop_note_true": "Decide-or-Probe + true target"}
        df = pd.DataFrame(hs["summary"]).T
        df.index = [names.get(i, i) for i in df.index]
        df = df[["n", "success", "harm", "p_fail", "total_cost", "probe_min"]].rename(columns={
            "success": "fix success", "harm": "made it worse", "p_fail": "true failure risk after fix", "total_cost": "mean cost", "probe_min": "probe minutes"})
        st.dataframe(df.round(2), width="stretch")
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
        order = df.sort_values("fix success").index
        for a, col, c in zip(ax, ["fix success", "made it worse", "true failure risk after fix"], [NAVY, ORANGE, GREY]):
            df.loc[order, col].plot.barh(ax=a, color=c, title=col); a.set_ylabel("")
        for a in ax[1:]:
            a.set_yticklabels([])
        plt.tight_layout(); st.pyplot(fig)
        st.subheader("Paired 95% bootstrap intervals (91 incidents)")
        rows = []
        for k, v in hs["paired"].items():
            if "[p_fail]" in k or "[harm]" in k:
                rows.append({"comparison [metric]": k.replace(" - ", " minus "), "mean difference": round(v["mean"], 3),
                             "95% interval": f"[{v['lo']:+.3f}, {v['hi']:+.3f}]", "excludes 0": "yes" if (v["lo"] > 0 or v["hi"] < 0) else "no"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("What worked: keeping rival explanations and choosing a fix that is safe in all of them. What did not: the probing step and the "
                   "Jev note evidence added no value in this benchmark.")

# ------------------------------------------------------------------------------------------------ real data
with tab_real:
    rh = load_json("real_hydraulic.json")
    if not rh:
        st.info("No real-data result file found.")
    else:
        st.subheader("UCI Hydraulic Systems rig: real measurements, 2205 cycles")
        st.write("Component conditions (cooler, valve, pump, accumulator) were set by the experimenters, so the labels are real interventions. "
                 "Each sensor's equation is fitted on 21 healthy cycles; the pattern of broken equations is used to name the degraded component, "
                 "holding out whole severity levels.")
        acc = rh["leave_one_severity_out_balanced_accuracy"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Mechanism fingerprint", f"{acc['mechanism_fingerprint']:.3f}")
        c2.metric("Raw sensor shifts", f"{acc['raw_sensor_shifts']:.3f}")
        c3.metric("Chance", f"{acc['chance']:.2f}")
        per = pd.DataFrame(rh["per_component_recall"]).T.rename(columns={"fingerprint_recall": "fingerprint recall", "raw_recall": "raw recall"})
        st.bar_chart(per)
        st.write("Most-broken sensor equations per component:", {k: [x[0] for x in v[:3]] for k, v in rh["top_broken_equations"].items()})
        st.caption("Honest reading: it works on real hardware (cooler and pump found, valve fair, accumulator weak) but is no better than raw sensor shifts.")

# --------------------------------------------------------------------------------------------- model checks
with tab_models:
    m = load_json("models.json")
    if not m:
        st.info("results/models.json not found.")
    else:
        st.subheader("Jev 1.13.0 and Groq gpt-oss-120b: live calls")
        rows = []
        for setname, label in [("handwritten", "50 notes written by the author's AI assistant (synthetic)"), ("groq_written", "100 notes written by Groq from the true event (synthetic)")]:
            for reader in ("keyword", "groq", "jev"):
                rows.append({"note set": label, "reader": reader, "accuracy": round(m[setname][reader]["accuracy"], 2)})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        g = m["guard"]
        st.write(f"Jev guard (veto only, fails closed) on {g['n']} constructed rule cases: false-allow {g['false_allow_rate']:.1%}, false-block {g['false_block_rate']:.1%}.")
        s = m["llm_stats"]
        st.write(f"Jev: {s['jev_calls']} calls, {s['jev_in']:,} input / {s['jev_out']:,} output tokens, mean {s['jev_ms']:.0f} ms. "
                 f"Groq: {s['groq_calls']} calls, {s['groq_in']:,} / {s['groq_out']:,} tokens, mean {s['groq_ms']/1000:.1f} s.")
        st.caption("No real technician-note corpus was available, so every note here is synthetic.")

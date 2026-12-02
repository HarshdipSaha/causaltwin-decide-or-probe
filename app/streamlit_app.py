"""CausalTwin: Decide-or-Probe, demo. Run: streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="CausalTwin: Decide-or-Probe", layout="wide")
NAVY, ORANGE, GREY = "#1F3864", "#E07B20", "#8A8F98"

st.markdown(f"<h2 style='color:{NAVY};margin-bottom:0'>CausalTwin: Decide-or-Probe</h2>"
            f"<div style='color:{GREY}'>One confident answer, or an honest 'the data can't decide yet, run this safe test'.</div>",
            unsafe_allow_html=True)

tab_case, tab_board, tab_models = st.tabs(["Live incident", "Scoreboard", "Language-model checks"])

# --------------------------------------------------------------------------------------- live incident
with tab_case:
    c1, c2, c3 = st.columns([1, 1, 2])
    seed = c1.number_input("Plant seed", 0, 5000, 3, 1)
    use_notes = c2.checkbox("Read technician note with Jev", True)
    go = c3.button("Run incident", type="primary")
    if go:
        from causaltwin.demo import run_case
        from causaltwin.explain import narrate, verdict_card
        with st.spinner("Discovering structure, building rival worlds, deciding... (about 20 s)"):
            case = run_case(int(seed), use_notes)
        st.session_state["case"] = case
        if case.get("ok"):
            card = verdict_card(case)
            st.session_state["card"] = card
            st.session_state["story"] = narrate(card)
    case = st.session_state.get("case")
    if case and not case.get("ok"):
        st.warning(case["reason"])
    if case and case.get("ok"):
        card, (story, used_llm) = st.session_state["card"], st.session_state["story"]
        left, right = st.columns([3, 2])
        with left:
            tl = case["timeline"]
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(tl["rk"], color=NAVY, lw=2, label="rack inlet (dev. from 26 C)")
            ax.axhline(6, color="#C0392B", ls="--", lw=1); ax.text(0, 6.15, "failure at 32 C", color="#C0392B", fontsize=8)
            ax.axhline(3, color=ORANGE, ls=":", lw=1); ax.text(0, 3.15, "alarm", color=ORANGE, fontsize=8)
            ax2 = ax.twinx()
            for lv, col in zip(["u_chw", "u_pump", "u_air"], ["#2E86AB", "#6A994E", "#9B5DE5"]):
                ax2.plot(tl[lv], color=col, lw=1, alpha=0.7, label=lv)
            ax.set_xlabel("minutes (last 90 before the alarm)"); ax.legend(loc="upper left", fontsize=7)
            st.pyplot(fig)
        with right:
            kind = card["kind"]
            colour = {"DECIDE": "#2E7D32", "UNVERIFIED": ORANGE, "ABSTAIN": "#C0392B"}.get(kind, NAVY)
            st.markdown(f"<div style='border-left:6px solid {colour};padding:8px 12px;background:#F4F6FA'>"
                        f"<b style='color:{colour}'>{kind}</b><br>{card['fix']}<br>"
                        f"<span style='color:{GREY}'>failure risk {card['failure_before']:.0%} to {card['failure_after_model']:.0%} "
                        f"· worst plausible world {card['worst_world']:.0%} · fix works in {card['worlds_ok']} worlds</span></div>",
                        unsafe_allow_html=True)
            st.caption(("Written by Groq, numbers checked in code: " if used_llm else "Template text: ") + story)
            st.caption(f"Probes run: {case['n_probes']} ({case['probe_min']} min). Ambiguity level of this plant: {case['ambiguity']} of 3.")
        st.subheader("Technician note and what Jev made of it")
        n1, n2 = st.columns([2, 3])
        n1.markdown(f"> {case['note_text']}")
        n1.caption(f"Style: {case['note_style']} · true change: {case['note_target']}")
        if case["pi"]:
            pi = {k: v for k, v in case["pi"].items() if v > 0.02}
            fig, ax = plt.subplots(figsize=(5, 2.2))
            ax.barh(list(pi.keys()), list(pi.values()), color=ORANGE)
            ax.set_xlabel("probability the change was here"); ax.invert_yaxis()
            n2.pyplot(fig)
        st.subheader("Rival explanations (worlds)")
        wd = pd.DataFrame(case["worlds"])
        wd["prior"] = wd["prior"].round(3); wd["p_nothing"] = wd["p_nothing"].round(2)
        if "p_fix" in wd:
            wd["p_fix"] = wd["p_fix"].round(2)
        wd["lever_links"] = wd["lever_links"].apply(lambda x: ", ".join(x))
        st.dataframe(wd.rename(columns={"p_nothing": "fail if nothing", "p_fix": "fail with fix"}), use_container_width=True)

# -------------------------------------------------------------------------------------------- scoreboard
with tab_board:
    files = sorted((ROOT / "results").glob("*.json"))
    files = [f for f in files if f.name.startswith(("dev", "final", "test", "heldout")) and "summary" not in f.name]
    if not files:
        st.info("No benchmark result files yet.")
    else:
        names = [f.name for f in files]
        default = names.index("heldout_0-99.json") if "heldout_0-99.json" in names else len(names) - 1
        pick = st.selectbox("Result file", names, index=default)
        res = json.loads((ROOT / "results" / pick).read_text(encoding="utf-8"))
        if not isinstance(res, list):
            st.info("Not a run file.")
            res = []
        rows = [r for x in res if not x.get("skipped") and x.get("oracle_feasible") for r in x["rows"] if "error" not in r]
        df = pd.DataFrame(rows)
        if len(df):
            g = df.groupby("policy").agg(n=("seed", "count"), success=("success", "mean"), harm=("harm", "mean"),
                                         p_fail=("p_fail", "mean"), cost=("total_cost", "mean"), probe_min=("probe_min", "mean"))
            st.dataframe(g.round(2), use_container_width=True)
            fig, ax = plt.subplots(1, 2, figsize=(9, 3))
            g["success"].sort_values().plot.barh(ax=ax[0], color=NAVY, title="fix success")
            g["harm"].sort_values().plot.barh(ax=ax[1], color=ORANGE, title="harm (worse than doing nothing)")
            plt.tight_layout(); st.pyplot(fig)
            st.caption("Each fix is applied to the hidden plant; same noise for every method (paired seeds). "
                       "Files starting with 'dev' were used to tune settings: preview only.")

# --------------------------------------------------------------------------------------- model checks
with tab_models:
    f = ROOT / "results" / "models.json"
    if f.exists():
        m = json.loads(f.read_text(encoding="utf-8"))
        st.json(m)
    else:
        st.info("results/models.json not found yet. Run `python scripts/eval_models.py`.")

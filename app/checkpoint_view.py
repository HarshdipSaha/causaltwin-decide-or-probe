"""Replay the frozen independent CartPole experiment without simulator dependencies."""
import json

import pandas as pd
import streamlit as st


SCENARIOS = {
    "stress_hold8": "Stressed start · hold for 8 steps",
    "stress_hold4": "Stressed start · hold for 4 steps",
    "default_hold8": "Default start · hold for 8 steps",
}
FORCE = {0: "Left", 1: "Right"}


def _status(outcome):
    if outcome["failed"]:
        return f"Failed at step {outcome['steps']}"
    return f"Balanced through step {outcome['steps']}"


def checkpoint_evidence(results):
    artifact = results / "checkpoint_reading_fresh.json"
    if not artifact.exists():
        return
    tasks = json.loads(artifact.read_text(encoding="utf-8"))["tasks"]
    st.subheader("Does the next reading change the outcome?")
    st.write("In Gymnasium CartPole, both controllers apply the same opening push. "
             "One then receives the pole’s angular velocity before choosing the direction to hold.")
    primary = tasks["stress_hold8"]["summary"]
    a, b, c = st.columns(3)
    a.metric("Failure without the reading", f"{primary['blind_failures'] / primary['pairs']:.1%}")
    b.metric("Failure with the reading", f"{primary['fresh_failures'] / primary['pairs']:.1%}")
    c.metric("Cases rescued", f"{primary['helped']} of {primary['pairs']:,}")
    st.caption(f"Primary stressed-start test · {primary['harmed']} outcomes worsened. "
               "Both policies use the same feedback controller after the hold.")

    with st.expander("Compare all scenarios and baselines"):
        rows = []
        for key, label in SCENARIOS.items():
            summary = tasks[key]["summary"]
            count = summary["pairs"]
            rows.append({
                "Scenario": label,
                "Learned blind": summary["blind_failures"] / count,
                "Informed blind": summary["fresh_vs_prior_blind"]["blind_failures"] / count,
                "Older reading": summary["fresh_vs_stale"]["blind_failures"] / count,
                "New reading": summary["fresh_failures"] / count,
                "Shuffled reading": summary["shuffled_reading_failures"] / count,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            field: st.column_config.NumberColumn(format="percent")
            for field in rows[0] if field != "Scenario"
        })
        st.caption("The informed blind policy uses the simulator and the known distribution of possible rates. "
                   "The older reading is the angular velocity immediately before the first push.")
    rescued = [row for row in tasks["stress_hold8"]["incidents"] if row["blind"]["failed"] and not row["fresh"]["failed"]]
    if rescued:
        with st.expander("Replay a matched intervention", expanded=True):
            choice = st.selectbox("Rescued simulator case", rescued, key="checkpoint-reading-case",
                                  format_func=lambda row: f"Seed {row['seed']}")
            st.write(f"Both start with **{FORCE[int(choice['before'][3])]}**. "
                     f"The new reading is **{choice['reading']:+.2f} rad/s**.")
            left, right = st.columns(2)
            left.metric("Without the reading", FORCE[choice["blind"]["action"]], _status(choice["blind"]),
                        delta_color="off")
            right.metric("With the reading", FORCE[choice["fresh"]["action"]], _status(choice["fresh"]),
                         delta_color="off")
    st.caption("Independent third-party simulator with custom stress resets and a fixed actuator hold. "
               "Results apply to this missing-sensor task.")

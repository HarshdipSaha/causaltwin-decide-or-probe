"""Read-only evidence from the independent thermal pilot."""
import json

import pandas as pd
import streamlit as st


def boptest_evidence(results):
    studies = {label: prefix for label, prefix in (
        ("Airflow diagnostic under actuator faults", "boptest_airflow"),
        ("Room-temperature diagnostic", "boptest_probe"),
    ) if (results / f"{prefix}_pilot.json").exists()}
    if not studies:
        return
    with st.expander("Independent cooling test · BOPTEST BESTEST Air"):
        study = st.selectbox("Cooling study", list(studies), key="boptest-study")
        prefix = studies[study]
        pilot = json.loads((results / f"{prefix}_pilot.json").read_text(encoding="utf-8"))
        gate = pilot["gate"]
        fresh_path = results / f"{prefix}_fresh.json"
        sensor = "actual airflow" if prefix == "boptest_airflow" else "room temperature"
        st.write("Two policies ran the same opening cooling command in an independently authored building emulator. "
                 f"One policy used the new {sensor} reading to choose the follow-up.")
        columns = st.columns(3)
        columns[0].metric("Completed pilot cases", f"{gate['completed']}/{gate['attempted']}")
        columns[1].metric("Different follow-up choices", gate["choices_changed"])
        columns[2].metric("Additional targets met", gate["rescued"] - gate["worsened"])
        if fresh_path.exists():
            fresh = json.loads(fresh_path.read_text(encoding="utf-8"))
            comparison = fresh["comparisons"]["blind"]
            st.write(f"Held-out success: {comparison['reading_success']} with the reading and "
                     f"{comparison['reference_success']} without it, across {len(fresh['days'])} reserved cases.")
        elif not gate["proceed"]:
            st.info("The pilot missed the predeclared criterion. The reserved days are still unused.")
        else:
            st.info("The pilot passed. Results on the reserved days are pending.")
        days = [day for day in pilot["days"] if "branches" in day]
        if days:
            day = st.selectbox("Development case", days,
                               format_func=lambda row: f"{row['day']} · {row['restriction']}" if "restriction" in row
                               else str(row["day"]), key=f"{prefix}-day")
            low, high = day["branches"]
            st.line_chart(pd.DataFrame({
                "Lower airflow": [z["zone_c"] for z in low["readings"]],
                "Higher airflow": [z["zone_c"] for z in high["readings"]],
                "Immediate feedback": [z["zone_c"] for z in day["engineering"]["readings"]],
            }, index=[0, 15, 30, 45, 60, 75]), x_label="Minutes after cooling decision",
                y_label="Simulated room temperature (°C)")
            st.caption("The two staged branches share the 15-minute pulse. "
                       "This is a replay from the building emulator.")

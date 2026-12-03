"""Display saved evaluation artifacts without loading credentials or running APIs."""
import json

import pandas as pd
import streamlit as st


def load(root, name):
    path = root / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def external_and_scaling(root):
    nasa = load(root, "cmapss_external.json")
    if nasa:
        with st.expander("External predictive check · NASA C-MAPSS FD001 (simulated engines)"):
            st.write("100 official held-out engine endpoints. Predict whether remaining life is at most 30 cycles; fit only on the separate 100 training engines. This is a predictive diagnostic check, not intervention validation or field hardware.")
            rows = [{"Model": k, "AUROC": v["auroc"], "Balanced accuracy": v["balanced_accuracy"],
                     "Brier score": v["brier_score"], **v["confusion"]} for k, v in nasa["models"].items()]
            st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
            st.caption("Mechanism residuals tie raw sensors on balanced accuracy; no superiority claim. Fixed models and threshold, no test-set tuning. Early-life reference does not verify health. Raw dataset hashes, protocol and per-engine predictions are published.")
            st.link_button("NASA dataset and provenance", "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data")
    scaling = load(root, "discovery_scaling.json")
    if scaling:
        with st.expander("Discovery scaling · 9, 25, 50 and 100 sensors"):
            rows = [{"Sensors": s["sensor_count"], "Completed": s["completed_replicates"],
                     "Mean discovery seconds": s["discovery_seconds"]["mean"],
                     "Mean peak RAM (MiB)": s["peak_rss_bytes"]["mean"] / 2**20,
                     "Cross-lag precision": s["cross_lag1.precision"]["mean"],
                     "Cross-lag recall": s["cross_lag1.recall"]["mean"],
                     "False contemporaneous adjacencies": s["contemporaneous_false_adjacencies"]["mean"],
                     "Timeouts": s["timeouts"], "Errors": s["errors"]} for s in scaling["summaries"]]
            st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
            st.caption("Three fixed seeds per size, 1,500 samples, sparse linear Gaussian VAR(1), single-thread BLAS, isolated workers. No hidden confounders or site topology. Cross-lag precision excludes the separately reported false contemporaneous edges. This measures PCMCI+ discovery only; the intervention planner and upload schema remain cooling-specific.")


def live_models(root):
    report = load(root, "live_notes_summary.json")
    if not report:
        return
    st.subheader("Fresh live API evaluation · seeds 700–723")
    stats = report["api_stats"]
    st.write(f'{stats["groq_calls"]} fresh Groq and {stats["jev_calls"]} fresh Jev successful completions; '
             f'{stats["cache_hits"]} cache hits. Requests ran locally using configured credentials; this cloud page reads saved evidence.')
    rows = [{"Reader": k, "Notes": v["n"], "Correct": v["correct_n"],
             "Accuracy": v["accuracy_including_reader_failures"], "Reader failures": v["reader_failures"]}
            for k, v in report["reader_accuracy"].items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    outcomes = [{"Policy": p, "Incidents": v["n"], "Success": v["success"], "Harm": v["harm"],
                 "True risk": v["p_fail"], "Verified outputs": v["verified_n"]}
                for p, v in report["summary"].items() if p != "oracle"]
    st.dataframe(pd.DataFrame(outcomes).round(3), hide_index=True, width="stretch")
    g = report["guard"]
    st.write(f'Jev veto guard: {g["fresh_completions"]}/{g["n"]} fresh completions; '
             f'{g["false_allow_n"]}/5 forbidden actions allowed; {g["false_block_n"]}/5 allowed actions blocked.')
    st.caption("Synthetic notes and constructed rules; small separate cohort, not a technician corpus. Notes did not improve observed success. The true-target row is a privileged control. Guard checks are separate from the policy ablation. Provider completion counts exclude preflight and do not count unsuccessful SDK retry attempts.")
    with st.expander("Measured API latency and token usage"):
        st.dataframe(pd.DataFrame([{"Provider": p, "Completions": stats[f"{p}_calls"],
                                  "Input tokens": stats[f"{p}_in"], "Output tokens": stats[f"{p}_out"],
                                  "Mean ms": stats[f"{p}_ms"]["mean"], "p95 ms": stats[f"{p}_ms"]["p95"]}
                                 for p in ["groq", "jev"]]).round(1), hide_index=True, width="stretch")

"""CausalTwin: Robust Decisions, demo app.
The public demo selects precomputed interventions (no keys, light dependencies).
Run: streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
REPO = "https://github.com/HarshdipSaha/causaltwin-decide-or-probe"
st.set_page_config(page_title="CausalTwin: Robust Decisions", layout="wide")
st.markdown(f"<style>{(ROOT / 'app/console.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.markdown(f"""
<nav class="ct-masthead" aria-label="Project links">
  <span>SNH’26 / AI Track</span>
  <div class="ct-links">
    <a href="{REPO}/blob/main/docs/live-input.md" target="_blank" rel="noopener noreferrer">Log format</a>
    <a href="{REPO}" target="_blank" rel="noopener noreferrer">GitHub</a>
  </div>
</nav>
<div class="ct-hero">
  <div>
    <h1>CausalTwin: <span>Robust Decisions</span></h1>
    <p>Replay a cooling incident, try a setpoint change, and see where the causal models disagree.</p>
  </div>
  <section class="ct-evidence" aria-labelledby="ct-evidence-heading">
    <h2 id="ct-evidence-heading">Evidence sources</h2>
    <dl>
      <div><dt>Cooling replays</dt><dd>Simulated plant</dd></div>
      <div><dt>Maintenance notes</dt><dd>Synthetic</dd></div>
      <div><dt>Real data</dt><dd>Recorded hardware experiments</dd></div>
    </dl>
  </section>
</div>
""", unsafe_allow_html=True)

tab_case, tab_trajectory, tab_feedback, tab_upload, tab_board, tab_real, tab_models = st.tabs(["Incident", "Trajectory policy", "Act, observe, correct", "Analyse logs", "Scoreboard", "Real data", "Language-model checks"])


def load_json(name):
    f = RES / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def mechanism_diagnostic(result):
    audit = (result or {}).get('mechanism_audit')
    if audit is None:
        return
    with st.expander('Compare mechanism families · observational diagnostic'):
        if not audit.get('available'):
            st.caption('Mechanism comparison unavailable: ' + audit.get('reason', 'Insufficient independent observations.'))
            return
        st.caption(f"Single reference graph: {audit['graph']}. "
                   f"{audit['training_rows']} training rows; {audit['independent_test_rows']} held-out later test rows. "
                   'This is an observational prediction diagnostic, not an intervention trial.')
        st.markdown('**Conditional one-step prediction**')
        conditional = audit['conditional_one_step']
        left, right = st.columns(2)
        left.metric('Linear one-step MAE', f"{conditional['linear_mae']:.3f}")
        right.metric('Selected-family one-step MAE', f"{conditional['nonlinear_mae']:.3f}")
        st.caption('Conditions on measured parent values at each test row. These averages combine signals in their native units; '
                   'per-signal errors appear below.')
        st.markdown('**Recursive rack prediction**')
        recursive = audit['recursive_rack_mae']
        left, right = st.columns(2)
        left.metric('Linear recursive rack MAE', f"{recursive['linear']:.3f} °C")
        right.metric('Selected-family recursive rack MAE', f"{recursive['nonlinear']:.3f} °C")
        st.caption('Forecasts use only history before each reserved block. Better conditional one-step fit may not improve recursive forecasts.')
        per_node = conditional['per_node_mae']
        st.dataframe(pd.DataFrame([{
            'Signal': node, 'Selected family': report['selected_family'],
            'Linear one-step MAE': per_node['linear'].get(node),
            'Selected-family one-step MAE': per_node['nonlinear'].get(node),
        } for node, report in audit['mechanisms'].items()]), hide_index=True, width='stretch')
        st.caption('The selected-family comparison can retain a linear equation for a signal. ' + audit['limitation'])
        st.write('Existing action-risk estimates and recommendations still use the linear reference worlds. '
                 'This diagnostic does not promote a new controller or establish intervention-risk calibration or field safety.')


def light_tunnel_evidence():
    result = load_json('light_tunnel_results.json')
    if not result or result.get('status') != 'complete':
        return
    st.subheader('Causal Chambers light tunnel · real hardware interventions')
    st.write(f"{result['whole_heldout_experiments']} whole held-out RGB experiments, "
             f"{result['heldout_measurements']:,} measurements. Models use only "
             f"{result['reference_training_rows']:,} reference measurements for fitting and family selection.")
    selected = result['reference_model_reports']['selected_family']['selected_family']
    losses = sum(experiment['methods']['selected_family']['rmse'] > experiment['methods']['linear']['rmse']
                 for experiment in result['experiments'])
    st.warning(f"The reference-selected {selected} model lost to the linear baseline in "
               f"{losses}/{len(result['experiments'])} held-out experiments by RMSE. "
               'Reference tuning gains did not establish intervention extrapolation accuracy.')
    names = {'selected_family': f'Selected family ({selected})', 'linear': 'Linear reference',
             'constant_engineering': 'Constant reference mean'}
    st.dataframe(pd.DataFrame([{
        'Model': names[method], 'Mean experiment RMSE': values['mean_experiment_rmse'],
        'Mean absolute shift-prediction error': values['mean_effect_absolute_error'],
    } for method, values in result['summary'].items()]), hide_index=True, width='stretch')
    st.caption('Errors use recorded ir_1 sensor units; each experiment has equal weight. Shift prediction compares '
               'experiment means with the reference mean. All six interventions extrapolate beyond reference RGB support.')
    st.caption('Published physical Causal Chambers data, not a new hardware trial. Acquisition uses SET followed by measurement '
               'without an explicit settling delay: this is a protocol-matched response comparison, not an equilibrium estimate '
               'or an individual counterfactual. Six fixed experiments support descriptive results only.')
    st.write('This adverse result does not support promoting the nonlinear model to a controller, cooling-system transfer, '
             'or an intervention-safety claim.')
    st.caption('Data: Gamella, Peters and Buehlmann (2025), Causal Chambers; CC BY 4.0.')
    st.link_button('Primary dataset and acquisition protocol',
                   'https://github.com/juangamella/causal-chamber/tree/main/datasets/lt_interventions_standard_v1')
    st.link_button('Our frozen light-tunnel evaluation protocol',
                   'https://github.com/HarshdipSaha/causaltwin-decide-or-probe/blob/main/docs/external-light-tunnel-protocol.md')


from app.operator_view import incident, scoreboard

with tab_case:
    incident(RES)
with tab_board:
    scoreboard(RES)
with tab_upload:
    from app.upload_view import uploaded_logs
    current_analysis = uploaded_logs(RES)
    mechanism_diagnostic(current_analysis)
with tab_trajectory:
    from app.trajectory_view import trajectory_incident
    trajectory_incident(RES)
with tab_feedback:
    from app.boptest_view import boptest_evidence
    from app.checkpoint_view import checkpoint_evidence
    from app.commissioned_view import commissioned_evidence
    from app.feedback_view import feedback_evidence
    boptest_evidence(RES)
    checkpoint_evidence(RES)
    commissioned_evidence(RES)
    feedback_evidence(RES)

# ------------------------------------------------------------------------------------------------ real data
with tab_real:
    light_tunnel_evidence()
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
    from app.benchmark_evidence import live_models
    live_models(RES)
    m = load_json("models.json")
    if not m:
        st.info("results/models.json not found.")
    else:
        st.subheader("Earlier model checks · synthetic notes")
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

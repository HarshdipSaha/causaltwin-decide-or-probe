"""Analyse cooling logs in the current session, without claiming hidden outcomes."""
import hashlib
import io
import json

import numpy as np
import pandas as pd
import streamlit as st

from app.operator_view import LEVERS, VERDICTS
from causaltwin.observed import MAX_ROWS, validate_logs


def uploaded_logs(root):
    st.subheader("Analyse cooling-system logs")
    st.write("Run discovery and intervention predictions on observations you supply. This model uses the documented cooling-system topology and units below.")
    with st.expander("Required columns, units and assumptions", expanded=False):
        st.code("load,u_chw,u_pump,u_air,s_chw,s_pump,s_air,fn,rk")
        st.write("One row per minute, in time order; 300–5,000 rows. Temperatures are deviations from nominal (rack nominal 26°C). "
                 "Levers are signed cooling effort: positive means more cooling; their operating range is 12 effort units. "
                 "load is an external input. The three local sensors lie on the corresponding cooling paths to the rack. "
                 "Do not upload unrelated sensor data under these column names.")
        st.write("Optional: timestamp (regular one-minute cadence); ev_deploy (numeric load impulse); "
                 "ev_maint (0 before one maintenance event, 1 afterward). Without a maintenance event the fit assumes one regime. "
                 "All required columns must vary. Missing/irregular data is rejected rather than silently imputed.")
    sample = root.parent / "data/example_cooling.csv"
    source = st.radio("Log source", ["Example simulated CSV", "Upload my cooling logs"], horizontal=True)
    raw = None
    if source == "Example simulated CSV":
        st.caption("Synthetic example from development seed 1000. This is an input demonstration, not additional real-world validation.")
        if sample.exists():
            raw = sample.read_bytes()
            st.download_button("Download example CSV", raw, "example_cooling.csv", "text/csv")
        else:
            st.info("Example CSV is being prepared.")
    else:
        upload = st.file_uploader("Cooling log CSV (maximum 2 MB)", type=['csv'])
        if upload is not None:
            if upload.size > 2 * 1024 * 1024:
                st.error("CSV exceeds 2 MB. Export at most 5,000 one-minute rows.")
                return
            raw = upload.getvalue()
    if raw is None:
        return
    try:
        frame = validate_logs(pd.read_csv(io.BytesIO(raw), nrows=MAX_ROWS + 1))
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(str(exc))
        return
    st.caption(f"Validated {len(frame)} rows. Uploaded data and results stay in session memory; this app does not write them to the repository or an external model API.")
    if frame['rk'].iloc[-1] > 6:
        st.warning("The last measured rack temperature already exceeds 32°C. A future-risk forecast cannot undo an existing threshold breach.")
    confirmed = st.checkbox("These logs use the cooling topology, one-minute cadence and units described above.")
    digest = hashlib.sha256(raw).hexdigest()
    if st.button("Discover and analyse these logs", type="primary", disabled=not confirmed):
        from causaltwin.observed import analyse_logs
        try:
            with st.spinner("Discovering graph extensions, fitting worlds and evaluating interventions…"):
                result = analyse_logs(frame)
            st.session_state['observed_result'] = {'digest': digest, 'result': result}
        except ImportError as exc:
            st.error(f"Live discovery dependency is unavailable: {exc}. Install the repository requirements and restart the app.")
            return
        except (ValueError, np.linalg.LinAlgError) as exc:
            st.error(f"Could not fit these logs: {exc}")
            return
    saved = st.session_state.get('observed_result')
    if not saved or saved['digest'] != digest:
        return
    result = saved['result']
    st.write(f'{len(result["worlds"])} worlds fitted in {result["elapsed_s"]:.2f} s. '
             f'Verdict: **{VERDICTS.get(result["kind"],result["kind"])}**.')
    st.caption(result['reason'])
    f = result['fix']
    st.write("No action recommended." if not f else f'Change {LEVERS[f[0]].lower()} by {f[1]:+.2f} cooling-effort units. '
             f'Model risk {result["model_risk"]:.1%}; worst checked world {result["worst_checked_risk"]:.1%}.')
    st.warning("Predictions are uncalibrated for this upload. Model checks do not establish operational safety. "
               "No hidden-plant outcome, fix success or harm measurement is available for uploaded data.")
    c1,c2 = st.columns(2)
    lv = c1.selectbox("Trial lever",list(LEVERS),format_func=LEVERS.get)
    pct = c2.slider("Trial cooling increase (% of operating range)",1,30,10)
    trial = next(a for a in result['actions'] if a['fix'] and a['fix'][0]==lv and abs(a['fix'][1]-pct/100*12)<1e-8)
    baseline=result['actions'][0]
    st.write(f'Trial predicted risk: **{trial["risk"]:.1%}**; no-change model risk: **{baseline["risk"]:.1%}**.')
    st.line_chart(pd.DataFrame({'No change':np.array(baseline['forecast']['rk'])+26,
                                'Trial change':np.array(trial['forecast']['rk'])+26,
                                'Threshold':np.full(30,32)},index=range(1,31)),
                  x_label='Minutes after decision',y_label='Predicted mean rack inlet °C')
    st.caption("Weighted mean trajectories are not prediction intervals. Worst-case/no-harm checks cover worlds with weight ≥5% (all if none qualifies); all worlds enter weighted risk.")
    with st.expander("Per-world model risk"):
        st.dataframe(pd.DataFrame([{'World':w['name'],'Weight':w['weight'],'No-change risk':baseline['world_risks'][i],
                                   'Trial risk':trial['world_risks'][i]} for i,w in enumerate(result['worlds'])]),
                     hide_index=True,width='stretch')
    st.download_button("Download analysis JSON",json.dumps(result,indent=2),"cooling_analysis.json","application/json")

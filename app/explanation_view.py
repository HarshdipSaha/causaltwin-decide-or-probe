"""Shared rendering of the exported operator explanation, without model execution."""
import pandas as pd
import streamlit as st

from causaltwin.operator import LEVERS


def operator_explanation(report):
    st.markdown('#### Operator next steps')
    action = report['recommended_action']
    if action['mode'].startswith('ESCALATE'):
        st.warning(action['instruction'])
    else:
        st.info(action['instruction'])
    st.caption('Decision support only. An operator must authorize any plant change. '
               'Human operator review: pending; no feedback has been recorded.')
    with st.expander('Assumptions and uncertainty'):
        for assumption in report['assumptions']:
            st.write('• ' + assumption)
        for limitation in report['uncertainty']['limitations']:
            st.write('• ' + limitation)
        st.write('Forecast readiness: ' + report['uncertainty']['forecast_readiness']['status'] +
                 ' · observational forecasts only. Empirical intervention safety: unavailable.')
    with st.expander('Why alternatives were not recommended'):
        rows = []
        for alternative in report['rejected_alternatives']:
            fix = alternative['fix']
            rows.append({
                'Alternative': 'No change' if fix is None else f'{LEVERS.get(fix[0], fix[0])} {fix[1]:+.2f}',
                'Model risk': alternative['model_estimated_failure_risk'],
                'Worst checked world': alternative['worst_checked_world_risk'],
                'Numerical checks pass': alternative['model_checks_passed'],
                'Reason': ' '.join(r['text'] for r in alternative['reasons']),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.markdown('**Evidence that would change this recommendation**')
    for item in report['evidence_that_would_change_recommendation']:
        st.write('• ' + item['evidence'] + ' ' + item['decision_change'])
    with st.expander('Monitoring and escalation instructions', expanded=True):
        for instruction in report['monitoring']['instructions']:
            st.write('• ' + instruction)
        st.write('Escalate to: ' + report['escalation']['owner'])
        for trigger in report['escalation']['triggers']:
            st.write('• ' + trigger)
        st.write(report['escalation']['instructions'])

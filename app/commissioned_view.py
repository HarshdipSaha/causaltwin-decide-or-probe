"""Read-only view of the commissioned Decide-or-Probe simulation."""
import json

import pandas as pd
import streamlit as st


NAMES = {
    'observational_immediate': 'Immediate · ordinary logs',
    'commissioned_immediate': 'Immediate · with commissioning',
    'decide_or_probe': 'Decide-or-Probe · with commissioning',
    'ignore_probe_observation': 'Same pulse · ignore the reading',
}


def _command(commands, index):
    values = commands[index]
    return ', '.join(f'{lever} at {value:+.2f}' for lever, value in values.items()) or 'Automatic control'


def commissioned_evidence(results):
    artifact = results / 'commissioned_dop_fresh.json'
    if not artifact.exists():
        return
    report = json.loads(artifact.read_text(encoding='utf-8'))
    summary = report['summary']
    st.subheader('Decide-or-Probe with commissioning data')
    st.write('A new controller learns actuator response from randomized commissioning runs in the cooling simulator. '
             'It compares acting immediately with a four-minute cooling pulse and a planned follow-up.')
    st.caption(f"{summary['eligible']} eligible of {summary['attempted']} attempted incidents. "
               f"{summary['excluded']} generator exclusions and {summary['errors']} errors. "
               'The observational baseline uses ordinary logs. The other policies share the commissioning runs.')
    rows = []
    for name, label in NAMES.items():
        outcomes = summary['policies'][name]
        rows.append({
            'Policy': label,
            'Simulator risk': outcomes['risk']['mean'],
            'Risk error': outcomes['absolute_risk_error']['mean'],
            'Resolved': outcomes['success']['mean'],
            'Effort cost': outcomes['cost']['mean'],
            'Staged incidents': outcomes['staged'],
            'Reading-dependent incidents': outcomes['adaptive'],
        })
    display = pd.DataFrame(rows)
    st.dataframe(display, hide_index=True, width='stretch', column_config={
        key: st.column_config.NumberColumn(format='percent')
        for key in ('Simulator risk', 'Risk error', 'Resolved')
    })
    difference = summary['comparisons']['decide_or_probe_minus_ignore_probe_observation']['risk']['mean']
    if difference == 0:
        st.caption('Ignoring the reading produced the same mean failure risk in this pilot.')
    choices = [row for row in report['incidents'] if 'policies' in row]
    if not choices:
        return
    with st.expander('Inspect a frozen incident'):
        choices.sort(key=lambda row: (-row['policies']['decide_or_probe']['adaptive'],
                                     -row['policies']['decide_or_probe']['policy']['minutes'], row['seed']))
        record = st.selectbox('Incident', choices, key='commissioned-replay',
                              format_func=lambda row: f"Seed {row['seed']} · {row['stratum'].replace('_', ' ')}")
        outcome = record['policies']['decide_or_probe']
        choice = outcome['policy']
        commands = record['commands']
        first = _command(commands, choice['first'])
        if not choice['minutes']:
            st.write(f"Immediate plan: {first} for the {record['horizon']}-minute horizon.")
        else:
            st.write(f"First {choice['minutes']} minutes: {first}.")
            cool = _command(commands, choice['cool'])
            warm = _command(commands, choice['warm'])
            if choice['cool'] == choice['warm']:
                st.write(f'Follow-up: {cool}. The same follow-up applies to either reading.')
            else:
                st.write(f"At {choice['threshold'] + 26:.2f} °C or below, use {cool}. Above it, use {warm}.")
                st.caption(f"The warmer branch was used in {outcome['warm_fraction']:.1%} of simulator paths.")
            st.caption(f"{outcome['prefix_failure']:.1%} of simulator paths crossed the failure threshold during the pulse.")
        st.write(f"Model failure estimate {outcome['model_risk']:.1%}. "
                 f"Measured simulator failure frequency {outcome['risk']:.1%}.")
        st.caption('Frozen simulated evidence. Field use requires site-specific commissioning data and operating limits.')

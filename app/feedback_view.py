"""Saved experimental feedback evidence; no controller or simulator executes here."""
from copy import deepcopy
import json

import pandas as pd
import streamlit as st

POLICIES = {'guarded': 'Guarded correction', 'unguarded': 'Correction without guard',
            'robust_immediate': 'Exact incumbent continuation', 'engineering_pd': 'Sensor-only engineering PD'}


def load(root, name):
    path = root / name
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def model_explanation(record, row):
    """Whitelist model-side command evidence, ignoring hidden outcome fields.

    Even nested correction fields are selected explicitly. Human authorization
    and an uploaded-log readiness audit cannot be inferred from a saved replay.
    """
    correction = row.get('correction', {})
    fields = ['kind', 'candidate_fix', 'incumbent_fix', 'selected_fix', 'changed',
              'model_risk', 'incumbent_model_risk', 'candidate_model_risk',
              'model_risk_difference_upper', 'model_utility_gain_lower', 'model_guard_passed',
              'world_point_no_harm', 'validation_samples', 'risk_bound_method', 'discordance_counts',
              'reason', 'confidence_scope', 'backup_status']
    horizon, elapsed = record['horizon'], row['elapsed']
    return {
        'schema_version': 'feedback-operator-review-v1', 'policy_version': 'act-observe-correct-v1',
        'seed': record['seed'], 'branch': row.get('branch'), 'horizon_minutes': horizon,
        'elapsed_minutes': elapsed, 'original_base': deepcopy(row['original_base']),
        'initial_fix': deepcopy(row.get('initial_fix')), 'final_fix': deepcopy(row.get('final_fix')),
        'initial_forced_absolute': deepcopy(row.get('initial_forced_absolute')),
        'final_forced_absolute': deepcopy(row.get('final_forced_absolute')),
        'correction': {key: deepcopy(correction[key]) for key in fields if key in correction},
        'execution_authorized': False, 'forecast_readiness': 'NOT_EVALUATED',
        'empirical_intervention_safety': 'NOT_ESTABLISHED',
        'assumptions': [
            'Documented cooling topology and one-minute sensor cadence apply; temperatures are deviations from nominal, with rack nominal 26°C and failure threshold 32°C.',
            'Positive effort means more cooling. The original one-lever menu and site-specific absolute command limits apply.',
            'All commands are original-base plus the selected increment. Retaining the incumbent means holding its exact absolute command, not releasing it or adding another increment.',
            f'The initial command is active for up to two observed minutes, stopping sooner at a failure or deadline; the {horizon}-minute episode includes that time and {horizon-elapsed} minutes remain at this checkpoint.',
            'The fitted world family, current regime and modeled disturbances may miss mechanisms shared by every world.',
            'The paired selected-candidate comparison concerns Monte Carlo error conditional on the fitted mixture. It does not bound model error, whole-policy risk or field safety.',
            'A relative guard approval can coexist with high absolute modeled risk. Retaining the incumbent does not establish a safe backup.',
        ],
        'evidence_that_would_change_recommendation': [
            'Current-regime logs of commands and achieved sensor/actuator responses, plus independent intervention-risk calibration, could invalidate the predicted correction or incumbent effect.',
            'Independent model-error or mechanism evidence could require a new model family; more simulation samples or posterior agreement cannot repair a missing mechanism.',
            'Verified absolute limits, actuator direction/latency, remaining deadline and an approved site rollback/escalation procedure are required before any operator-authorized change.',
        ],
        'monitoring': {'cadence_minutes': 1, 'remaining_minutes': horizon-elapsed,
                       'instruction': 'Inspect rack/local sensors, load and achieved actuator settings at each one-minute sample; follow faster site monitoring if required. Reassess at every change without waiting for the horizon.'},
        'escalation': {'owner': 'Responsible site operator / facilities incident lead; site contact required.',
                       'triggers': ['Measured rack inlet exceeds 32°C or a stricter site alarm is reached.',
                                    'Temperature worsens, response is absent/reversed, observations contradict the model, data is stale or no reviewed action fits the deadline.'],
                       'instruction': 'Notify the responsible operator and follow the site incident/stabilization procedure immediately. Use a preapproved rollback only when safe; the app supplies no universally safe fallback setpoint.'},
        'operator_review': {'status': 'PENDING_REAL_HUMAN_REVIEW', 'feedback_recorded': False},
    }


def command_label(command):
    if not command:
        return 'No forced command recorded; releasing a command is distinct from holding it.'
    return ', '.join(f'{lever} = {value:+.3f} effort units' for lever, value in command.items())


def summary_view(report):
    st.markdown('#### All-requested simulator comparison')
    st.write(f"{report['requested_incidents']} requested incidents; {report['generator_exclusions']} generator exclusions; "
             f"{report['preparation_errors']} preparation errors.")
    st.caption(report['denominator_note'])
    rows = []
    for policy, result in report['policies'].items():
        interval = result['operational_risk_error_as_failure']
        rows.append({'Policy': POLICIES.get(policy, policy), 'Mean operational risk': interval['mean'] if interval else None,
                     'Interval lower': interval['lo'] if interval else None, 'Interval upper': interval['hi'] if interval else None,
                     'Errors': result.get('errors'), 'Success': result.get('success'),
                     'Action coverage': result.get('action_coverage'), 'Final action coverage': result.get('final_action_coverage'),
                     'Duration-weighted cost': result.get('total_cost'), 'Correction fraction': result.get('changed'),
                     'Model guard acceptance': result.get('model_guard_passed'), 'Harm': result.get('harm'),
                     'Prefix failure': result.get('prefix_failure'), 'Missed recoverable': result.get('missed_recoverable_rate'),
                     'Execution/scoring seconds': result.get('execution_and_scoring_s')})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption(report['uncertainty_note'])
    comparisons = []
    for name, interval in report.get('comparisons', {}).items():
        if not interval:
            continue
        comparator = POLICIES.get(name.removeprefix('guarded_minus_'), name)
        comparisons.append({'Comparator': comparator, 'Guarded minus comparator risk': interval['mean'],
                            'Lower': interval['lo'], 'Upper': interval['hi'], 'Confidence': interval.get('confidence')})
        if interval['lo'] <= 0 <= interval['hi']:
            st.write(f'The guarded comparison with {comparator} crosses zero and does not establish an advantage.')
    if comparisons:
        st.dataframe(pd.DataFrame(comparisons), hide_index=True, width='stretch')
        st.caption('Negative differences favor guarded correction in this simulator cohort. Primary comparisons use 97.5% intervals each; the unguarded comparison is secondary. No field-safety or deployment claim follows.')
    st.download_button('Download feedback comparison', json.dumps(report, indent=2), 'feedback_summary.json', 'application/json')


def feedback_evidence(root):
    st.subheader('Act, observe, correct · experimental saved simulation')
    st.write('Apply the immediate robust command, keep it active during a fixed two-minute observation, then compare one guarded correction '
             'with exact original-base incumbent continuation for the remaining deadline.')
    st.caption('Saved experimental simulator evidence only; no field guarantee. This page executes no plant control or simulation; '
               'live uploads remain immediate-only. Human operator review: pending. The new controller is not promoted to the live default.')
    report, records = load(root, 'feedback_summary.json'), load(root, 'feedback_results.json')
    if report:
        summary_view(report)
    else:
        st.info('Feedback comparison pending: the saved study summary is not available yet.')
    if not records:
        st.info('Feedback incident replays pending: no saved incident results are available yet.')
        return
    available = [record for record in records if any(row.get('policy') == 'guarded' and 'error' not in row for row in record.get('rows', []))]
    available.sort(key=lambda record: not any(row.get('policy')=='guarded' and row.get('changed')
                                             and 'error' not in row for row in record.get('rows',[])))
    st.caption(f'{len(available)} of {len(records)} requested incidents have guarded branches available for replay. '
               'Replay availability is not success; errors and exclusions stay in the summary denominator.')
    if not available:
        st.info('No guarded branch is available for replay; retain the reported exclusions/errors.')
        return
    labels = {f"Seed {record['seed']} · {record['stratum'].replace('_', ' ')}": record for record in available}
    st.caption('Example ordering prioritizes recorded corrections after evaluation; it is not a random sample. All available incidents remain selectable.')
    record = labels[st.selectbox('Feedback incident', list(labels))]
    branches = [row for row in record['rows'] if row.get('policy') == 'guarded' and 'error' not in row]
    default_branch=next((i for i,row in enumerate(branches) if row.get('changed')),0)
    selected = st.selectbox('Feedback observation branch', list(range(len(branches))), index=default_branch,
                            format_func=lambda i: f"Branch {branches[i].get('branch', i)}", key=f"feedback_branch_{record['seed']}")
    row = branches[selected]
    explanation = model_explanation(record, row)
    st.write('**Initial absolute command:** ' + command_label(explanation['initial_forced_absolute']))
    st.write('**Final absolute command:** ' + command_label(explanation['final_forced_absolute']))
    st.caption('Each forced value is anchored to the original incident base. Keeping the incumbent does not add the increment again; '
               'releasing all forcing is a distinct action.')
    correction = explanation['correction']
    if correction:
        st.write(correction.get('reason', 'Inspect the saved model comparison.'))
        if correction.get('model_risk_difference_upper') is not None:
            st.write(f"Candidate-minus-incumbent risk upper bound: **{correction['model_risk_difference_upper']:+.4f}** "
                     '(failure-probability units, conditional fitted-mixture Monte Carlo only).')
        if correction.get('model_utility_gain_lower') is not None:
            st.write(f"Model utility-gain lower bound: {correction['model_utility_gain_lower']:+.4f}; "
                     f"model guard accepted: {bool(correction.get('model_guard_passed'))}.")
        if correction.get('backup_status') == 'NO_MODEL_FEASIBLE_BACKUP_ESTABLISHED':
            st.warning('No model-feasible backup established. The incumbent fallback is not certified safe; follow the site incident procedure.')
    else:
        st.info('No checkpoint model comparison is recorded for this branch; no guard approval is inferred.')
    with st.expander('Feedback assumptions and evidence needed'):
        for item in explanation['assumptions']:
            st.write('• ' + item)
        st.markdown('**Evidence that could change the command**')
        for item in explanation['evidence_that_would_change_recommendation']:
            st.write('• ' + item)
        st.caption('No uploaded-log observational readiness audit is applied to this replay. No human authorization or participant feedback is supplied.')
    with st.expander('Monitoring and urgent escalation', expanded=True):
        st.write(explanation['monitoring']['instruction'])
        st.write('Escalate to: ' + explanation['escalation']['owner'])
        for item in explanation['escalation']['triggers']:
            st.write('• ' + item)
        st.write(explanation['escalation']['instruction'])
    st.download_button('Download feedback model explanation', json.dumps(explanation, indent=2),
                       f"feedback_model_{record['seed']}_{row.get('branch', selected)}.json", 'application/json')
    if st.checkbox('Reveal feedback simulator outcome', key=f"feedback_reveal_{record['seed']}_{row.get('branch', selected)}"):
        st.write(f"**Simulated whole-episode failure risk:** {row['p_fail']:.1%}. "
                 f"No-change simulator risk: {record['p_nothing']:.1%}; prefix failure: {'yes' if row.get('failed_prefix') else 'no'}.")
        st.caption('Hidden-plant continuation estimates are conditional on this observed prefix. Averaging branches estimates adaptive whole-episode risk; neither is field safety.')
        st.dataframe(pd.DataFrame([{'Policy': POLICIES.get(item['policy'], item['policy']), 'Branch': item.get('branch'),
                                   'Simulator risk': item.get('p_fail'), 'Duration-weighted cost': item.get('total_cost'),
                                   'Error': item.get('error')} for item in record['rows']]), hide_index=True, width='stretch')
        st.download_button('Download complete simulated feedback incident', json.dumps(record, indent=2),
                           f"feedback_simulated_{record['seed']}.json", 'application/json')

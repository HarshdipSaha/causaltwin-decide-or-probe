"""Saved trajectory-policy evidence. No planning, simulator or API runs in the app."""
import json

import pandas as pd
import streamlit as st

from causaltwin.operator import LEVERS, explain_trajectory

POLICIES = {'full': 'Complete trajectory policy', 'map': 'Single best-supported world',
            'robust': 'Multiple worlds, immediate action', 'random': 'Random probes',
            'matched_map': 'Single world, identical observed probe'}
MODES = {'immediate': 'Act immediately', 'probe': 'Investigate, then choose a fix',
         'stabilize_probe': 'Stabilize while investigating, then choose a fix',
         'escalate': 'Escalate without a model-directed fix'}
STRATA = {'low_ambiguity': 'Low ambiguity', 'high_ambiguity': 'High ambiguity',
          'latent_confounding': 'Hidden common causes', 'changed_short_deadline': 'Changed mechanism, short deadline'}


def load(root, name):
    path = root / name
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def fix_label(fix):
    return 'No model-directed change' if fix is None else f'{LEVERS.get(fix[0], fix[0])} {fix[1]:+.2f} effort units'


def trajectory_incident(root):
    st.subheader('Trajectory policy · saved simulation')
    st.write('Compare acting now, investigating first, stabilizing while investigating, and escalation over the whole incident horizon.')
    st.caption('trajectory-selector-v1 · precomputed simulated cooling incidents. '
               'Model probabilities are not empirical safety. Analyse logs still uses the immediate-action model, with operator explanations.')
    records = load(root, 'trajectory_results.json')
    if not records:
        st.info('The prospective trajectory run has not published incident replays yet. The immediate-action examples remain on Incident.')
        return
    eligible = [r for r in records if any(row.get('policy') == 'full' and 'error' not in row for row in r.get('rows', []))]
    st.caption(f'{len(eligible)} of {len(records)} requested incidents have a successful trajectory execution to inspect. '
               'Errors and exclusions remain in the Scoreboard denominator; replay availability is not a success rate.')
    if not eligible:
        st.warning('No successful trajectory execution is available for replay. Inspect the Scoreboard for exclusions and errors.')
        return
    labels = {f"Seed {r['seed']} · {STRATA.get(r['stratum'], r['stratum'])}": r for r in eligible}
    record = labels[st.selectbox('Trajectory incident', list(labels))]
    branches = [row for row in record['rows'] if row.get('policy') == 'full' and 'error' not in row]
    branch = st.selectbox('Observation branch', list(range(len(branches))),
                          format_func=lambda i: f"Branch {branches[i].get('branch', i)}", key=f"trajectory_branch_{record['seed']}")
    row = branches[branch]
    st.write(f"**Planned path:** {MODES.get(row['mode'], row['mode'])}. Horizon: {record['horizon']} minutes.")
    sequence_risk = row.get('model_sequence_risk')
    if sequence_risk is not None:
        st.write(f'Whole-sequence model-estimated risk: **{sequence_risk:.1%}**. Includes modeled prefix failures and the remaining-horizon response.')
    st.caption('Sparse nested Monte Carlo can understate risk, and all fitted worlds can omit the same mechanism. '
               'A model risk estimate or a model-conditional Monte Carlo bound is not a field guarantee.')
    st.write(f"**Continuation candidate after {row.get('elapsed', 0)} observed minutes:** {fix_label(row.get('fix'))}. Numerical verdict: {row['kind']}.")
    context = explain_trajectory(row, record['horizon'])
    st.write(context['recommended_action']['instruction'])
    st.caption('Human operator review: pending. No participant feedback or authorization is inferred from this simulation.')
    with st.expander('Trajectory assumptions and uncertainty'):
        for item in context['assumptions'] + context['uncertainty']['limitations']:
            st.write('• ' + item)
        st.caption(context['uncertainty']['forecast_readiness']['scope'])
    st.markdown('**Evidence that would change the chosen path**')
    for item in context['evidence_that_would_change_recommendation']:
        st.write('• ' + item['evidence'] + ' ' + item['decision_change'])
    with st.expander('Trajectory monitoring and urgent escalation', expanded=True):
        for item in context['monitoring']['instructions']:
            st.write('• ' + item)
        st.write('Escalate to: ' + context['escalation']['owner'])
        for item in context['escalation']['triggers']:
            st.write('• ' + item)
        st.write(context['escalation']['instructions'])
    with st.expander('Why the trajectory alternatives were accepted or rejected', expanded=True):
        alternatives = row.get('alternatives', [])
        st.dataframe(pd.DataFrame([{
            'Path': MODES.get(a['mode'], a['mode']),
            'Probe': '' if not a.get('probe') else f"{fix_label(a['probe'][:2])} for {a['probe'][2]} min",
            'Whole-sequence model risk': a.get('risk') if a.get('allowed') or a.get('probe_cost') is not None else None,
            'Illustrative cost': a.get('cost'), 'Eligible': a.get('allowed'), 'Reason': a.get('reason', 'Immediate-action comparator.'),
        } for a in alternatives]), hide_index=True, width='stretch')
        st.caption('Rejected prefix-risk alternatives may not have a continuation score. '
                   'Escalation receives no assumed human rescue benefit. Costs are illustrative.')
    # Export only model-side fields until the user explicitly reveals simulator truth.
    model_report = {k: row.get(k) for k in ['seed', 'branch', 'mode', 'kind', 'fix', 'elapsed',
                    'model_sequence_risk', 'model_final_conditional_risk', 'model_final_mc_upper', 'alternatives']}
    model_report['seed'] = record['seed']
    model_report['operator_explanation'] = context
    st.download_button('Download trajectory model explanation', json.dumps(model_report, indent=2),
                       f"trajectory_model_{record['seed']}_{branch}.json", 'application/json')
    if st.checkbox('Reveal trajectory simulator outcome', key=f"trajectory_reveal_{record['seed']}_{branch}"):
        st.write(f"**Simulated whole-sequence failure risk:** {row['p_fail']:.1%}; "
                 f"prefix failure: {'yes' if row.get('failed_probe') else 'no'}. "
                 f"No-change simulator risk: {record['p_nothing']:.1%}.")
        st.caption('This is hidden-plant simulation scoring on this observation branch; it is separate from the model estimate and is not measured field safety.')
        rows = [{
            'Policy': POLICIES.get(r['policy'], r['policy']), 'Branch': r.get('branch'),
            'Path': MODES.get(r.get('mode'), r.get('mode')), 'Simulator risk': r.get('p_fail'),
            'Cost': r.get('total_cost'), 'Error': r.get('error'),
        } for r in record['rows']]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.download_button('Download complete simulated incident', json.dumps(record, indent=2),
                           f"trajectory_simulated_{record['seed']}.json", 'application/json')


def trajectory_evidence(root):
    report = load(root, 'trajectory_summary.json')
    if report:
        st.subheader('Complete-trajectory comparison · simulated cooling')
        st.write(f"{report['requested_incidents']} requested incidents; "
                 f"{report['generator_exclusions']} generator exclusions; {report['preparation_errors']} preparation errors.")
        st.caption(report['denominator_note'])
        rows = []
        for policy, result in report['policies'].items():
            interval = result['operational_risk_error_as_failure']
            rows.append({'Policy': POLICIES.get(policy, policy),
                         'Operational risk': interval['mean'] if interval else None,
                         'Interval lower': interval['lo'] if interval else None,
                         'Interval upper': interval['hi'] if interval else None,
                         'Success': result.get('success'), 'Numerical DECIDE coverage': result.get('verified_coverage'),
                         'Action coverage': result.get('action_coverage'), 'Errors': result.get('errors'),
                         'Missed recoverable': result.get('missed_recoverable_rate'),
                         'Harm among executed branches': result.get('harm_executed_branches'),
                         'Illustrative cost': result.get('total_cost_executed_branches'),
                         'Mean decision/execution seconds': result.get('recommendation_and_execution_s')})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.caption(report['uncertainty_note'])
        comparisons = [{'Comparison': POLICIES.get(key.removeprefix('full_minus_'), key),
                        'Trajectory minus comparator risk': value['mean'], 'Lower': value['lo'], 'Upper': value['hi'],
                        'Confidence': value.get('confidence'), 'Incidents': value.get('n_incidents')}
                       for key, value in report.get('comparisons', {}).items() if value]
        if comparisons:
            st.dataframe(pd.DataFrame(comparisons), hide_index=True, width='stretch')
            st.caption('Negative risk differences favor the trajectory policy. Intervals spanning zero do not establish improvement. '
                       'Primary MAP and robust comparisons use 97.5% intervals each; secondary comparisons use 95%.')
        with st.expander('Model overconfidence, prefix failures and operational strata'):
            diagnostics = []
            for policy, result in report['policies'].items():
                gap = result.get('sequence_model_minus_empirical')
                diagnostics.append({'Policy': POLICIES.get(policy, policy),
                                    'Sequence model minus simulator risk': gap['mean'] if gap else None,
                                    'Prefix failure fraction': result.get('prefix_failure_executed_branches'),
                                    'Investigation minutes': result.get('elapsed_minutes_executed_branches')})
            st.dataframe(pd.DataFrame(diagnostics), hide_index=True, width='stretch')
            st.caption('Negative model-minus-simulator risk indicates model overconfidence. This calibration diagnostic is distinct from observational forecast readiness.')
            stratum_rows = [{'Scenario': STRATA.get(stratum, stratum), 'Policy': POLICIES.get(policy, policy),
                             'Incidents': values['n'], 'Operational risk': values['mean_operational_risk']}
                            for stratum, policies in report.get('strata', {}).items() for policy, values in policies.items()]
            st.dataframe(pd.DataFrame(stratum_rows), hide_index=True, width='stretch')
        st.download_button('Download trajectory comparison', json.dumps(report, indent=2), 'trajectory_summary.json', 'application/json')

    development = load(root, 'trajectory_development.json')
    if development:
        with st.expander('Development confidence checks · not fresh evidence'):
            st.write('Residual inflation, posterior sensitivity and a reporting adjustment were explored on development simulations. '
                     'These adjustments are not applied to uploaded logs and do not repair an omitted causal mechanism.')
            st.dataframe(pd.DataFrame([{'Residual multiplier': scale, **values}
                                      for scale, values in development['residual_scale_summary'].items()]),
                         hide_index=True, width='stretch')
            selected = development['selected_residual_scale']
            validation = development['calibration_validation']
            st.write(f"Selected development residual multiplier: {selected:g}. "
                     f"Reporting-adjustment validation on {validation['n']} development cases: "
                     f"raw absolute risk error {validation['raw_mae']:.3f}; adjusted {validation['adjusted_mae']:.3f}.")
            st.caption('Validation cases are withheld from fitting the reporting adjustment but participate in residual-multiplier selection; '
                       'this is development evidence, not an independent fresh calibration test.')
            cases = [{'Seed': record['seed'], **variant} for record in development.get('inspected_failures', [])
                     for variant in record['variants']]
            if cases:
                st.dataframe(pd.DataFrame(cases), hide_index=True, width='stretch')
                st.caption('Seeds 537, 545, 550 and 614 were already inspected. Posterior variants reuse their identical actual probe transcript; '
                           'these cases cannot count as prospective confirmation.')

    external = load(root, 'external_control_test.json') or load(root, 'external_control_dev.json')
    if external:
        with st.expander('Independent intervention simulator · Pendulum recovery'):
            st.write('A separate learned dynamics controller executes actual steps in the externally authored Pendulum-v1 simulator. '
                     'It is compared with a basic proportional-derivative controller and zero torque. This tests an independent adapter; cooling-engine transfer was not tested.')
            st.caption('Fresh frozen test evidence.' if external.get('fresh_test_claim') else 'Development evidence only; not a fresh frozen test.')
            st.dataframe(pd.DataFrame([{'Controller': policy, **values} for policy, values in external['summary']['policies'].items()]),
                         hide_index=True, width='stretch')
            policies = external['summary']['policies']
            learned, engineering = policies.get('learned_mpc'), policies.get('pd')
            if learned and engineering and learned['failures'] == engineering['failures'] and learned['episodes'] == engineering['episodes']:
                st.write(f"Both active controllers had {learned['failures']}/{learned['episodes']} failures: no observed reliability gain. "
                         'Equal observed counts do not establish equivalent reliability; inspect the uncertainty intervals.')
            analysis = root / 'external_control_report.md'
            if analysis.exists() and external.get('phase') == 'test':
                st.warning('The frozen zero-torque fallback continued after predicting a constraint breach; '
                           'the failed episode crossed the safety limit. This adapter has no safe refusal/escalation mechanism. '
                           'Mean effort gains are dominated by that adverse episode and came with much greater computation.')
                st.download_button('Download independent simulator failure analysis', analysis.read_text(encoding='utf-8'),
                                   'external_control_report.md', 'text/markdown')
            for limitation in external.get('limitations', []):
                st.caption(limitation)
            provenance = external.get('provenance', {})
            if provenance.get('official_docs'):
                st.link_button('Simulator documentation and task definition', provenance['official_docs'])

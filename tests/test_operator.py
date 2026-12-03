"""Operator explanations must add actionable context without changing policy evidence."""
import copy
import importlib
import importlib.util
import json

import pytest


def explanation(result):
    assert importlib.util.find_spec('causaltwin.operator') is not None, 'Operator explanations are missing'
    return importlib.import_module('causaltwin.operator').explain_incident(result)


def incident(kind='DECIDE', readiness='CHECKED'):
    fix = ['u_chw', 1.2, 1.0] if kind != 'ABSTAIN' else None
    return {
        'kind': kind, 'raw_model_kind': 'DECIDE' if kind == 'UNVERIFIED' else kind,
        'fix': fix, 'model_risk': .01 if fix else .4, 'worst_checked_risk': .01 if fix else .4,
        'worlds': [{'name': 'forward', 'weight': .6}, {'name': 'reverse', 'weight': .4}],
        'actions': [
            {'fix': None, 'risk': .4, 'worst': .4, 'world_risks': [.4, .4]},
            {'fix': ['u_chw', 1.2, 1.0], 'risk': .01, 'worst': .01, 'world_risks': [.01, .01]},
            {'fix': ['u_air', 1.2, 1.0], 'risk': .38, 'worst': .8, 'world_risks': [.1, .8]},
        ],
        'cfg': {'max_w': .02, 'max_worst': .05, 'margin': .25}, 'min_world_weight': .05,
        'readiness': {'status': readiness, 'reason': 'Observational checks only.'},
        'support': {'context_outside_range': [], 'command_within_range': True},
        'simulation_paths_per_world': 64, 'ground_truth_available': False,
        'data_source': 'uploaded observations', 'latest_rack_deviation': 3.0,
    }


def test_explanation_is_serializable_preserves_verdict_and_separates_safety_from_forecast():
    source = incident()
    before = copy.deepcopy(source)
    out = explanation(source)
    assert json.loads(json.dumps(out)) == out
    assert source == before
    assert out['original_verdict'] == {'numerical': 'DECIDE', 'displayed': 'DECIDE'}
    assert out['recommended_action']['fix'] == source['fix']
    assert out['recommended_action']['execution_authorized'] is False
    assert out['uncertainty']['model_estimated_failure_risk'] == .01
    assert out['uncertainty']['empirical_intervention_safety']['available'] is False
    assert out['uncertainty']['forecast_readiness']['scope'] == 'observational forecasts only'
    assert out['operator_review']['status'] == 'PENDING_REAL_HUMAN_REVIEW'
    assert out['assumptions'] and out['evidence_that_would_change_recommendation']
    assert out['monitoring']['cadence_minutes'] == 1
    assert out['escalation']['triggers']


def test_rejected_alternative_explains_thresholds_and_world_specific_harm():
    out = explanation(incident())
    rejected = next(a for a in out['rejected_alternatives'] if a['fix'] and a['fix'][0] == 'u_air')
    assert rejected['model_checks_passed'] is False
    assert {r['code'] for r in rejected['reasons']} >= {'WEIGHTED_RISK', 'WORST_WORLD_RISK', 'MODEL_HARM'}
    assert rejected['harm_worlds'] == ['reverse']
    assert rejected['max_checked_risk_increase'] == pytest.approx(.4)


@pytest.mark.parametrize('kind', ['UNVERIFIED', 'ABSTAIN'])
def test_refusal_names_next_step_instead_of_implying_no_action_is_safe(kind):
    out = explanation(incident(kind, 'LIMITED'))
    assert out['recommended_action']['mode'] == 'ESCALATE_AND_INVESTIGATE'
    assert 'site incident procedure' in out['recommended_action']['instruction']
    assert out['recommended_action']['execution_authorized'] is False
    assert any('forecast' in e['evidence'].lower() for e in out['evidence_that_would_change_recommendation'])


def test_low_risk_abstention_explains_hold_and_monitor_without_calling_it_safe():
    source = incident('ABSTAIN')
    source['model_risk'] = source['worst_checked_risk'] = .01
    source['actions'][0].update(risk=.01, worst=.01, world_risks=[.01, .01])
    out = explanation(source)
    assert out['recommended_action']['mode'] == 'HOLD_AND_MONITOR'
    assert out['uncertainty']['empirical_intervention_safety']['available'] is False


def test_current_threshold_breach_escalates_even_when_numerical_checks_pass():
    source = incident()
    source['latest_rack_deviation'] = 6.1
    out = explanation(source)
    assert out['recommended_action']['mode'] == 'ESCALATE_CURRENT_BREACH'
    assert out['original_verdict']['numerical'] == 'DECIDE'
    assert '32' in out['recommended_action']['instruction']


def test_all_worlds_checked_if_none_reaches_cutoff_and_hidden_outcomes_are_ignored():
    source = incident()
    source['min_world_weight'] = .9
    source['actions'][2]['true_risk'] = .0001
    source['p_fail'] = .999
    source['ground_truth_available'] = True
    out = explanation(source)
    assert out['uncertainty']['checked_worlds'] == ['forward', 'reverse']
    assert out['uncertainty']['empirical_intervention_safety']['available'] is False
    source['p_fail'] = 0
    source['actions'][2]['true_risk'] = .999
    assert explanation(source) == out


def test_passing_unselected_alternative_is_not_described_as_unsafe():
    source = incident()
    source['actions'][2].update(risk=.015, worst=.015, world_risks=[.015, .015])
    out = explanation(source)
    alt = next(a for a in out['rejected_alternatives'] if a['fix'] and a['fix'][0] == 'u_air')
    assert alt['model_checks_passed'] is True
    assert [r['code'] for r in alt['reasons']] == ['POLICY_NOT_SELECTED']


def test_missing_forecast_audit_and_out_of_support_have_specific_evidence_requests():
    source = incident('UNVERIFIED', 'OUT_OF_SUPPORT')
    source['support'] = {'context_outside_range': ['load'], 'command_within_range': False}
    out = explanation(source)
    codes = {e['code'] for e in out['evidence_that_would_change_recommendation']}
    assert {'OPERATING_SUPPORT', 'FORECAST_AUDIT', 'INTERVENTION_VALIDATION'} <= codes
    assert any('load' in reason for reason in out['uncertainty']['limitations'])


def test_nonfinite_model_risk_cannot_be_presented_as_a_usable_recommendation():
    source = incident()
    source['actions'][1]['world_risks'][0] = float('nan')
    with pytest.raises(ValueError, match='finite probabilities'):
        explanation(source)


def test_live_export_contains_actionable_explanation_without_hidden_outcomes(monkeypatch):
    import numpy as np
    import pandas as pd
    from causaltwin import observed, pipeline, plant
    from causaltwin.plant import NODES

    monkeypatch.setattr(pipeline, 'discover_stable', lambda df: (set(), set(), {((n, 1), (n, 0)) for n in NODES}))
    def forbidden(*args, **kwargs):
        raise AssertionError('Explanations cannot request hidden outcomes')
    monkeypatch.setattr(plant, 'make_scenario', forbidden)
    source = pd.DataFrame(np.random.default_rng(1).normal(size=(400, len(NODES))), columns=NODES)
    out = observed.analyse_logs(source)
    assert 'operator_explanation' in out
    assert out['latest_rack_deviation'] == source.iloc[-1]['rk']
    assert out['operator_explanation']['original_verdict']['numerical'] == out['raw_model_kind']
    assert out['operator_explanation']['recommended_action']['mode'] == 'HOLD_AND_MONITOR'
    assert out['operator_explanation']['operator_review']['feedback_recorded'] is False


def test_rolling_upload_module_without_explanation_contract_is_rejected(monkeypatch):
    from app import upload_view
    from causaltwin import observed

    stale = {key: {} for key in ['audit', 'support', 'readiness', 'training_rows', 'withheld_rows', 'raw_model_kind']}
    stale['analysis_version'] = upload_view.ANALYSIS_VERSION
    monkeypatch.setattr(observed, 'analyse_logs', lambda frame: stale)
    with pytest.raises(ValueError, match='still updating'):
        upload_view.analyse_current_logs(None)


def test_prepared_incident_renders_next_steps_and_pending_human_review():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(root / 'app/streamlit_app.py')).run(timeout=30)
    assert not app.exception
    rendered = '\n'.join(x.value for x in list(app.markdown) + list(app.caption))
    assert 'Operator next steps' in rendered
    assert 'Human operator review: pending' in rendered
    assert 'Evidence that would change this recommendation' in rendered


def test_new_trajectory_replay_distinguishes_model_risk_from_revealed_simulator_outcome(tmp_path):
    from streamlit.testing.v1 import AppTest

    assert importlib.util.find_spec('app.trajectory_view') is not None, 'Trajectory policy is missing from the product'
    records = [{'seed': 13000, 'stratum': 'low_ambiguity', 'horizon': 30, 'p_nothing': .8, 'rows': [
        {'policy': 'full', 'branch': 0, 'mode': 'probe', 'kind': 'UNVERIFIED',
         'fix': ['u_air', 1.2, 1.], 'elapsed': 2, 'p_fail': .75, 'failed_probe': False,
         'total_cost': 1.2, 'probe_cost': .2, 'model_sequence_risk': .01,
         'model_final_conditional_risk': .001, 'model_final_mc_upper': .02,
         'alternatives': [{'mode': 'probe', 'risk': .01, 'cost': 1.2, 'allowed': True,
                           'probe': ['u_pump', 1.5, 2], 'reason': 'Complete sequence estimate.'}],
         'transcript': []}]}]
    (tmp_path / 'trajectory_results.json').write_text(json.dumps(records), encoding='utf-8')
    script = f'from pathlib import Path\nfrom app.trajectory_view import trajectory_incident\ntrajectory_incident(Path({str(tmp_path)!r}))'
    app = AppTest.from_string(script).run(timeout=30)
    assert not app.exception
    visible = '\n'.join(x.value for x in list(app.markdown) + list(app.caption))
    assert 'trajectory-selector-v1' in visible
    assert 'not empirical safety' in visible
    assert '75.0%' not in visible
    app.checkbox[0].check().run()
    assert not app.exception
    assert any('75.0%' in x.value for x in app.markdown)


def test_trajectory_evidence_displays_errors_and_development_scope(tmp_path):
    from streamlit.testing.v1 import AppTest

    assert importlib.util.find_spec('app.trajectory_view') is not None, 'Trajectory evidence view is missing'
    report = {'requested_incidents': 2, 'generator_exclusions': 0, 'preparation_errors': 1,
              'denominator_note': 'All requested incidents, with errors assigned risk 1.',
              'uncertainty_note': 'Incident-cluster intervals; no field safety claim.',
              'policies': {'full': {'operational_risk_error_as_failure': {'mean': .5, 'lo': 0, 'hi': 1},
                                    'success': .5, 'verified_coverage': 0, 'errors': 1}},
              'comparisons': {}, 'strata': {}}
    development = {'selected_residual_scale': 1.5, 'residual_scale_summary': {'1.5': {'n': 24, 'mae': .2, 'predicted': .1, 'true_risk': .3}},
                   'calibration_validation': {'n': 8, 'raw_mae': .2, 'adjusted_mae': .3}, 'inspected_failures': []}
    (tmp_path / 'trajectory_summary.json').write_text(json.dumps(report), encoding='utf-8')
    (tmp_path / 'trajectory_development.json').write_text(json.dumps(development), encoding='utf-8')
    script = f'from pathlib import Path\nfrom app.trajectory_view import trajectory_evidence\ntrajectory_evidence(Path({str(tmp_path)!r}))'
    app = AppTest.from_string(script).run(timeout=30)
    assert not app.exception
    visible = '\n'.join([x.value for x in list(app.markdown) + list(app.caption)] + [x.label for x in app.expander])
    assert 'errors assigned risk 1' in visible
    assert 'not fresh evidence' in visible
    assert 'not applied to uploaded logs' in visible


def test_external_control_panel_surfaces_failure_and_unsafe_fallback(tmp_path):
    from streamlit.testing.v1 import AppTest

    report = {'fresh_test_claim': True, 'phase': 'test',
              'summary': {'policies': {'learned_mpc': {'failures': 1, 'episodes': 80},
                                        'pd': {'failures': 1, 'episodes': 80}}},
              'limitations': ['Independent adapter; no cooling-engine transfer was tested.']}
    (tmp_path / 'external_control_test.json').write_text(json.dumps(report), encoding='utf-8')
    (tmp_path / 'external_control_report.md').write_text('The frozen fallback applied zero torque after predicting a breach.', encoding='utf-8')
    script = f'from pathlib import Path\nfrom app.trajectory_view import trajectory_evidence\ntrajectory_evidence(Path({str(tmp_path)!r}))'
    app = AppTest.from_string(script).run(timeout=30)
    assert not app.exception
    visible = '\n'.join(x.value for x in list(app.markdown) + list(app.warning) + list(app.caption))
    assert 'no observed reliability gain' in visible
    assert 'zero-torque fallback' in visible


def test_trajectory_context_is_structured_and_ignores_hidden_safety_and_readiness_claims():
    operator = importlib.import_module('causaltwin.operator')
    assert hasattr(operator, 'explain_trajectory'), 'Structured trajectory operator context is missing'
    source = {'mode': 'stabilize_probe', 'kind': 'UNVERIFIED', 'elapsed': 2,
              'fix': ['u_air', 1.2, 1.], 'model_sequence_risk': .1,
              'model_final_conditional_risk': .02, 'model_final_mc_upper': .04,
              'p_fail': .99, 'p_nothing': .9, 'failed_probe': False,
              'readiness': {'status': 'CHECKED'}, 'human_authorized': True}
    original = copy.deepcopy(source)
    context = operator.explain_trajectory(source, horizon=10)
    assert source == original
    assert json.loads(json.dumps(context)) == context
    assert context['recommended_action']['execution_authorized'] is False
    assert context['selected_path'] == 'stabilize_probe'
    assert context['monitoring']['cadence_minutes'] == 1
    assert context['monitoring']['horizon_minutes'] == 10
    assert context['monitoring']['remaining_minutes'] == 8
    assert any('10-minute' in item for item in context['assumptions'])
    assert {'CURRENT_REGIME_ACTION_LOGS', 'INDEPENDENT_MODEL_ERROR', 'ACTUATOR_AND_ROLLBACK'} <= {
        item['code'] for item in context['evidence_that_would_change_recommendation']}
    assert context['uncertainty']['forecast_readiness']['status'] == 'NOT_EVALUATED'
    assert context['uncertainty']['empirical_intervention_safety']['available'] is False
    assert context['escalation']['triggers']
    assert context['operator_review']['status'] == 'PENDING_REAL_HUMAN_REVIEW'
    changed = {**source, 'p_fail': 0., 'p_nothing': 0., 'failed_probe': True,
               'readiness': {'status': 'OUT_OF_SUPPORT'}, 'human_authorized': False}
    assert operator.explain_trajectory(changed, horizon=10) == context


def test_trajectory_model_export_and_render_include_review_context_before_reveal(tmp_path, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    record = {'seed': 13001, 'stratum': 'changed_short_deadline', 'horizon': 10,
              'p_nothing': .8, 'rows': [{'seed': 13001, 'policy': 'full', 'branch': 0,
                'mode': 'probe', 'kind': 'UNVERIFIED', 'elapsed': 2, 'fix': ['u_air', 1.2, 1.],
                'model_sequence_risk': .1, 'model_final_conditional_risk': .02,
                'model_final_mc_upper': .04, 'p_fail': .75, 'alternatives': []}]}
    (tmp_path / 'trajectory_results.json').write_text(json.dumps([record]), encoding='utf-8')
    exported = []
    original_download = st.download_button
    def capture(label, data, *args, **kwargs):
        if label == 'Download trajectory model explanation':
            exported.append(json.loads(data))
        return original_download(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    script = f'from pathlib import Path\nfrom app.trajectory_view import trajectory_incident\ntrajectory_incident(Path({str(tmp_path)!r}))'
    app = AppTest.from_string(script).run(timeout=30)
    assert not app.exception
    assert exported and 'operator_explanation' in exported[-1]
    context = exported[-1]['operator_explanation']
    assert context['recommended_action']['execution_authorized'] is False
    assert 'p_fail' not in exported[-1] and 'p_nothing' not in exported[-1]
    visible = '\n'.join([x.value for x in list(app.markdown) + list(app.caption)] + [x.label for x in app.expander])
    assert 'Trajectory assumptions' in visible
    assert 'Evidence that would change the chosen path' in visible
    assert 'Trajectory monitoring and urgent escalation' in visible
    assert 'Human operator review: pending' in visible
    assert '75.0%' not in visible

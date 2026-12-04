"""Saved feedback evidence never turns simulator outcomes into decision evidence."""
import copy
import importlib
import importlib.util
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def feedback_module():
    assert importlib.util.find_spec('app.feedback_view') is not None, 'Feedback evidence UI is missing'
    return importlib.import_module('app.feedback_view')


def example():
    return {'seed': 42000, 'stratum': 'high_ambiguity', 'horizon': 30, 'p_nothing': .9,
            'rows': [{'policy': 'guarded', 'branch': 0, 'elapsed': 2, 'horizon': 30,
                      'original_base': {'u_chw': 1., 'u_pump': 0., 'u_air': -.5},
                      'initial_fix': ['u_chw', 1.2, 1.], 'final_fix': ['u_chw', 1.2, 1.],
                      'initial_forced_absolute': {'u_chw': 2.2}, 'final_forced_absolute': {'u_chw': 2.2},
                      'kind': 'KEEP_INCUMBENT', 'changed': False, 'p_fail': .875,
                      'failed_prefix': False, 'total_cost': 1., 'success': False,
                      'correction': {'kind': 'KEEP_INCUMBENT', 'model_risk': .02,
                          'model_risk_difference_upper': .023, 'model_utility_gain_lower': -.3,
                          'model_guard_passed': False, 'world_point_no_harm': True,
                          'validation_samples': 1024, 'candidate_fix': ['u_air', 1.2, 1.],
                          'reason': 'Retained the exact incumbent; no sufficiently supported correction.',
                          'backup_status': 'MODEL_RISK_WITHIN_TARGET'}}]}


def render(tmp_path):
    feedback_module()
    script = f'from pathlib import Path\nfrom app.feedback_view import feedback_evidence\nfeedback_evidence(Path({str(tmp_path)!r}))'
    return AppTest.from_string(script).run(timeout=30)


def test_missing_feedback_artifacts_are_pending_with_no_action_controls(tmp_path):
    app = render(tmp_path)
    assert not app.exception
    visible = '\n'.join(x.value for x in list(app.markdown) + list(app.caption) + list(app.info))
    assert 'pending' in visible.lower()
    assert 'fixed two-minute' in visible
    assert 'exact original-base' in visible
    assert 'live uploads remain immediate-only' in visible
    assert not app.button


def test_model_explanation_uses_absolute_commands_and_ignores_hidden_outcomes():
    module = feedback_module()
    source = example()
    before = copy.deepcopy(source)
    result = module.model_explanation(source, source['rows'][0])
    assert source == before
    assert json.loads(json.dumps(result)) == result
    assert result['initial_forced_absolute'] == result['final_forced_absolute'] == {'u_chw': 2.2}
    assert result['correction']['model_risk_difference_upper'] == .023
    assert result['execution_authorized'] is False
    assert result['operator_review']['status'] == 'PENDING_REAL_HUMAN_REVIEW'
    assert result['monitoring']['cadence_minutes'] == 1
    assert result['forecast_readiness'] == 'NOT_EVALUATED'
    assert result['assumptions'] and result['evidence_that_would_change_recommendation']
    changed = copy.deepcopy(source)
    changed['p_nothing'] = 0.
    changed['rows'][0].update(p_fail=0., realized_failure=False, success=True, failed_prefix=True)
    changed['rows'][0]['correction']['hidden_true_risk'] = .99
    assert module.model_explanation(changed, changed['rows'][0]) == result
    assert 'p_fail' not in json.dumps(result) and 'p_nothing' not in json.dumps(result)


def test_saved_feedback_model_export_precedes_explicit_simulator_reveal(tmp_path, monkeypatch):
    import streamlit as st

    source = example()
    (tmp_path / 'feedback_results.json').write_text(json.dumps([source]), encoding='utf-8')
    exported = []
    original = st.download_button
    def capture(label, data, *args, **kwargs):
        if label == 'Download feedback model explanation':
            exported.append(json.loads(data))
        return original(label, data, *args, **kwargs)
    monkeypatch.setattr(st, 'download_button', capture)
    app = render(tmp_path)
    assert not app.exception
    visible = '\n'.join(x.value for x in list(app.markdown) + list(app.caption) + list(app.info))
    assert 'Initial absolute command' in visible and 'Final absolute command' in visible
    assert '87.5%' not in visible and '90.0%' not in visible
    assert exported and exported[-1]['execution_authorized'] is False
    assert 'p_fail' not in json.dumps(exported[-1])
    assert not app.button
    app.checkbox[0].check().run()
    assert not app.exception
    assert any('87.5%' in x.value for x in app.markdown)
    assert any('90.0%' in x.value for x in app.markdown)


def test_summary_includes_errors_cost_coverage_and_inconclusive_interval(tmp_path):
    report = {'requested_incidents': 2, 'generator_exclusions': 0, 'preparation_errors': 1,
              'denominator_note': 'Errors count as risk 1 by convention; not observed failures.',
              'uncertainty_note': 'Bootstrap resamples incident means.',
              'policies': {'guarded': {'operational_risk_error_as_failure': {'mean': .5, 'lo': .2, 'hi': .8},
                  'errors': 1, 'success': .5, 'action_coverage': .5, 'final_action_coverage': .5,
                  'total_cost': 1.2, 'changed': 0., 'harm': .1}},
              'comparisons': {'guarded_minus_robust_immediate': {'mean': -.01, 'lo': -.04, 'hi': .02, 'confidence': .975}},
              'strata': {}}
    (tmp_path / 'feedback_summary.json').write_text(json.dumps(report), encoding='utf-8')
    app = render(tmp_path)
    assert not app.exception
    visible = '\n'.join(x.value for x in list(app.markdown) + list(app.caption) + list(app.info))
    assert 'not observed failures' in visible
    assert 'crosses zero' in visible and 'does not establish an advantage' in visible
    table = next(element.value for element in app.dataframe if 'Errors' in element.value.columns)
    assert table.iloc[0]['Errors'] == 1
    assert table.iloc[0]['Duration-weighted cost'] == 1.2
    assert table.iloc[0]['Action coverage'] == .5


def test_feedback_tab_is_part_of_main_app():
    feedback_module()
    root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(str(root / 'app/streamlit_app.py')).run(timeout=30)
    assert not app.exception
    assert 'Act, observe, correct' in [tab.label for tab in app.tabs]

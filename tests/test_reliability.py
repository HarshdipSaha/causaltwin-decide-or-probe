from types import SimpleNamespace

import numpy as np
import pytest

from causaltwin import reliability as r
from causaltwin.trajectory import TrajectoryConfig


class Plant:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def rollout(self, hist, horizon, samples, rng, forced=None):
        self.calls.append((horizon, samples, forced))
        rows = np.zeros((samples, horizon, 10))
        if self.fail:
            rows[:, 0, 8] = 7
        end = np.repeat(hist, samples, axis=0)
        end[:, -1, :] = rows[:, -1, :]
        return rows, end


def fixture(monkeypatch, fail=False):
    plant = Plant(fail)
    prep = SimpleNamespace(worlds=[SimpleNamespace(weight=.4), SimpleNamespace(weight=.6)],
                           A=np.zeros((4, 9)), sc=SimpleNamespace(plant=plant, hist=np.zeros((1, 6, 10))))
    decision = SimpleNamespace(fix=('u_air', 2., .5), kind='UNVERIFIED', cost=.5)
    monkeypatch.setattr(r, 'action_forecast', lambda *a, **k: (decision, .1, .2))
    monkeypatch.setattr(r, 'update_weights', lambda *a, **k: np.array([.8, .2]))
    return prep, plant


def test_planning_boundary_receives_only_observations(monkeypatch):
    received = []
    monkeypatch.setattr(r, 'select_trajectory', lambda *a, **k: received.append(a) or {'selected': {}})
    r.plan_policy([object()], np.array([1.]), np.zeros((3, 9)), [], 8, TrajectoryConfig(), 2)
    assert received[0][2].shape == (3, 9)
    assert len(received[0]) == 4


def test_stabilization_and_probe_are_held_together_and_released(monkeypatch):
    prep, plant = fixture(monkeypatch)
    option = {'mode': 'stabilize_probe', 'probe': ['u_pump', 1.5, 2],
              'stabilization': ('u_chw', 3., .7), 'probe_cost': .9, 'risk': .1}
    result = r.execute_policy(prep, 1, 'full', TrajectoryConfig(), horizon=8,
                              selected=option, score_samples=4)
    assert plant.calls[0] == (2, 1, {'u_pump': 1.5, 'u_chw': 3.})
    assert plant.calls[1] == (6, 4, {'u_air': 2.})
    assert result['probe_cost'] == .9
    assert result['total_cost'] == 1.4
    assert result['transcript'][0]['forced_absolute'] == {'u_pump': 1.5, 'u_chw': 3.}


def test_final_forecast_retains_lag_history_and_identifies_released_controls(monkeypatch):
    prep, _ = fixture(monkeypatch)
    received = []
    def forecast(worlds, weights, history, *args, **kwargs):
        context = kwargs['release_context']
        received.append((history.shape, kwargs['released_nodes'],context['history'].shape,context['duration']))
        return SimpleNamespace(fix=None,kind='ABSTAIN',cost=0.), .2, .3
    monkeypatch.setattr(r,'action_forecast',forecast)
    r.execute_policy(prep,1,'full',TrajectoryConfig(),horizon=8,score_samples=4,
        selected={'mode':'stabilize_probe','probe':['u_pump',1.5,2],
                  'stabilization':('u_chw',3.,.7),'probe_cost':.9,'risk':.1})
    assert received == [((4,9), {'u_pump','u_chw'}, (4,9), 2)]


def test_prefix_failure_is_absorbing_and_matched_reuses_transcript(monkeypatch):
    prep, plant = fixture(monkeypatch, fail=True)
    option = {'mode': 'probe', 'probe': ['u_pump', 1.5, 2], 'probe_cost': .2, 'risk': .1}
    source = r.execute_policy(prep, 1, 'full', TrajectoryConfig(), horizon=8,
                              selected=option, score_samples=4)
    assert source['p_fail'] == 1
    assert len(plant.calls) == 1
    matched = r.execute_policy(prep, 1, 'matched_map', TrajectoryConfig(), horizon=8,
                               source=source, score_samples=4)
    assert matched['p_fail'] == 1
    assert len(plant.calls) == 1
    assert matched['transcript'] == source['transcript']
    assert matched['probe_cost'] == source['probe_cost']


def test_matched_map_updates_full_family_then_forecasts_one_world(monkeypatch):
    prep, plant = fixture(monkeypatch)
    calls = []
    monkeypatch.setattr(r, 'update_weights', lambda worlds, *a, **k:
                        calls.append(('update', len(worlds))) or np.array([.8, .2]))
    monkeypatch.setattr(r, 'action_forecast', lambda worlds, *a, **k:
                        calls.append(('forecast', len(worlds))) or
                        (SimpleNamespace(fix=None, kind='ABSTAIN', cost=0.), .1, .2))
    source = r.execute_policy(prep, 1, 'full', TrajectoryConfig(), horizon=8,
                              selected={'mode':'probe','probe':['u_pump',1.5,2], 'probe_cost':.2,'risk':.1}, score_samples=4)
    calls.clear()
    r.execute_policy(prep, 1, 'matched_map', TrajectoryConfig(), horizon=8, source=source, score_samples=4)
    assert calls == [('update', 2), ('forecast', 1)]
    assert len(plant.calls) == 3  # one prefix, two independent continuation scores


def test_cluster_summary_keeps_errors_and_incident_denominators():
    from causaltwin.reliability_report import summarize
    records = [{'seed':1,'stratum':'low','rows':[{'policy':'full','p_fail':0.,'total_cost':1.,'kind':'DECIDE',
                'failed_probe':False,'harm':False,'model_sequence_risk':.1,'model_final_conditional_risk':.1}]},
               {'seed':2,'stratum':'low','rows':[{'policy':'full','error':'failed'}]}]
    summary = summarize(records, bootstrap_samples=100)
    assert summary['policies']['full']['attempted_incidents'] == 2
    assert summary['policies']['full']['errors'] == 1
    assert summary['policies']['full']['operational_risk_error_as_failure']['mean'] == .5


def test_action_coverage_counts_prefix_even_without_a_final_action():
    from causaltwin.reliability_report import summarize
    report = summarize([{'seed':1,'stratum':'low','rows':[{'policy':'full', 'p_fail':1.,
                        'kind':'FAILED_PREFIX', 'fix':None, 'transcript':[{'duration':2}]}]}], bootstrap_samples=100)
    assert report['policies']['full']['action_coverage'] == 1
    assert report['policies']['full']['final_action_coverage'] == 0


def test_freeze_gate_accepts_only_newline_changes(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('eval_reliability', Path(__file__).resolve().parents[1]/'scripts/eval_reliability.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'source.py').write_bytes(b'answer = 1\r\n')
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'SOURCE_FILES',['source.py'])
    frozen = module.hashes()
    (tmp_path/'source.py').write_bytes(b'answer = 1\n')
    module.verify_source_hashes(frozen)
    (tmp_path/'source.py').write_bytes(b'answer = 2\n')
    with pytest.raises(ValueError,match='Frozen source differs'):
        module.verify_source_hashes(frozen)

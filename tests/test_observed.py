import numpy as np
import pandas as pd
import pytest

from causaltwin.observed import validate_logs
from causaltwin.plant import NODES


def logs(n=400):
    frame = pd.DataFrame(np.random.default_rng(1).normal(size=(n,len(NODES))),columns=NODES)
    frame['timestamp'] = pd.date_range('2026-01-01',periods=n,freq='min')
    return frame


def test_observed_schema_preserves_data_and_adds_no_synthetic_truth():
    source=logs()
    out=validate_logs(source)
    pd.testing.assert_frame_equal(source[NODES],out[NODES])
    assert set(out.columns) == set(source.columns)


@pytest.mark.parametrize('bad', ['missing','nan','inf','text','constant','short','irregular','reverse'])
def test_bad_observed_data_is_rejected_with_actionable_message(bad):
    frame=logs()
    if bad=='missing': frame=frame.drop(columns='rk')
    if bad=='nan': frame.loc[2,'rk']=np.nan
    if bad=='inf': frame.loc[2,'rk']=np.inf
    if bad=='text': frame['rk']='hot'
    if bad=='constant': frame['rk']=1.0
    if bad=='short': frame=frame.iloc[:20]
    if bad=='irregular': frame.loc[10,'timestamp']+=pd.Timedelta(seconds=30)
    if bad=='reverse': frame=frame.iloc[::-1]
    with pytest.raises(ValueError):
        validate_logs(frame)


def test_live_analysis_never_calls_hidden_plant(monkeypatch):
    from causaltwin import pipeline, plant
    from causaltwin.observed import analyse_logs
    def forbidden(*args, **kwargs):
        raise AssertionError('Uploaded logs must not invoke the simulator')
    monkeypatch.setattr(plant, 'make_scenario', forbidden)
    monkeypatch.setattr(pipeline, 'make_scenario', forbidden)
    monkeypatch.setattr(pipeline, 'discover_stable', lambda df: (set(), set(), {((n,1),(n,0)) for n in NODES}))
    out = analyse_logs(logs())
    assert not out['ground_truth_available']
    assert len(out['actions']) > 1
    assert all('true_risk' not in a for a in out['actions'])
    assert np.isfinite(out['model_risk'])
    assert out['actions'][0]['risk'] == 0
    assert out['fix'] is None
    assert out['kind'] == 'ABSTAIN'


def test_constant_maintenance_regime_is_rejected_before_fitting():
    frame=logs()
    frame['ev_maint'] = [0]*200+[1]*200
    frame.loc[200:,NODES] = 8.0
    with pytest.raises(ValueError,match='regime'):
        validate_logs(frame)


def test_heldout_changes_do_not_enter_discovery_or_model_fitting(monkeypatch):
    from causaltwin import pipeline, observed
    from causaltwin.readiness import audit_plan
    source=logs(900)
    end=audit_plan(source)['train_end']
    seen=[]
    def discovery(df):
        seen.append(df[NODES].to_numpy().copy())
        return set(),set(),{((n,1),(n,0)) for n in NODES}
    monkeypatch.setattr(pipeline,'discover_stable',discovery)
    from causaltwin import engine
    original=engine.fit_world
    def prefix_only(w,A,dep,pre,post):
        assert max(pre.max(),post.max()) < end
        return original(w,A,dep,pre,post)
    monkeypatch.setattr(engine,'fit_world',prefix_only)
    a=observed.analyse_logs(source)
    changed=source.copy()
    changed.loc[end:,NODES]+=100
    b=observed.analyse_logs(changed)
    assert len(seen[0])==end
    np.testing.assert_array_equal(seen[0],seen[1])
    assert a['training_rows']==b['training_rows']==end
    assert b['readiness']['status']=='OUT_OF_SUPPORT'
    assert b['audit']['empirical_pointwise_coverage'] < .8
    assert b['kind'] != 'DECIDE'


@pytest.mark.parametrize('at_range_edge',[False,True])
def test_numerical_decide_is_downgraded_when_readiness_lacks_evidence(monkeypatch,at_range_edge):
    from causaltwin import engine,pipeline,observed
    from causaltwin.plant import IDX
    source=logs(400)
    if at_range_edge:
        for lv in ['u_chw','u_pump','u_air']:
            source.loc[399,lv]=source[lv].max()
    monkeypatch.setattr(pipeline,'discover_stable',lambda df:(set(),set(),{((n,1),(n,0)) for n in NODES}))
    def predicted_paths(w,last,H,forced=None,M=64,seed=0,n_cand=1):
        paths=np.zeros((n_cand,M,H,len(NODES)))
        paths[0,:,:,IDX['rk']]=7 # numerical model considers doing nothing risky
        return paths
    monkeypatch.setattr(engine,'rollout_world',predicted_paths)
    out=observed.analyse_logs(source)
    assert out['raw_model_kind']=='DECIDE'
    assert out['kind']=='UNVERIFIED'
    if at_range_edge:
        assert out['readiness']['status']=='OUT_OF_SUPPORT'
        assert out['support']['absolute_command']==pytest.approx(source.iloc[-1][out['fix'][0]]+out['fix'][1])
        assert not out['support']['command_within_range']
    else:
        assert out['readiness']['status']=='LIMITED'

import numpy as np
import pytest

from causaltwin.trajectory import sequence_risk, select_option, remaining_history, prefix_allowed


def test_sequence_counts_prefix_failure_once_and_weights_survivors():
    assert sequence_risk([True,False,False,False],[.9,.2,.2,.2]) == pytest.approx(.4)


def test_delay_cannot_win_by_ignoring_failures_before_final_fix():
    options=[{'mode':'immediate','risk':.1,'cost':1.,'allowed':True},
             {'mode':'probe','risk':sequence_risk([True,False],[0,0]),'cost':.1,'allowed':True}]
    assert select_option(options)['mode']=='immediate'


def test_high_absolute_probe_risk_rejected_even_when_better_than_waiting():
    assert not prefix_allowed([.7,.8],[.8,.9], .15)
    assert prefix_allowed([.01,.02],[.03,.04],.15)


def test_remaining_history_uses_new_observations_and_short_deadline():
    history=np.zeros((6,9)); path=np.ones((2,9))*3
    hist,remaining=remaining_history(history,path,8)
    assert remaining==6 and hist.shape==(4,9) and np.all(hist[-2:]==3)
    with pytest.raises(ValueError,match='horizon'):
        remaining_history(history,path,2)


def test_refusal_is_an_explicit_competing_option_with_failure_cost():
    options=[{'mode':'escalate','risk':.8,'cost':0.,'allowed':True},
             {'mode':'immediate','risk':.1,'cost':1.,'allowed':True}]
    assert select_option(options)['mode']=='immediate'


def test_nested_planning_propagates_observations_and_remaining_horizon(monkeypatch):
    from causaltwin import trajectory as t
    from types import SimpleNamespace
    calls=[]
    def matrix(worlds,history,candidates,horizon,**kw):
        calls.append((history.copy(),horizon))
        return np.tile([.8]+[.01]*len(candidates),(len(worlds),1))
    def rollout(world,history,horizon,forced=None,M=1,seed=0,**kw):
        paths=np.ones((1,M,horizon,9))*2
        return (paths,np.zeros((1,M,9))) if kw.get('return_residual') else paths
    monkeypatch.setattr(t,'pfail_matrix',matrix)
    monkeypatch.setattr(t,'rollout_world',rollout)
    monkeypatch.setattr(t,'update_weights',lambda *args:np.array([1.]))
    monkeypatch.setattr(t,'last_residual',lambda *args:np.zeros(9))
    monkeypatch.setattr(t,'forecast_residuals',lambda w,h,M,*args:np.zeros((M,9)))
    result=t.select_trajectory([SimpleNamespace()],np.array([1.]),np.zeros((3,9)),
                               [('u_chw',1.,1.)],horizon=5,seed=3)
    assert any(h==3 and np.all(a[-2:]==2) for a,h in calls)
    assert any(h==1 and np.all(a==2) for a,h in calls)
    assert all(0<=o['risk']<=1 for o in result['alternatives'])


def test_independent_validation_rechecks_worst_world_not_only_weighted_mean(monkeypatch):
    from causaltwin import trajectory as t
    calls=[]
    def matrix(worlds,history,candidates,horizon,**kw):
        calls.append(kw['M'])
        return np.array([[.8,0.],[.8,0.]]) if len(calls)==1 else np.array([[.8,0.],[.8,.06]])
    monkeypatch.setattr(t,'pfail_matrix',matrix)
    monkeypatch.setattr(t,'forecast_residuals',lambda w,h,M,*args:np.zeros((M,9)))
    decision,risk,upper=t.action_forecast([None,None],np.array([.95,.05]),np.zeros((3,9)),
        [('u_chw',1.,1.)],30,t.TrajectoryConfig(validation_samples=10000),seed=1,validate=True)
    assert upper<.02
    assert decision.kind=='UNVERIFIED'
    assert decision.p_worst==pytest.approx(.06)

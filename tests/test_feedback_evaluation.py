from types import SimpleNamespace

import numpy as np
import pytest

from causaltwin import feedback_evaluation as e


class Plant:
    def __init__(self, fail=False):
        self.calls=[]
        self.fail=fail

    def rollout(self,hist,horizon,samples,rng,forced=None):
        self.calls.append((horizon,samples,forced))
        paths=np.zeros((samples,horizon,10))
        paths[:,:,1]=99.  # observed commanded lever differs from original base
        if self.fail:
            paths[:,0,8]=7.
        endpoint=np.repeat(hist,samples,axis=0)
        endpoint[:,-1,:]=paths[:,-1,:]
        return paths,endpoint


def fixture(monkeypatch,fail=False):
    plant=Plant(fail)
    history=np.zeros((1,6,10));history[:,:,1]=2.
    observed=history[0,-4:,:9].copy()
    prep=SimpleNamespace(sc=SimpleNamespace(hist=history,plant=plant),A=observed,
                         worlds=[SimpleNamespace(weight=1.)])
    monkeypatch.setattr(e,'CANDS',[('u_chw',1.,.5),('u_chw',2.,1.),('u_air',2.,1.)])
    monkeypatch.setattr(e,'initial_action',lambda *a,**k:('u_chw',1.,.5))
    monkeypatch.setattr(e,'correct_action',lambda *a,**k:{'fix':('u_chw',2.,1.),'changed':True,
                        'kind':'MODEL_GUARD_ACCEPT','model_risk':.1})
    return prep,plant


def test_correction_is_anchored_to_original_base_and_cost_is_time_weighted(monkeypatch):
    prep,plant=fixture(monkeypatch)
    result=e.execute_feedback(prep,3,'guarded',horizon=10,score_samples=4)
    assert plant.calls==[(1,1,{'u_chw':3.}),(1,1,{'u_chw':3.}),(8,4,{'u_chw':4.})]
    assert result['total_cost']==pytest.approx(.2*.5+.8*1.)
    assert result['action_coverage']


def test_unchanged_incumbent_continues_exact_command(monkeypatch):
    prep,plant=fixture(monkeypatch)
    e.execute_feedback(prep,3,'robust_immediate',horizon=10,score_samples=4)
    assert plant.calls==[(1,1,{'u_chw':3.}),(1,1,{'u_chw':3.}),(8,4,{'u_chw':3.})]


def test_switch_releases_old_lever(monkeypatch):
    prep,plant=fixture(monkeypatch)
    monkeypatch.setattr(e,'correct_action',lambda *a,**k:{'fix':('u_air',2.,1.),'changed':True,'kind':'MODEL_GUARD_ACCEPT'})
    e.execute_feedback(prep,3,'guarded',horizon=10,score_samples=4)
    assert plant.calls[-1][2]=={'u_air':2.}


def test_failed_prefix_is_absorbing_and_never_requests_correction(monkeypatch):
    prep,plant=fixture(monkeypatch,True)
    monkeypatch.setattr(e,'correct_action',lambda *a,**k:pytest.fail('Failed prefix must not be corrected.'))
    result=e.execute_feedback(prep,3,'guarded',horizon=10,score_samples=4)
    assert result['p_fail']==1. and result['failed_prefix']
    assert len(plant.calls)==1
    assert result['elapsed']==1 and result['total_cost']==pytest.approx(.05)


@pytest.mark.parametrize('horizon',[1,2])
def test_deadline_before_checkpoint_keeps_initial_action_without_correction(monkeypatch,horizon):
    prep,plant=fixture(monkeypatch)
    monkeypatch.setattr(e,'correct_action',lambda *a,**k:pytest.fail('No correction after deadline.'))
    result=e.execute_feedback(prep,3,'guarded',horizon=horizon,score_samples=4)
    assert len(plant.calls)==horizon
    assert all(call[2]=={'u_chw':3.} for call in plant.calls)
    assert result['elapsed']==horizon and result['total_cost']==.5


def test_planner_receives_observed_rows_not_scenario_and_same_guard_ablation(monkeypatch):
    prep,_=fixture(monkeypatch)
    calls=[]
    def correction(worlds,prior,history,path,incumbent,candidates,horizon,seed,config,guard=True):
        calls.append((history.shape,path.shape,guard))
        assert history.shape[1]==9 and path.shape[1]==9
        return {'fix':incumbent,'changed':False,'kind':'CONTINUE'}
    monkeypatch.setattr(e,'correct_action',correction)
    e.execute_feedback(prep,3,'unguarded',horizon=10,score_samples=4)
    assert calls==[((4,9),(2,9),False)]


def test_pd_uses_fixed_lever_positive_grid_and_original_base():
    history=np.zeros((4,9));history[:,8]=[2.,2.5,3.,3.5]
    candidates=[('u_pump',.12,.06),('u_pump',1.2,.6),('u_pump',3.6,1.8)]
    fix=e.engineering_action(history,candidates,e.EngineeringConfig(lever='u_pump',kp=.8,kd=.5))
    assert fix in candidates and fix[0]=='u_pump' and 0<fix[1]<=3.6


def test_report_keeps_errors_and_prefix_action_coverage():
    records=[{'seed':1,'stratum':'low','rows':[{'policy':'guarded','branch':0,'p_fail':1.,
              'failed_prefix':True,'action_coverage':True,'final_fix':None,'total_cost':.2}]},
             {'seed':2,'stratum':'low','preparation_error':'error','rows':[]}]
    summary=e.summarize(records,bootstrap_samples=100)
    assert summary['policies']['guarded']['attempted_incidents']==2
    assert summary['policies']['guarded']['errors']==1
    assert summary['policies']['guarded']['action_coverage']==.5

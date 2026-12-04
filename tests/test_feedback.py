import numpy as np
import pytest

from causaltwin.feedback import paired_risk_upper, absolute_forcing, retain_or_correct


def test_absolute_commands_do_not_accumulate_at_a_checkpoint():
    original={'u_chw':2.,'u_pump':1.,'u_air':0.}
    forced=absolute_forcing([('u_chw',3.6,3.)],original)
    assert forced['u_chw'][1]==pytest.approx(5.6)
    assert np.isnan(forced['u_pump'][1])


def test_paired_bernstein_bound_is_not_point_risk_and_uses_independent_pairs():
    assert paired_risk_upper(np.zeros(1024),.05)>0
    assert paired_risk_upper(np.full(1024,-.2),.05)<0
    assert paired_risk_upper(np.zeros(2048),.05)<paired_risk_upper(np.zeros(1024),.05)


def test_uncertain_or_harmful_correction_retains_exact_incumbent():
    incumbent=('u_chw',1.2,1.)
    candidate=('u_air',2.4,1.6)
    assert retain_or_correct(incumbent,candidate,.03,1.,True,.01,.1)==incumbent
    assert retain_or_correct(incumbent,candidate,-.1,.01,True,.01,.1)==incumbent
    assert retain_or_correct(incumbent,candidate,-.1,1.,False,.01,.1)==incumbent
    assert retain_or_correct(incumbent,candidate,-.1,1.,True,.01,.1)==candidate


@pytest.mark.parametrize('differences',[[np.nan,0],[1.1,0],[],[.1]])
def test_invalid_simulation_pairs_do_not_create_a_guard_pass(differences):
    with pytest.raises(ValueError): paired_risk_upper(differences,.05)


def test_checkpoint_search_and_validation_use_original_anchor_and_fresh_samples(monkeypatch):
    from causaltwin import feedback as f
    before=np.zeros((4,9)); before[-1,f.IDX['u_chw']]=2.
    path=np.zeros((2,9)); path[:,f.IDX['u_chw']]=3.2
    old=('u_chw',1.2,1.); new=('u_chw',3.6,3.)
    calls=[]
    def failures(worlds,history,candidates,base,H,config,seed,samples,*args):
        calls.append((list(candidates),base.copy(),H,seed,samples))
        result=np.zeros((1,len(candidates)+1,samples),bool)
        result[:,0,:]=True
        result[:,1,:samples//2]=True
        return result
    monkeypatch.setattr(f,'_failures',failures)
    monkeypatch.setattr(f,'update_weights',lambda *args:np.array([1.]))
    result=f.correct_action([None],np.array([1.]),before,path,old,[old,new],30,7)
    assert result['fix']==new and result['changed']
    assert result['absolute_commands']['u_chw']==pytest.approx(5.6)
    assert calls[0][1]['u_chw']==2 and calls[1][1]['u_chw']==2
    assert calls[0][2]==28 and calls[1][2]==28
    assert calls[0][3]!=calls[1][3]
    assert calls[0][4]==24 and calls[1][4]==1024


def test_model_relative_guard_does_not_certify_absolute_or_field_safety(monkeypatch):
    from causaltwin import feedback as f
    old=('u_chw',1.2,1.)
    monkeypatch.setattr(f,'update_weights',lambda *args:np.array([1.]))
    monkeypatch.setattr(f,'_failures',lambda worlds,history,candidates,base,H,config,seed,M,*args:
                        np.ones((1,len(candidates)+1,M),bool))
    result=f.correct_action([None],np.array([1.]),np.zeros((4,9)),np.zeros((2,9)),old,[old],30,1)
    assert result['fix']==old
    assert result['backup_status']=='NO_MODEL_FEASIBLE_BACKUP_ESTABLISHED'
    assert not result['model_absolute_risk_limited']
    assert 'field safety guarantee' in result['confidence_scope']


def test_exact_discordance_bound_resolves_zero_pairs_without_claiming_zero_risk():
    from causaltwin.feedback import discordance_risk_upper
    old=np.zeros((2,1024),bool);new=np.zeros_like(old)
    upper,counts=discordance_risk_upper(old,new,[.5,.5],7,.05)
    assert 0<upper<.01
    assert counts['positive']==counts['negative']==0
    new[:,:100]=True
    upper,counts=discordance_risk_upper(old,new,[.5,.5],7,.05)
    assert upper>.09 and counts['positive']==100


def test_discordance_bound_samples_frozen_mixture_and_rejects_unpaired_values():
    from causaltwin.feedback import discordance_risk_upper
    old=np.ones((1,1024),bool);new=np.zeros_like(old)
    upper,counts=discordance_risk_upper(old,new,[1.],1,.05)
    assert upper<-.99 and counts['negative']==1024
    with pytest.raises(ValueError):discordance_risk_upper(old,new[:,:500],[1.],1,.05)

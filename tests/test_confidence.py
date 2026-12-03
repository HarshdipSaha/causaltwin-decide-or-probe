import numpy as np
import pytest

from causaltwin.confidence import bounded_posterior, binomial_upper, inflate_worlds, innovation_loglik
from causaltwin.engine import World


def test_short_probe_has_bounded_evidence_against_initial_prior():
    prior = np.array([.5, .5])
    first = bounded_posterior(prior, [1000, -1000], prior, temperature=.25, log_bf_limit=4)
    second = bounded_posterior(first, [1000, -1000], prior, temperature=.25, log_bf_limit=4)
    assert 0 < second.min() and second.max() < .99
    assert second == pytest.approx(first)


def test_invalid_likelihood_cannot_silently_create_confidence():
    with pytest.raises(ValueError, match='finite'):
        bounded_posterior([.5,.5], [0,np.nan], [.5,.5])


def test_zero_failures_is_not_zero_risk_and_bound_tightens_with_samples():
    assert binomial_upper(0,64) == pytest.approx(.04573,abs=.0001)
    assert 0 < binomial_upper(0,512) < binomial_upper(0,64)
    assert binomial_upper(64,64) == 1


def test_residual_stress_variant_does_not_mutate_frozen_world():
    w = World('x','ext',{},[])
    w.resid=np.ones((4,9)); w.isig=np.ones(9); w.post={'rk':(0,np.ones(1),1.)}
    stressed=inflate_worlds([w],1.5)[0]
    assert np.all(w.resid == 1) and np.all(stressed.resid == 1.5)
    assert stressed.post['rk'][2] == 1.5


def test_innovation_likelihood_uses_temporal_residual_and_ignores_forced_equation():
    from causaltwin.plant import NODES,IDX
    rng=np.random.default_rng(1)
    w=World('x','ext',{n:[] for n in NODES},NODES)
    w.post={n:(0.,np.array([]),1.) for n in NODES}
    w.resid=rng.normal(size=(100,9)); w.phi=np.ones(9)*.9
    history=np.ones((3,9)); path=np.ones((2,9))*.9
    first=innovation_loglik(w,history,path,{'u_air'})
    changed=path.copy(); changed[:,IDX['u_air']]=999
    assert innovation_loglik(w,history,changed,{'u_air'})==pytest.approx(first)
    assert np.isfinite(first).all()


def test_empirical_calibration_is_monotone_and_explicitly_simulator_specific():
    from causaltwin.confidence import fit_calibration, calibrated_risk
    calibration=fit_calibration([0,.01,.1,.8],[.06,.08,.3,.9],seeds=[1,2,3,4])
    assert calibrated_risk(0,calibration)>0
    assert calibrated_risk(.1,calibration)<calibrated_risk(.8,calibration)
    assert calibration['scope']=='development cooling simulator only; not field or uploaded-data calibration'
    assert calibration['training_seeds']==[1,2,3,4]

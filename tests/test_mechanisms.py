import json

import numpy as np
import pytest

from causaltwin.mechanisms import AdditiveMechanism, fit_mechanism


def test_linear_data_retains_linear_and_noise_inverts_predictions():
    rng=np.random.default_rng(700)
    X=rng.normal(size=(800,3))
    y=1.2+X@np.array([2.,-.7,1.3])+rng.normal(0,.02,800)
    model=fit_mechanism(X,y)
    assert model.report()['selected_family']=='linear'
    assert np.mean((model.predict(X)-y)**2)<.001
    np.testing.assert_allclose(model.predict(X)+model.infer_noise(X,y),y)


def test_independent_saturating_data_prefers_a_saturating_family():
    rng=np.random.default_rng(701)
    X=rng.normal(0,2.,size=(1200,1))
    y=3*np.tanh(X[:,0]/4)+rng.normal(0,.005,len(X))
    model=fit_mechanism(X,y)
    report=model.report()
    assert report['selected_family'] in ('tanh2','tanh4')
    assert report['relative_selection_gain']>=.02
    assert report['candidate_losses'][report['selected_family']]<.2*report['candidate_losses']['linear']


def test_quadratic_terms_are_available_and_selection_requires_declared_gain():
    rng=np.random.default_rng(702)
    X=rng.uniform(-2,2,(700,2))
    y=.3+1.4*X[:,0]+.8*X[:,0]**2-.4*X[:,1]**2
    assert fit_mechanism(X,y).report()['selected_family']=='quadratic'
    assert fit_mechanism(X,y,min_gain=1.).report()['selected_family']=='linear'


def test_selection_basis_statistics_use_prefix_only_then_winner_refits_all_rows():
    rng=np.random.default_rng(703)
    X=rng.normal(size=(200,2));y=X[:,0]-X[:,1]
    n_train=140
    X[n_train:]+=100.
    model=fit_mechanism(X,y,families=('linear',))
    report=model.report()
    assert report['selection_train_count']==n_train and report['selection_count']==60
    np.testing.assert_allclose(report['selection_statistics']['input_mean'],X[:n_train].mean(0))
    np.testing.assert_allclose(report['selection_statistics']['input_scale'],X[:n_train].std(0))
    np.testing.assert_allclose(report['parameters']['input_mean'],X.mean(0))
    assert report['fit_count']==200
    assert 'not independent' in report['selection_scope'].lower()


def test_flat_features_and_zero_predictors_produce_finite_intercept_models():
    y=np.linspace(-1,1,160)
    flat=fit_mechanism(np.ones((160,2)),y)
    assert flat.report()['flat_features']==[0,1]
    np.testing.assert_allclose(flat.predict(np.ones((5,2))),y.mean())
    empty=fit_mechanism(np.empty((160,0)),y)
    np.testing.assert_allclose(empty.predict(np.empty((5,0))),y.mean())
    assert empty.support(np.empty((5,0)))['fraction']==0.


def test_marginal_support_is_explicit_and_json_report_round_trips():
    X=np.arange(160,dtype=float)[:,None]
    model=fit_mechanism(X,2*X[:,0],families=('linear',))
    support=model.support(np.array([[-1.],[80.],[160.]]))
    assert support['mask']==[True,False,True]
    assert support['fraction']==pytest.approx(2/3)
    payload=json.loads(json.dumps(model.report(),allow_nan=False))
    restored=AdditiveMechanism.from_report(payload)
    np.testing.assert_allclose(restored.predict(X),model.predict(X))


@pytest.mark.parametrize('X,y',[
    (np.zeros((119,1)),np.zeros(119)),
    (np.zeros(160),np.zeros(160)),
    (np.zeros((160,1)),np.zeros((160,1))),
    (np.zeros((160,1)),np.zeros(159)),
    (np.full((160,1),np.nan),np.zeros(160)),
    (np.zeros((160,1)),np.full(160,np.inf)),
])
def test_invalid_fit_data_fail_explicitly(X,y):
    with pytest.raises(ValueError):
        fit_mechanism(X,y)


def test_bad_forecast_shape_and_overflow_fail_explicitly():
    X=np.linspace(-2,2,160)[:,None]
    model=fit_mechanism(X,X[:,0]**2)
    with pytest.raises(ValueError):model.predict(np.zeros((2,2)))
    with pytest.raises(ValueError):model.predict(np.full((2,1),np.inf))
    with pytest.raises(ValueError):model.predict(np.array([[1e308]]))


def test_family_override_and_minimum_split_are_reported():
    X=np.linspace(-1,1,120)[:,None]
    model=fit_mechanism(X,np.tanh(X[:,0]),families=('linear',))
    report=model.report()
    assert report['selected_family']=='linear'
    assert report['selection_train_count']==80 and report['selection_count']==40
    with pytest.raises(ValueError):fit_mechanism(X,X[:,0],families=('unknown',))


def test_complex_data_and_nonnumeric_gain_are_rejected_without_coercion():
    X=np.linspace(-1,1,160)[:,None]
    with pytest.raises(ValueError):fit_mechanism(X+1j,X[:,0])
    with pytest.raises(ValueError):fit_mechanism(X,X[:,0]+1j)
    with pytest.raises(ValueError):fit_mechanism(X,X[:,0],min_gain='invalid')

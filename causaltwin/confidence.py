"""Versioned model-confidence diagnostics; no field or causal coverage guarantee."""
from copy import deepcopy

import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta

from .engine import IDX, NODES, TAU, last_residual


def binomial_upper(failures, samples, confidence=.95):
    """One-sided exact fixed-action MC bound, conditional on a fitted simulator.

    Selection and causal/model error are NOT covered by this quantity.
    """
    if (not np.isfinite([failures,samples,confidence]).all() or failures!=int(failures)
            or samples!=int(samples) or not 0 < confidence < 1 or samples < 1 or not 0 <= failures <= samples):
        raise ValueError('Invalid binomial counts/confidence.')
    return 1. if failures == samples else float(beta.ppf(confidence,failures+1,samples-failures))


def bounded_posterior(weights, log_likelihood, initial_prior, temperature=.1, log_bf_limit=4.):
    """Tempered update with cumulative odds change bounded relative to initial prior.

    A short, misspecified observation cannot erase alternative worlds. The budget is
    a sensitivity constraint, not a lower bound on true-world probability.
    """
    w,ll,prior=map(lambda x:np.asarray(x,float),(weights,log_likelihood,initial_prior))
    if (w.ndim!=1 or w.shape!=ll.shape or w.shape!=prior.shape or not np.isfinite(ll).all()
            or not np.isfinite(w).all() or not np.isfinite(prior).all()
            or (w<0).any() or (prior<=0).any() or not np.isclose(w.sum(),1)
            or not np.isclose(prior.sum(),1) or not np.isfinite([temperature,log_bf_limit]).all()
            or not 0<temperature<=1 or log_bf_limit<=0):
        raise ValueError('Likelihoods must be finite and prior normalized and positive.')
    evidence=np.log(np.maximum(w,1e-300)/prior)+temperature*(ll-ll.max())
    evidence=np.clip(evidence-evidence.max(),-log_bf_limit,0.)
    logw=np.log(prior)+evidence
    return np.exp(logw-logsumexp(logw))


def innovation_loglik(world, history, paths, forced_nodes, df=5):
    """Joint Student-t innovations, with AR persistence and shrinkage covariance.

    Accounts for observed residual correlation/heavy tails. Does not identify
    unobserved mechanisms or turn observational fit into intervention validity.
    """
    paths=np.asarray(paths,float)
    if paths.ndim==2: paths=paths[None]
    if not np.isfinite(paths).all(): raise ValueError('Probe observations must be finite.')
    history=np.asarray(history)[-(TAU+1):]
    history_length=len(history)
    n,d,_=paths.shape
    full=np.concatenate([np.repeat(history[None],n,axis=0),paths],axis=1)
    previous=last_residual(world,history)
    columns=[IDX[node] for node in NODES if node not in forced_nodes]
    innovations=[]
    for node in NODES:
        if node in forced_nodes: continue
        j=IDX[node]; intercept,coef,_=world.post[node]
        prediction=np.full((n,d),intercept)
        for c,(parent,lag) in zip(coef,world.parents[node]):
            prediction+=c*full[:,history_length-lag:history_length-lag+d,IDX[parent]]
        residual=paths[:,:,j]-prediction
        lagged=np.concatenate([np.full((n,1),previous[j]),residual[:,:-1]],axis=1)
        innovations.append(residual-world.phi[j]*lagged)
    residual=np.stack(innovations,axis=-1)
    covariance=np.atleast_2d(np.cov(world.resid[:,columns],rowvar=False))
    covariance=.75*covariance+.25*np.diag(np.diag(covariance))+np.eye(len(columns))*1e-6
    sign,logdet=np.linalg.slogdet(covariance)
    if sign<=0: raise ValueError('Invalid innovation covariance.')
    distance=np.einsum('nti,ij,ntj->nt',residual,np.linalg.inv(covariance),residual)
    return (-.5*logdet-.5*(df+len(columns))*np.log1p(distance/df)).sum(axis=1)


def update_weights(worlds, weights, initial_prior, history, path, forced_nodes, temperature=.1, log_bf_limit=4.):
    ll=np.array([innovation_loglik(w,history,path,forced_nodes)[0] for w in worlds])
    return bounded_posterior(weights,ll,initial_prior,temperature,log_bf_limit)


def inflate_worlds(worlds, scale=1.):
    if not np.isfinite(scale) or scale<1: raise ValueError('Residual scale must be finite and >=1.')
    if scale==1: return worlds
    out=deepcopy(worlds)
    for w in out:
        w.resid=w.resid*scale
        if w.isig is not None: w.isig=w.isig*scale
        w.post={n:(b,c,s*scale) for n,(b,c,s) in w.post.items()}
    return out


def fit_calibration(predicted, observed_risk, seeds):
    """Fit an empirical reporting correction on declared development incidents only."""
    from sklearn.isotonic import IsotonicRegression
    p,y=np.asarray(predicted,float),np.asarray(observed_risk,float)
    if p.shape!=y.shape or p.ndim!=1 or len(p)<4 or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('At least four finite development predictions/outcomes required.')
    if ((p<0)|(p>1)|(y<0)|(y>1)).any(): raise ValueError('Risks must be probabilities.')
    model=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(p,y)
    return {'x':model.X_thresholds_.tolist(),'y':model.y_thresholds_.tolist(),
            'training_seeds':sorted(set(map(int,seeds))), 'samples':len(p),
            'scope':'development cooling simulator only; not field or uploaded-data calibration',
            'use':'Reporting adjustment only; does not certify action safety or change planner choices.'}


def calibrated_risk(predicted,calibration):
    if not np.isfinite(predicted) or not 0<=predicted<=1: raise ValueError('Finite probability required.')
    return float(np.interp(predicted,calibration['x'],calibration['y']))


def forecast_residuals(world,history,samples,seed,released_nodes=(),release_context=None):
    """Infer natural-equation residuals without treating do-values as disturbances.

    Forced-node innovations are unobserved. Marginalize their pre-release AR
    evolution from the pre-intervention history. This does not condition those
    hidden innovations on downstream observations; it is a declared approximation.
    """
    initial=last_residual(world,np.asarray(history))
    residuals=np.tile(initial,(samples,1))
    if released_nodes:
        indices=[IDX[n] for n in released_nodes]
        if release_context is None:
            residuals[:,indices]=0.  # Explicit mean-zero fallback when past intervention context is unavailable.
        else:
            e=np.tile(last_residual(world,np.asarray(release_context['history'])),(samples,1))
            rng=np.random.default_rng(seed+137)
            for _ in range(release_context['duration']):
                e=world.phi*e+world.resid[rng.integers(0,len(world.resid),samples)]
            residuals[:,indices]=e[:,indices]
    return residuals

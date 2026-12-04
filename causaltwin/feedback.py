"""Act immediately, observe once, and guard a bounded correction against retention.

All predictions consume fitted worlds/observations only. The paired finite-sample
bound concerns Monte Carlo error in the fitted mixture, not causal or field safety.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from .confidence import forecast_residuals, update_weights
from .engine import IDX, LEVERS, L_FAIL, RANGE, TAU, decide, rollout_world
from .plant import FAIL_DEV
from .trajectory import TrajectoryConfig, action_forecast

VERSION='act-observe-correct-v1'


@dataclass(frozen=True)
class FeedbackConfig:
    observe_minutes: int=2
    screening_samples: int=24
    validation_samples: int=1024
    delta: float=.05
    max_model_risk_increase: float=.01
    min_utility_gain: float=.1
    temperature: float=.1
    log_bf_limit: float=4.
    risk_bound: str='bernstein'

    def __post_init__(self):
        for count in [self.observe_minutes,self.screening_samples,self.validation_samples]:
            if not isinstance(count,int) or isinstance(count,bool) or count<2:
                raise ValueError('Observation and simulation counts must be integers >=2.')
        if (not np.isfinite([self.delta,self.max_model_risk_increase,self.min_utility_gain,
                             self.temperature,self.log_bf_limit]).all()
                or not 0<self.delta<1 or not 0<=self.max_model_risk_increase<=1
                or self.min_utility_gain<0 or not 0<self.temperature<=1 or self.log_bf_limit<=0):
            raise ValueError('Invalid feedback confidence settings.')
        if self.risk_bound not in ('bernstein','exact_discordance'):
            raise ValueError('Unknown paired model-risk bound.')


def paired_risk_upper(differences,delta=.05):
    """Empirical Bernstein upper bound for independent d_m in [-1,1].

    Maurer/Pontil (COLT2009), Theorem4, rescaled from [0,1]. Pairs may
    share noise; different Monte Carlo indices must be independent. Candidate,
    incumbent, posterior and observation context must be fixed before sampling.
    """
    d=np.asarray(differences,float)
    if (d.ndim!=1 or len(d)<2 or not np.isfinite(d).all() or (np.abs(d)>1+1e-12).any()
            or not np.isfinite(delta) or not 0<delta<1):
        raise ValueError('At least two finite paired differences in [-1,1] required.')
    log=np.log(2/delta)
    return float(min(1.,d.mean()+np.sqrt(2*d.var(ddof=1)*log/len(d))+14*log/(3*(len(d)-1))))


def discordance_risk_upper(incumbent,correction,weights,seed,delta=.05):
    """Exact upper bound on fixed-pair modeled mixture risk difference.

    One independently sampled world per MC index creates signed Bernoulli
    discordances. Two one-sided Clopper-Pearson bounds with delta/2 each
    give a union-bound upper limit on P(correction-only failure) minus
    P(incumbent-only failure). Model error remains outside this guarantee.
    """
    old,new=np.asarray(incumbent),np.asarray(correction)
    weights=np.asarray(weights,float)
    if (old.shape!=new.shape or old.ndim!=2 or old.shape[1]<2 or weights.shape!=(old.shape[0],)
            or not np.isin(old,[0,1]).all() or not np.isin(new,[0,1]).all()
            or not np.isfinite(weights).all() or (weights<0).any() or not np.isclose(weights.sum(),1)
            or not np.isfinite(delta) or not 0<delta<1):
        raise ValueError('Paired binary failure arrays and fixed normalized mixture required.')
    M=old.shape[1]
    indices=np.random.default_rng(seed).choice(len(weights),size=M,p=weights)
    d=new[indices,np.arange(M)].astype(int)-old[indices,np.arange(M)].astype(int)
    bad,good=int((d==1).sum()),int((d==-1).sum())
    alpha=delta/2
    upper=1. if bad==M else float(beta.ppf(1-alpha,bad+1,M-bad))
    lower=0. if good==0 else float(beta.ppf(alpha,good,M-good+1))
    return upper-lower,{'positive':bad,'negative':good,'paired_samples':M,'delta_per_tail':alpha}


def absolute_forcing(candidates,original_base):
    """Index0 releases commands; positive settings use the ORIGINAL incident base."""
    if not all(lv in original_base and np.isfinite(original_base[lv]) for lv in LEVERS):
        raise ValueError('Finite original incident base required for each lever.')
    forcing={lv:np.full(len(candidates)+1,np.nan) for lv in LEVERS}
    for j,fix in enumerate(candidates,1):
        if fix is None: continue
        lever,delta,cost=fix
        if (lever not in LEVERS or not np.isfinite([delta,cost]).all()
                or not 0<delta<=.3*RANGE+1e-12 or cost<0):
            raise ValueError('Correction must be in the original positive one-lever action grid.')
        command=float(original_base[lever]+delta)
        if not -RANGE<=command<=RANGE: raise ValueError('Absolute command exceeds site model limits.')
        forcing[lever][j]=command
    return forcing


def retain_or_correct(incumbent,candidate,risk_upper,gain_lower,world_no_harm,tolerance,min_gain):
    return candidate if world_no_harm and risk_upper<=tolerance and gain_lower>min_gain else incumbent


def initial_action(worlds,weights,history,candidates,horizon,seed,config=None):
    config=config or FeedbackConfig()
    tc=TrajectoryConfig(continuation_samples=config.screening_samples,
                         validation_samples=config.validation_samples)
    decision,_,_=action_forecast(worlds,np.asarray(weights,float),history,candidates,horizon,tc,seed,validate=True)
    return decision.fix


def _failures(worlds,history,candidates,base,horizon,config,seed,samples,released,context):
    forcing=absolute_forcing(candidates,base)
    values=[]
    for w in worlds:
        residuals=forecast_residuals(w,history,samples,seed,released,context)
        tr=rollout_world(w,history,horizon,forcing,samples,seed,n_cand=len(candidates)+1,
                         initial_residual=residuals)
        if not np.isfinite(tr).all(): raise ValueError('Nonfinite prediction; no correction is justified.')
        values.append((tr[:,:,:,IDX['rk']]>FAIL_DEV).any(axis=-1))
    return np.stack(values)


def correct_action(worlds,prior,history_before,path,incumbent,candidates,horizon,seed,config=None,guard=True):
    config=config or FeedbackConfig()
    before,path=np.asarray(history_before,float),np.asarray(path,float)
    if (before.ndim!=2 or before.shape[1]!=9 or len(before)<TAU+1 or path.ndim!=2 or path.shape[1]!=9
            or not np.isfinite(before).all() or not np.isfinite(path).all()
            or len(path)!=config.observe_minutes or len(path)>=horizon):
        raise ValueError('Finite observed history and fixed checkpoint leaving a positive horizon required.')
    prior=np.asarray(prior,float)
    incumbent=None if incumbent is None else tuple(incumbent)
    if incumbent is not None and incumbent not in candidates:
        raise ValueError('Incumbent must belong to the original action grid.')
    base={lv:float(before[-1,IDX[lv]]) for lv in LEVERS}
    history=np.vstack([before,path])[-TAU-1:]
    released=set() if incumbent is None else {incumbent[0]}
    context={'history':before,'duration':len(path)} if incumbent is not None else None
    posterior=update_weights(worlds,prior,prior,before,path,released,config.temperature,config.log_bf_limit)
    H=horizon-len(path)
    screening=_failures(worlds,history,candidates,base,H,config,seed,config.screening_samples,released,context)
    decision=decide(worlds,posterior,screening.mean(axis=2),candidates)
    candidate=None if decision.fix is None else tuple(decision.fix)
    # This pair is frozen before independent validation. A rejection never starts
    # another search on the same validation samples.
    validation=_failures(worlds,history,[incumbent,candidate],base,H,config,seed+87731,
                         config.validation_samples,released,context)
    old,new=validation[:,1,:],validation[:,2,:]
    differences=posterior@(new.astype(float)-old.astype(float))
    counts=None
    if config.risk_bound=='exact_discordance':
        upper,counts=discordance_risk_upper(old,new,posterior,seed+190001,config.delta)
    else:
        upper=paired_risk_upper(differences,config.delta)
    old_risk,new_risk=float(posterior@old.mean(1)),float(posterior@new.mean(1))
    old_cost=0. if incumbent is None else float(incumbent[2])
    new_cost=0. if candidate is None else float(candidate[2])
    # Duration-weighted effort makes the two stages comparable to a held command.
    cost_saving=(old_cost-new_cost)*H/horizon
    gain_lower=-L_FAIL*upper+cost_saving
    significant=posterior>=.05
    if not significant.any(): significant[:]=True
    no_harm=bool((new.mean(1)[significant]<=old.mean(1)[significant]+.05).all())
    chosen=(retain_or_correct(incumbent,candidate,upper,gain_lower,no_harm,
                             config.max_model_risk_increase,config.min_utility_gain) if guard else candidate)
    changed=chosen!=incumbent
    risk=new_risk if changed else old_risk
    return {'version':VERSION,'fix':chosen,'selected_fix':chosen,'candidate_fix':candidate,
            'incumbent_fix':incumbent,'changed':changed,'kind':'MODEL_GUARDED' if guard and changed else
            ('UNGUARDED' if not guard else 'KEEP_INCUMBENT'),
            'model_risk':risk,'incumbent_model_risk':old_risk,'candidate_model_risk':new_risk,
            'model_risk_difference_upper':upper,'model_utility_gain_lower':gain_lower,
            'risk_bound_method':config.risk_bound,'discordance_counts':counts,
            'model_guard_passed':bool(changed and guard),'world_point_no_harm':no_harm,
            'model_absolute_risk_limited':bool(risk<=.15),'validation_samples':config.validation_samples,
            'posterior':posterior.tolist(),'absolute_commands':{
                lv:float(base[lv]+chosen[1]) for lv in LEVERS if chosen is not None and chosen[0]==lv},
            'reason':('Correction passed a conditional fitted-mixture MC comparison.' if guard and changed else
                      'Retained the exact incumbent; no sufficiently supported correction.' if guard else
                      'Unfiltered checkpoint model choice, provided as an ablation.'),
            'confidence_scope':'Selected-pair fitted-mixture Monte Carlo bound only; no model-error, causal, whole-policy or field safety guarantee.',
            'backup_status':'MODEL_RISK_WITHIN_TARGET' if risk<=.15 else 'NO_MODEL_FEASIBLE_BACKUP_ESTABLISHED'}

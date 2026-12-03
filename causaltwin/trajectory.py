"""Observation-only, full-horizon trajectory selection (separate from frozen v2).

Prefix failure and survival-weighted continuation are scored together. No function
here reads a hidden plant. Costs use the same illustrative units as the cooling demo.
"""
from dataclasses import asdict, dataclass

import numpy as np

from .confidence import binomial_upper, forecast_residuals, update_weights
from .engine import (CFG, IDX, LEVERS, L_FAIL, TAU, decide, fail_prob,
                     last_residual,pfail_matrix, rollout_world)
from .plant import FAIL_DEV, LEVER_COST

VERSION='trajectory-selector-v1'


@dataclass(frozen=True)
class TrajectoryConfig:
    residual_scale: float=1.
    temperature: float=.1
    log_bf_limit: float=4.
    max_prefix_risk: float=.1
    min_gain: float=.1
    observation_paths: int=4
    continuation_samples: int=24
    prefix_samples: int=64
    validation_samples: int=512
    max_probe_duration: int=4

    def __post_init__(self):
        if (not np.isfinite([self.residual_scale,self.temperature,self.log_bf_limit,
                             self.max_prefix_risk,self.min_gain]).all()
                or self.residual_scale<1 or not 0<self.temperature<=1 or self.log_bf_limit<=0
                or not 0<self.max_prefix_risk<1 or self.min_gain<0):
            raise ValueError('Invalid trajectory confidence settings.')
        for n in (self.observation_paths,self.continuation_samples,self.prefix_samples,self.validation_samples,self.max_probe_duration):
            if not isinstance(n,int) or isinstance(n,bool) or n<1:
                raise ValueError('Trajectory counts and durations must be positive integers.')


def sequence_risk(prefix_failed, continuation):
    failed=np.asarray(prefix_failed,bool); p=np.asarray(continuation,float)
    if failed.shape!=p.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Finite continuation probabilities must match prefix paths.')
    return float(np.where(failed,1.,p).mean())


def remaining_history(history,path,horizon):
    if not 0<len(path)<horizon: raise ValueError('Probe must leave a positive remaining horizon.')
    return np.vstack([history,path])[-(TAU+1):],horizon-len(path)


def prefix_allowed(risks, immediate_risks, maximum=.1):
    p,q=map(lambda x:np.asarray(x,float),(risks,immediate_risks))
    return bool(np.isfinite(p).all() and np.isfinite(q).all() and (p<=maximum).all()
                and (p<=q+.02).all())


def select_option(options, failure_cost=L_FAIL):
    allowed=[o for o in options if o['allowed']]
    if not allowed: raise ValueError('At least escalation must be available.')
    return min(allowed,key=lambda o:(o['cost']+failure_cost*o['risk'],o['mode']!='immediate'))


def action_index(fix,candidates):
    return 0 if fix is None else 1+candidates.index(fix)


def action_forecast(worlds,weights,history,candidates,horizon,config,seed,validate=False,
                    released_nodes=None,release_context=None):
    def matrix(candidates,samples,random_seed):
        residuals=[forecast_residuals(w,history,samples,random_seed,released_nodes or (),release_context) for w in worlds]
        return pfail_matrix(worlds,history,candidates,horizon,M=samples,seed=random_seed,initial_residuals=residuals)
    P=matrix(candidates,config.continuation_samples,seed)
    decision=decide(worlds,weights,P,candidates)
    j=action_index(decision.fix,candidates)
    risk=float(weights@P[:,j])
    upper=None
    if validate:
        selected=[] if decision.fix is None else [decision.fix]
        checked=matrix(selected,config.validation_samples,seed+87631)
        risk=float(weights@checked[:,-1])
        # Simultaneous across fitted worlds, after fresh independent action validation.
        confidence=1-.05/len(worlds)
        per_world_upper=np.array([binomial_upper(round(p*config.validation_samples),config.validation_samples,confidence)
                                  for p in checked[:,-1]])
        upper=float(weights@per_world_upper)
        decision.p_weighted=risk
        significant=np.asarray(weights)>=.05
        if not significant.any(): significant[:]=True
        decision.p_worst=float(checked[significant,-1].max())
        decision.k_ok=int((checked[:,-1]<=.15).sum())
        if decision.kind=='DECIDE':
            verified=decide(worlds,weights,checked,selected)
            if (verified.kind!='DECIDE' or upper>CFG['max_w']
                    or (per_world_upper[significant]>CFG['max_worst']).any()):
                decision.kind='UNVERIFIED'
    return decision,risk,upper


def select_trajectory(worlds,weights,history,candidates,horizon=30,config=None,seed=0,
                      initial_prior=None,random_probe=False):
    """Choose immediate action, one probe, stabilize+probe, or no-action escalation.

    Prefix risk is checked against both an absolute bound and immediate action.
    Final action risk is recomputed at every simulated endpoint and posterior.
    Nested path count is deliberately small; score uncertainty is not a guarantee.
    """
    config=config or TrajectoryConfig()
    if horizon<1: raise ValueError('Positive horizon required.')
    W=np.asarray(weights,float); prior=W.copy() if initial_prior is None else np.asarray(initial_prior,float)
    dec,risk,upper=action_forecast(worlds,W,history,candidates,horizon,config,seed,validate=True)
    nochange=pfail_matrix(worlds,history,[],horizon,M=config.prefix_samples,seed=seed,
        initial_residuals=[forecast_residuals(w,history,config.prefix_samples,seed) for w in worlds])[:,0]
    immediate={'mode':'immediate','risk':risk,'cost':dec.cost,'allowed':dec.fix is not None,
               'fix':dec.fix,'kind':dec.kind,'mc_upper':upper}
    options=[immediate,{'mode':'escalate','risk':float(W@nochange),'cost':0.,'allowed':True,
                        'fix':None,'kind':'ABSTAIN','reason':'No simulated human rescue is credited.'}]
    rng=np.random.default_rng(seed+1301)
    # Fixed small experiment menu; single-experiment receding decision, not exhaustive policy optimization.
    for duration in (2,4):
        if duration>config.max_probe_duration or duration>=horizon: continue
        immediate_prefix=[]
        for w in worlds:
            forced=None if dec.fix is None else {dec.fix[0]:np.array([history[-1,IDX[dec.fix[0]]]+dec.fix[1]])}
            tr=rollout_world(w,history,duration,forced,config.prefix_samples,seed,
                             initial_residual=last_residual(w,history))
            count=int((tr[0,:,:,IDX['rk']]>FAIL_DEV).any(axis=1).sum())
            immediate_prefix.append(binomial_upper(count,config.prefix_samples))
        for lever in LEVERS:
            for stabilize in (False,True):
                if stabilize and (dec.fix is None or dec.fix[0]==lever): continue
                forced={lever:np.array([history[-1,IDX[lever]]+1.5])}
                if stabilize:
                    forced[dec.fix[0]]=np.array([history[-1,IDX[dec.fix[0]]]+dec.fix[1]])
                prefix=[]; paths=[]; latent_endpoints=[]
                for w in worlds:
                    rolled,end_residual=rollout_world(w,history,duration,forced,config.prefix_samples,seed+17,
                                       initial_residual=last_residual(w,history),return_residual=True)
                    tr=rolled[0]
                    count=int((tr[:,:,IDX['rk']]>FAIL_DEV).any(axis=1).sum())
                    prefix.append(binomial_upper(count,config.prefix_samples))
                    paths.append(tr)
                    latent_endpoints.append(end_residual[0])
                mode='stabilize_probe' if stabilize else 'probe'
                option={'mode':mode,'probe':[lever,1.5,duration],'stabilization':dec.fix if stabilize else None,
                        'allowed':prefix_allowed(prefix,immediate_prefix,config.max_prefix_risk),
                        'prefix_upper_max':float(max(prefix)), 'risk':1.,'cost':0.}
                if not option['allowed']:
                    option['reason']='Prefix exceeds absolute model-MC risk limit or immediate-action prefix.'
                    options.append(option); continue
                failures=[]; continuation=[]; costs=[]
                generating=rng.choice(len(worlds),size=config.observation_paths,p=W)
                for k,i in enumerate(generating):
                    sample=int(rng.integers(config.prefix_samples))
                    path=paths[i][sample]
                    failed=bool((path[:,IDX['rk']]>FAIL_DEV).any())
                    failures.append(failed)
                    if failed: continuation.append(0.); costs.append(0.); continue
                    post=update_weights(worlds,W,prior,history,path,set(forced),config.temperature,config.log_bf_limit)
                    endpoint,remaining=remaining_history(history,path,horizon)
                    final,_,_=action_forecast(worlds,post,endpoint,candidates,remaining,config,seed+k+70,
                        validate=True,released_nodes=set(forced),release_context={'history':history,'duration':duration})
                    # The posterior chooses an action. Risk is scored in the outer
                    # generating mechanism, retaining its actual hidden innovation state.
                    final_forced=None if final.fix is None else {
                        final.fix[0]:np.array([endpoint[-1,IDX[final.fix[0]]]+final.fix[1]])}
                    scored=rollout_world(worlds[i],endpoint,remaining,final_forced,config.validation_samples,
                        seed+97000+k,initial_residual=latent_endpoints[i][sample])
                    continuation.append(float(fail_prob(scored)[0])); costs.append(final.cost)
                prefix_cost=.04*duration+.02*1.5*LEVER_COST[lever]*duration
                stabilization_cost=dec.cost if stabilize else 0.
                option.update(risk=sequence_risk(failures,continuation),
                              cost=prefix_cost+stabilization_cost+float(np.mean(costs)),
                              probe_cost=prefix_cost+stabilization_cost,
                              reason='Includes prefix failures, evolved observations, posterior and remaining-horizon fix.')
                options.append(option)
    immediate_best=select_option(options[:2])
    # A delayed alternative must beat acting now by a declared utility margin.
    for o in options[2:]:
        if not random_probe and o['allowed'] and o['cost']+L_FAIL*o['risk']+config.min_gain>=immediate_best['cost']+L_FAIL*immediate_best['risk']:
            o['allowed']=False; o['reason']='No sufficient whole-trajectory utility gain over immediate action/escalation.'
    eligible=[o for o in options[2:] if o['allowed']]
    selected=eligible[int(rng.integers(len(eligible)))] if random_probe and eligible else select_option(options)
    return {'version':VERSION,'selected':selected,'alternatives':options,'config':asdict(config),
            'risk_scope':'Fitted-model complete sequence; nested Monte Carlo, not empirical or field safety.'}

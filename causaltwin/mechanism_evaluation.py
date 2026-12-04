"""Paired immediate-action model-family pilot; hidden outcomes stay in scoring."""
from time import perf_counter

import numpy as np

from .engine import decide, fail_prob, forced_for
from .nonlinear import FAMILIES, fit_world, rollout
from .pipeline import prepare
from .plant import FAIL_DEV, IDX, LEVERS, LEVER_COST
from .reliability import STRATA, scenario_for_stratum

# Six commands per lever. Shared by both planners and the recoverability check.
CANDIDATES=[(lv,float(step),float(step/12*10*LEVER_COST[lv]))
            for lv in LEVERS for step in (.6,1.2,1.8,2.4,3.,3.6)]
POLICIES=('linear','nonlinear','family_robust')


def plan(graphs,A,dep,fit_rows,horizon,families,seed,M=64,return_risks=False):
    """No Scenario or Plant crosses the planner interface."""
    worlds=[fit_world(g,A,dep,fit_rows,families) for g in graphs]
    weights=np.array([w.weight for w in worlds]);weights/=weights.sum()
    force=forced_for(CANDIDATES,{lv:A[-1,IDX[lv]] for lv in LEVERS})
    risks=np.array([fail_prob(rollout(w,A[-w.max_lag-1:],horizon,force,M,seed,
                                    n_cand=len(CANDIDATES)+1)) for w in worlds])
    decision=decide(graphs,weights,risks,CANDIDATES)
    # The no-change choice competes under exactly the same model thresholds.
    checked=weights>=.05
    if not checked.any():checked[:]=True
    if weights@risks[:,0]<=.02 and risks[checked,0].max()<=.05:
        fix=None;index=0;kind='NO_CHANGE'
    else:
        fix=decision.fix;index=0 if fix is None else CANDIDATES.index(fix)+1;kind=decision.kind
    result={'fix':list(fix) if fix else None,'kind':kind,
            'model_risk':float(weights@risks[:,index]),
            'model_worst':float(risks[checked,index].max()),
            'worlds':len(worlds),
            'selected_nonlinear_nodes':sum(w.models[n].report()['selected_family']!='linear'
                                           for w in worlds for n in w.models)}
    if return_risks:result['_risk_matrix']=risks
    return result


def retain_reference(reference,alternative,weights,candidates=CANDIDATES):
    """Retain both mechanism families and choose against their risk envelope.

    This conservative score is not a calibrated probability. Safe-model labels
    require both families to pass weighted, checked-world and no-harm criteria.
    If none passes, execute the lowest cost+risk choice (including no change),
    label it UNVERIFIED and measure its consequences rather than hiding it.
    """
    reference,alternative,weights=map(lambda x:np.asarray(x,float),(reference,alternative,weights))
    if (reference.shape!=alternative.shape or reference.ndim!=2 or
        reference.shape!=(len(weights),len(candidates)+1) or not np.isclose(weights.sum(),1.) or
        (weights<0).any() or not np.isfinite(weights).all() or
        any(not np.isfinite(p).all() or (p<0).any() or (p>1).any() for p in (reference,alternative))):
        raise ValueError('Finite probability matrices and normalized weights required.')
    checked=weights>=.05
    if not checked.any():checked[:]=True
    risk=np.maximum(weights@reference,weights@alternative)
    worst=np.maximum(reference[checked].max(0),alternative[checked].max(0))
    no_harm=np.logical_and((reference[checked]<=reference[checked,0,None]+.05).all(0),
                           (alternative[checked]<=alternative[checked,0,None]+.05).all(0))
    safe=(risk<=.02)&(worst<=.05)&no_harm
    costs=np.array([0.]+[c[2] for c in candidates])
    if safe.any():
        selected=int(np.flatnonzero(safe)[np.argmin(costs[safe])])
        kind='NO_CHANGE' if selected==0 else 'DECIDE'
    else:
        selected=int(np.argmin(costs+30*risk));kind='UNVERIFIED'
    return {'fix':list(candidates[selected-1]) if selected else None,'kind':kind,
            'model_risk':float(risk[selected]),'model_worst':float(worst[selected]),
            'model_probability_estimate':False,
            'risk_scope':'Maximum of two fitted-family weighted risks; an uncalibrated envelope score.'}


def score(scenario,horizon,fix,seed,samples):
    forced=None if fix is None else {fix[0]:float(scenario.df.iloc[-1][fix[0]]+fix[1])}
    paths,_=scenario.plant.rollout(scenario.hist,horizon,samples,np.random.default_rng(seed),forced)
    return float((paths[:,:,IDX['rk']]>FAIL_DEV).any(1).mean())


def evaluate(seed,stratum,model_samples=64,score_samples=512):
    record={'seed':seed,'stratum':stratum,'policies':{}}
    try:
        scenario,horizon=scenario_for_stratum(seed,stratum)
        record['horizon']=horizon
        if not scenario.ok:
            return dict(record,excluded=True,reason='Dangerous-incident generator eligibility rule failed.')
        prepared=prepare(scenario,seed)
        rows=np.arange(prepared.t_maint+60,len(prepared.A))
        truth_seed=seed*100003+9601
        baseline=score(scenario,horizon,None,truth_seed,score_samples)
        # Evaluation only: never supplied to fitting, family choice or planning.
        truth=[score(scenario,horizon,c,truth_seed,score_samples) for c in CANDIDATES]
        record.update(no_change_risk=baseline,oracle_grid_risk=min(truth),
                      recoverable=min(truth)<=.15,score_samples=score_samples)
        matrices={};planning_times={}
        for policy,families in [('linear',('linear',)),('nonlinear',FAMILIES),('family_robust',None)]:
            start=perf_counter()
            try:
                if policy=='family_robust':
                    weights=np.array([w.weight for w in prepared.worlds]);weights/=weights.sum()
                    output=retain_reference(matrices['linear'],matrices['nonlinear'],weights)
                else:
                    output=plan(prepared.worlds,prepared.A,prepared.dep,rows,horizon,families,seed,
                                model_samples,return_risks=True)
                    matrices[policy]=output.pop('_risk_matrix')
                fix=output['fix'];risk=baseline if fix is None else truth[CANDIDATES.index(tuple(fix))]
                seconds=perf_counter()-start
                if policy=='family_robust':seconds+=sum(planning_times.values())
                else:planning_times[policy]=seconds
                output.update(true_risk=risk,absolute_risk_error=abs(output['model_risk']-risk),
                              success=risk<=.15,harm=risk>baseline+.05,
                              action=fix is not None,missed_recoverable=min(truth)<=.15 and risk>.15,
                              cost=0. if fix is None else fix[2],seconds=seconds)
                record['policies'][policy]=output
            except (ValueError,np.linalg.LinAlgError,FloatingPointError,KeyError) as exc:
                record['policies'][policy]={'error':f'{type(exc).__name__}: {exc}',
                                            'seconds':perf_counter()-start}
        return record
    except Exception as exc:
        # A scored error, retained in both the raw record and conservative totals.
        return dict(record,error=f'{type(exc).__name__}: {exc}')


def interval(values,seed=781,n=4000):
    values=np.asarray(values,float)
    if not len(values):return {'n':0,'mean':None,'lo':None,'hi':None}
    rng=np.random.default_rng(seed)
    boot=values[rng.integers(len(values),size=(n,len(values)))].mean(1)
    lo,hi=np.quantile(boot,[.025,.975])
    return {'n':len(values),'mean':float(values.mean()),'lo':float(lo),'hi':float(hi)}


def summarize(records):
    eligible=[r for r in records if not r.get('excluded')]
    out={'attempted':len(records),'excluded':sum(bool(r.get('excluded')) for r in records),
         'eligible_including_errors':len(eligible),'policies':{},'strata':{}}
    for policy in POLICIES:
        rows=[r['policies'][policy] for r in eligible if not r.get('error') and
              policy in r['policies'] and not r['policies'][policy].get('error')]
        errors=len(eligible)-len(rows)
        metrics={key:float(np.mean([p[key] for p in rows])) if rows else None for key in
                 ('true_risk','model_risk','absolute_risk_error','success','harm','action','missed_recoverable','cost','seconds')}
        metrics.update(evaluated=len(rows),errors=errors,
                       operational_risk_exclusions_errors_as_failure=interval(
                           [r['policies'].get(policy,{}).get('true_risk',1.) if not r.get('error') else 1. for r in records]))
        out['policies'][policy]=metrics
    paired=[r for r in eligible if not r.get('error') and all(
            p in r['policies'] and not r['policies'][p].get('error') for p in ('linear','nonlinear'))]
    out['paired_nonlinear_minus_linear']={key:interval([r['policies']['nonlinear'][key]-r['policies']['linear'][key]
        for r in paired]) for key in ('true_risk','absolute_risk_error','success','harm','action','missed_recoverable','cost')}
    retained=[r for r in paired if 'family_robust' in r['policies'] and not r['policies']['family_robust'].get('error')]
    out['paired_retained_minus_linear']={key:interval([r['policies']['family_robust'][key]-r['policies']['linear'][key]
        for r in retained]) for key in ('true_risk','absolute_risk_error','success','harm','action','missed_recoverable','cost')}
    for stratum in STRATA:
        rows=[r for r in paired if r['stratum']==stratum]
        out['strata'][stratum]={'paired_cases':len(rows),
            'risk_difference':interval([r['policies']['nonlinear']['true_risk']-r['policies']['linear']['true_risk'] for r in rows])}
    out['interpretation']='Bounded pilot. Paired bootstrap intervals are descriptive; no powered superiority or causal-risk calibration guarantee. Exclusions and errors count as failure in operational risk. Unverified fallbacks are executed in this experiment, so reduced coverage cannot hide them.'
    return out

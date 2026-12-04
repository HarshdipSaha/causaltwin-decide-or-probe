"""Physical execution and incident-cluster evaluation of bounded feedback.

Planning receives only fitted worlds and observed rows. This separate execution
layer alone reads hidden plant state. Commands always reference the incident base.
"""
from dataclasses import asdict, dataclass
from itertools import product
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .confidence import binomial_upper
from .engine import TAU
from .feedback import FeedbackConfig, correct_action, initial_action
from .pipeline import CANDS, prepare
from .plant import FAIL_DEV, IDX, LEVERS, NODES
from .reliability import STRATA, scenario_for_stratum
from .reliability_report import cluster_interval

POLICIES=('guarded','unguarded','robust_immediate','engineering_pd')
VERSION='act-observe-correct-evaluation-v1'
_UNSET=object()


@dataclass(frozen=True)
class EngineeringConfig:
    lever: str='u_chw'
    kp: float=.8
    kd: float=.5
    target: float=0.

    def __post_init__(self):
        if self.lever not in LEVERS or not np.isfinite([self.kp,self.kd,self.target]).all() or min(self.kp,self.kd)<0:
            raise ValueError('Finite nonnegative engineering gains and a valid single lever required.')


def engineering_action(history,candidates,config):
    """Nominal-temperature PD, quantized to the same positive one-lever menu.

    Returned effort is relative to the original incident baseline, regardless of
    the observed actuator value after an earlier command. Zero effort means no
    forced intervention, not holding a previously changed command.
    """
    history=np.asarray(history,float)
    if history.ndim!=2 or history.shape[1]!=len(NODES) or len(history)<2 or not np.isfinite(history).all():
        raise ValueError('Finite observed history with at least two rows required.')
    lag=min(2,len(history)-1)
    slope=(history[-1,IDX['rk']]-history[-1-lag,IDX['rk']])/lag
    requested=float(np.clip(config.kp*(history[-1,IDX['rk']]-config.target)+config.kd*slope,0.,3.6))
    menu=[None]+[tuple(fix) for fix in candidates if fix[0]==config.lever and 0<fix[1]<=3.6+1e-12]
    return min(menu,key=lambda fix:abs((0. if fix is None else fix[1])-requested))


def absolute_command(base,fix,candidates):
    if fix is None:
        return None
    fix=tuple(fix)
    if fix not in candidates or not 0<fix[1]<=3.6+1e-12:
        raise ValueError('Command must belong to the original positive one-lever action menu.')
    return {fix[0]:float(base[fix[0]]+fix[1])}


def execute_feedback(prepared,seed,policy,config=None,engineering=None,horizon=30,
                     execution_seed=None,score_samples=160,candidates=None,incumbent=_UNSET):
    """Act now, observe the fixed prefix, optionally correct once, then score.

    A failed prefix is absorbing. Continuation uses independent simulator paths;
    averaging independent prefix branches estimates whole adaptive episode risk.
    """
    if policy not in POLICIES or score_samples<1:
        raise ValueError('Known policy and positive continuation sample count required.')
    config=config or FeedbackConfig()
    engineering=engineering or EngineeringConfig()
    candidates=CANDS if candidates is None else [tuple(c) for c in candidates]
    if not isinstance(horizon,int) or isinstance(horizon,bool) or horizon<1:
        raise ValueError('Positive integer horizon required.')
    duration=min(config.observe_minutes,horizon)
    started=perf_counter()
    history=np.asarray(prepared.A[-TAU-1:],float).copy()
    base={lever:float(history[-1,IDX[lever]]) for lever in LEVERS}
    if policy=='engineering_pd':
        incumbent=engineering_action(history,candidates,engineering)
    elif incumbent is _UNSET:
        worlds=prepared.worlds
        prior=np.asarray([w.weight for w in worlds],float);prior/=prior.sum()
        incumbent=initial_action(worlds,prior,history,candidates,horizon,seed,config)
    incumbent=None if incumbent is None else tuple(incumbent)
    forced=absolute_command(base,incumbent,candidates)
    execution_seed=seed*100003+701 if execution_seed is None else execution_seed
    endpoint=prepared.sc.hist.copy()
    prefix_rng=np.random.default_rng(execution_seed)
    observed=[]
    failed_prefix=False
    for _ in range(duration):
        paths,endpoint=prepared.sc.plant.rollout(endpoint,1,1,prefix_rng,forced=forced)
        observed.append(paths[0,0,:len(NODES)])
        if paths[0,0,IDX['rk']]>FAIL_DEV:
            failed_prefix=True
            break
    observed=np.asarray(observed)
    duration=len(observed)
    correction={}
    final_fix=incumbent
    changed=False
    kind='CONTINUE_INCUMBENT'
    if failed_prefix:
        final_fix=None
        kind='FAILED_PREFIX'
    elif duration>=horizon:
        kind='DEADLINE_COMPLETE'
    elif policy=='engineering_pd':
        final_fix=engineering_action(np.vstack([history,observed])[-TAU-1:],candidates,engineering)
        changed=final_fix!=incumbent
        kind='ENGINEERING_CORRECTION' if changed else 'ENGINEERING_CONTINUE'
    elif policy in ('guarded','unguarded'):
        worlds=prepared.worlds
        prior=np.asarray([w.weight for w in worlds],float);prior/=prior.sum()
        correction=correct_action(worlds,prior,history,observed,incumbent,candidates,
                                  horizon,seed,config,guard=policy=='guarded')
        final_fix=correction.get('fix',correction.get('selected_fix'))
        final_fix=None if final_fix is None else tuple(final_fix)
        changed=final_fix!=incumbent
        kind=correction.get('kind','CORRECTION' if changed else 'CONTINUE_INCUMBENT')
    final_forced=absolute_command(base,final_fix,candidates)
    remaining=horizon-duration
    if failed_prefix:
        risk,upper,realized=1.,1.,True
    elif remaining==0:
        risk,upper,realized=0.,None,False
    else:
        continuation,_=prepared.sc.plant.rollout(endpoint,remaining,score_samples,
            np.random.default_rng(execution_seed+99001),forced=final_forced)
        failures=(continuation[:,:,IDX['rk']]>FAIL_DEV).any(axis=1)
        risk=float(failures.mean())
        upper=binomial_upper(int(failures.sum()),score_samples)
        realized=bool(failures[0])
    initial_cost=0. if incumbent is None else float(incumbent[2])
    final_cost=0. if final_fix is None else float(final_fix[2])
    prefix_cost=initial_cost*duration/horizon
    continuation_cost=0. if failed_prefix else final_cost*remaining/horizon
    return {'policy':policy,'seed':seed,'version':VERSION,'horizon':horizon,'elapsed':duration,
            'initial_fix':None if incumbent is None else list(incumbent),
            'final_fix':None if final_fix is None else list(final_fix),
            'original_base':base,'initial_forced_absolute':forced,'final_forced_absolute':final_forced,
            'changed':changed,'kind':kind,'failed_prefix':failed_prefix,'p_fail':risk,
            'realized_failure':realized,'empirical_continuation_mc_upper':upper,
            'initial_cost':initial_cost,'final_cost':final_cost,'prefix_cost':prefix_cost,
            'continuation_cost':continuation_cost,'total_cost':prefix_cost+continuation_cost,
            'action_coverage':bool(incumbent is not None or final_fix is not None),
            'final_action_coverage':final_fix is not None,
            'model_risk':correction.get('model_risk'),
            'model_absolute_risk_limited':correction.get('model_absolute_risk_limited'),
            'model_guard_passed':correction.get('model_guard_passed'),
            'model_risk_difference_upper':correction.get('model_risk_difference_upper'),
            'correction':correction,
            'transcript':[{'forced_absolute':forced or {},'duration':duration,
                           'observations':observed.tolist(),'prefix_failed':failed_prefix,
                           'execution_seed':execution_seed}],
            'execution_and_scoring_s':perf_counter()-started,
            'uncertainty_scope':'Model guard is relative to a fitted-world mixture; empirical continuation MC bound is conditional on this observed prefix. Neither is a field-safety guarantee.'}


def evaluate_incident(seed,stratum,config=None,engineering=None,branches=4,score_samples=160):
    if branches<1:
        raise ValueError('Positive prefix branch count required.')
    started=perf_counter()
    record={'seed':seed,'stratum':stratum,'rows':[],'requested_branches':branches}
    config=config or FeedbackConfig()
    try:
        scenario,horizon=scenario_for_stratum(seed,stratum)
        record['horizon']=horizon
        if not scenario.ok:
            record.update(excluded=True,reason='Existing dangerous-incident construction did not meet its eligibility rule.')
            return record
        prepared=prepare(scenario,seed)
        prior=np.asarray([w.weight for w in prepared.worlds],float);prior/=prior.sum()
        initial_started=perf_counter()
        incumbent=initial_action(prepared.worlds,prior,prepared.A[-TAU-1:],CANDS,horizon,seed,config)
        record['shared_initial_planning_s']=perf_counter()-initial_started
        base={lever:float(prepared.A[-1,IDX[lever]]) for lever in LEVERS}
        def risk(fix):
            paths,_=scenario.plant.rollout(scenario.hist,horizon,score_samples,
                       np.random.default_rng(seed*100003+600),forced=absolute_command(base,fix,CANDS))
            return float((paths[:,:,IDX['rk']]>FAIL_DEV).any(axis=1).mean())
        baseline=risk(None)
        oracle=min(risk(fix) for fix in CANDS)
        record.update(p_nothing=baseline,oracle_grid_min_risk=oracle,oracle_recoverable=oracle<=.15,
                      n_worlds=len(prepared.worlds),preparation_s=perf_counter()-started)
    except Exception as error:
        record.update(preparation_error=type(error).__name__,reason=str(error))
        return record
    for branch in range(branches):
        for policy in POLICIES:
            try:
                row=execute_feedback(prepared,seed,policy,config,engineering,horizon,
                    execution_seed=seed*100003+branch*1009+701,score_samples=score_samples,incumbent=incumbent)
                row.update(branch=branch,harm=row['p_fail']>baseline+.05,success=row['p_fail']<=.15)
                record['rows'].append(row)
            except Exception as error:
                record['rows'].append({'policy':policy,'seed':seed,'branch':branch,
                                       'error':type(error).__name__,'reason':str(error)})
    record['total_s']=perf_counter()-started
    return record


def summarize(records,bootstrap_samples=2000):
    report={'requested_incidents':len(records),'generator_exclusions':sum(bool(r.get('excluded')) for r in records),
            'preparation_errors':sum('preparation_error' in r for r in records),'policies':{},'comparisons':{},'strata':{},
            'denominator_note':'All requested incidents included. Unavailable/excluded/error branches count as risk1 and zero success/coverage by conservative convention, not as observed failures.',
            'uncertainty_note':'Bootstrap resamples incident means, retaining their prefix branches as a cluster. Model-risk calibration is conditional on surviving prefixes; branch averaging estimates adaptive whole-episode risk.'}
    aggregate={}
    policies=[p for p in POLICIES if any(any(row['policy']==p for row in r.get('rows',[])) for r in records)] or list(POLICIES)
    for policy in policies:
        entries=[]
        for record in records:
            rows=[row for row in record.get('rows',[]) if row['policy']==policy]
            good=[row for row in rows if 'error' not in row]
            expected=int(record.get('requested_branches',len(rows) or 1))
            missing=max(0,expected-len(rows))
            risk=(sum(row.get('p_fail',1.) for row in rows)+missing)/expected
            coverage=sum(bool(row.get('action_coverage',False)) for row in good)/expected
            final_coverage=sum(bool(row.get('final_action_coverage',row.get('final_fix') is not None)) for row in good)/expected
            success=sum(row['p_fail']<=.15 for row in good)/expected
            entries.append({'risk':risk,'coverage':coverage,'final_coverage':final_coverage,'success':success,
                            'good':good,'errors':sum('error' in row for row in rows)+(0 if record.get('excluded') else missing)})
        aggregate[policy]=entries
        def metric(key):
            values=[np.mean([row[key] for row in e['good'] if row.get(key) is not None])
                    for e in entries if any(row.get(key) is not None for row in e['good'])]
            return None if not values else float(np.mean(values))
        biases=[]
        for entry in entries:
            pairs=[row['model_risk']-row['p_fail'] for row in entry['good']
                   if not row.get('failed_prefix') and row.get('model_risk') is not None]
            if pairs:
                biases.append(float(np.mean(pairs)))
        recoverable=[e for r,e in zip(records,entries) if r.get('oracle_recoverable')]
        report['policies'][policy]={'attempted_incidents':len(entries),
            'executed_incidents':sum(bool(e['good']) for e in entries),'executed_branches':sum(len(e['good']) for e in entries),
            'errors':sum(e['errors'] for e in entries),
            'operational_risk_error_as_failure':cluster_interval([e['risk'] for e in entries],bootstrap_samples=bootstrap_samples),
            'success':float(np.mean([e['success'] for e in entries])),
            'action_coverage':float(np.mean([e['coverage'] for e in entries])),
            'final_action_coverage':float(np.mean([e['final_coverage'] for e in entries])),
            'empirical_risk_successful_executions':metric('p_fail'),'prefix_failure':metric('failed_prefix'),
            'realized_failure':metric('realized_failure'),'changed':metric('changed'),'harm':metric('harm'),
            'total_cost':metric('total_cost'),'execution_and_scoring_s':metric('execution_and_scoring_s'),
            'model_guard_passed':metric('model_guard_passed'),
            'model_absolute_risk_limited':metric('model_absolute_risk_limited'),
            'conditional_model_minus_empirical':cluster_interval(biases,bootstrap_samples=bootstrap_samples),
            'calibration_incidents':len(biases),'oracle_recoverable_n':len(recoverable),
            'oracle_recoverable_risk':cluster_interval([e['risk'] for e in recoverable],bootstrap_samples=bootstrap_samples),
            'missed_recoverable_rate':float(np.mean([1-e['success'] for e in recoverable])) if recoverable else None}
    if 'guarded' in aggregate:
        for other in ('robust_immediate','engineering_pd','unguarded'):
            if other in aggregate:
                report['comparisons']['guarded_minus_'+other]=cluster_interval(
                    [a['risk']-b['risk'] for a,b in zip(aggregate['guarded'],aggregate[other])],
                    confidence=.975 if other in ('robust_immediate','engineering_pd') else .95,
                    bootstrap_samples=bootstrap_samples)
    for stratum in sorted({r['stratum'] for r in records}):
        indices=[i for i,r in enumerate(records) if r['stratum']==stratum]
        report['strata'][stratum]={p:{'n':len(indices),'risk':float(np.mean([entries[i]['risk'] for i in indices]))}
                                  for p,entries in aggregate.items()}
    return report


def tune_engineering(start_seed=41000,count=16,branches=2,score_samples=64):
    """Tune only the engineering controller, on declared development episodes."""
    if start_seed<41000 or start_seed+count>42000 or count<1 or branches<1:
        raise ValueError('Engineering tuning is restricted to development41000–41999.')
    scenarios=[]
    exclusions=[]
    for i in range(count):
        seed=start_seed+i
        scenario,horizon=scenario_for_stratum(seed,STRATA[i%4])
        if not scenario.ok:
            exclusions.append(seed)
            continue
        scenarios.append((seed,STRATA[i%4],horizon,SimpleNamespace(sc=scenario,A=scenario.df[NODES].values,worlds=[])))
    configurations=[]
    if not scenarios:
        raise RuntimeError('No eligible development incident available for engineering tuning.')
    for lever,kp,kd in product(LEVERS,(.4,.8,1.2),(0.,.5,1.)):
        engineering=EngineeringConfig(lever,kp,kd)
        outcomes=[]
        errors=[]
        for seed,stratum,horizon,prepared in scenarios:
            rows=[]
            for branch in range(branches):
                try:
                    rows.append(execute_feedback(prepared,seed,'engineering_pd',engineering=engineering,horizon=horizon,
                        execution_seed=seed*100003+branch*1009+701,score_samples=score_samples))
                except Exception as error:
                    errors.append({'seed':seed,'branch':branch,'error':type(error).__name__,'reason':str(error)})
            if rows:
                outcomes.append({'seed':seed,'stratum':stratum,'risk':float(np.mean([r['p_fail'] for r in rows])),
                                 'cost':float(np.mean([r['total_cost'] for r in rows]))})
        mean_risk=(sum(o['risk'] for o in outcomes)+len(exclusions))/count
        mean_cost=sum(o['cost'] for o in outcomes)/count
        configurations.append({'config':asdict(engineering),'objective':None if errors else 30*mean_risk+mean_cost,
                               'mean_risk':mean_risk,'mean_cost':mean_cost,'errors':errors,'incidents':outcomes})
    valid=[c for c in configurations if c['objective'] is not None]
    if not valid:
        raise RuntimeError('All engineering tuning configurations failed.')
    selected=min(valid,key=lambda c:(c['objective'],c['mean_risk'],c['mean_cost'],
                 c['config']['lever'],c['config']['kp'],c['config']['kd']))
    return {'mode':'development_only','start_seed':start_seed,'requested_incidents':count,'branches':branches,
            'score_samples':score_samples,'objective':'30 * incident-average whole-episode failure risk + duration-weighted cost',
            'generator_exclusions':exclusions,'selected':selected['config'],'selected_objective':selected['objective'],
            'configurations':configurations}

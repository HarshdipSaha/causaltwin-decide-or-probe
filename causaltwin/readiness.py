"""Observational model criticism and univariate support checks, not causal certification."""
import numpy as np

from .plant import IDX, NODES

ANALYSIS_VERSION = 'chronological-readiness-v1'


def audit_plan(frame, horizon=30):
    windows=min(12,max(4,len(frame)//(5*horizon)))
    end=len(frame)-windows*horizon
    reason=None
    if end < 400:
        reason='Insufficient observations for 400 training rows and four held-out windows.'
    elif (frame.iloc[:end][NODES].std() < 1e-8).any():
        reason='The training prefix contains constant sensors or controls.'
    elif 'ev_maint' in frame and frame['ev_maint'].min()==0 and frame['ev_maint'].max()==1:
        tm=int(np.flatnonzero(frame['ev_maint'].to_numpy()==1)[0])
        if tm < 200 or end-tm < 210:
            reason='Too little training data after maintenance to audit the current regime.'
        elif (frame.iloc[tm+10:end][NODES].std() < 1e-8).any():
            reason='The post-maintenance training prefix contains constant signals.'
    return {'available':reason is None,'reason':reason,'train_end':end if reason is None else len(frame),
            'starts':list(range(end,len(frame)-horizon+1,horizon)) if reason is None else [],
            'horizon':horizon}


def weighted_bands(paths, weights, lower=.05, upper=.95):
    """Pointwise weighted empirical quantiles of (world, simulation, minute) paths."""
    paths=np.asarray(paths)
    weights=np.asarray(weights,dtype=float)
    if not np.isfinite(paths).all() or not np.isfinite(weights).all() or (weights<0).any() or not np.isclose(weights.sum(),1):
        raise ValueError('Finite paths and normalized world weights are required.')
    values=paths.reshape(-1,paths.shape[-1])
    mass=np.repeat(weights/paths.shape[1],paths.shape[1])
    order=np.argsort(values,axis=0,kind='stable')
    sorted_values=np.take_along_axis(values,order,axis=0)
    cdf=np.cumsum(mass[order],axis=0)
    def quantile(q):
        ix=np.argmax(cdf>=q,axis=0)
        return sorted_values[ix,np.arange(values.shape[1])]
    return quantile(lower),quantile(upper)


def support_check(training_regime, latest, fix):
    lo,hi=training_regime[NODES].min(),training_regime[NODES].max()
    outside=[n for n in NODES if not lo[n] <= latest[n] <= hi[n]]
    command=None
    within=True
    if fix is not None:
        lv,delta,_=fix
        command=float(latest[lv]+delta)
        within=bool(lo[lv] <= command <= hi[lv])
    return {'within_observed_range':not outside and within,'context_outside_range':outside,
            'command_within_range':within,'absolute_command':command,
            'ranges':{n:[float(lo[n]),float(hi[n])] for n in NODES},
            'limitation':'Inside marginal ranges does not establish joint support, causal overlap or safety.'}


def forecast_audit(worlds, weights, A, plan, M=64):
    from .engine import TAU, rollout_world
    if not plan['available']:
        return {'available':False,'status':'UNAVAILABLE','reason':plan['reason'],'windows':0}
    observed,mean,lower,upper,persistence,rows=[],[],[],[],[],[]
    H=plan['horizon']
    for start in plan['starts']:
        paths=np.stack([rollout_world(w,A[start-TAU:start],H,M=M,seed=start)[0,:,:,IDX['rk']]
                        for w in worlds])
        low,high=weighted_bands(paths,weights)
        average=np.einsum('w,wmh->h',weights,paths)/M
        observed.extend(A[start:start+H,IDX['rk']].tolist())
        mean.extend(average.tolist()); lower.extend(low.tolist()); upper.extend(high.tolist())
        persistence.extend([float(A[start-1,IDX['rk']])]*H)
        rows.extend(range(start,start+H))
    y,p,low,high,base=map(np.asarray,(observed,mean,lower,upper,persistence))
    mae=float(np.abs(y-p).mean()); baseline_mae=float(np.abs(y-base).mean())
    coverage=float(((y>=low)&(y<=high)).mean())
    passed=coverage>=.8 and mae<=baseline_mae+1e-12
    return {'available':True,'status':'CHECKED' if passed else 'LIMITED',
            'train_rows':plan['train_end'],'windows':len(plan['starts']),'horizon':H,
            'observations':len(y),'mae':mae,'persistence_mae':baseline_mae,
            'nominal_pointwise_coverage':.9,'empirical_pointwise_coverage':coverage,
            'mean_band_width':float((high-low).mean()),
            'criteria':'Heuristic: coverage >=80% and MAE no worse than last-value persistence.',
            'limitation':'Temporally dependent observational forecasts; no calibrated hypothesis test, conformal guarantee or intervention validation.',
            'series':{'row':rows,'observed':observed,'mean':mean,'lower':lower,'upper':upper,'persistence':persistence}}


def readiness(audit,support):
    if not support['within_observed_range']:
        return {'status':'OUT_OF_SUPPORT','reason':'Current context or proposed absolute lever setting lies outside observed training ranges.'}
    if audit['status']!='CHECKED':
        return {'status':'LIMITED','reason':audit.get('reason') or 'Held-out observational forecasts did not meet the declared audit criteria.'}
    return {'status':'CHECKED','reason':'Observed forecast checks passed and no marginal range violation was found; causal validity remains unverified.'}

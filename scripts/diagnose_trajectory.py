"""Development-only confidence ablations; never relabel inspected cases as unseen."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin.confidence import (calibrated_risk,fit_calibration,inflate_worlds,update_weights)
from causaltwin.engine import apply_posterior,pfail_matrix,TAU,IDX
from causaltwin.pipeline import CANDS,prepare_cached,run_probe_on_plant,eval_fix,plant_state
from causaltwin.trajectory import TrajectoryConfig,action_forecast


def development(seed):
    prep=prepare_cached(seed)
    if prep is None: return {'seed':seed,'skipped':True}
    weights=np.array([w.weight for w in prep.worlds])
    rows=[]
    for scale in (1.,1.5,2.):
        worlds=inflate_worlds(prep.worlds,scale)
        config=TrajectoryConfig(residual_scale=scale,continuation_samples=64)
        dec,p,upper=action_forecast(worlds,weights,prep.A[-TAU:],CANDS,30,config,seed,validate=True)
        truth=eval_fix(prep.sc,prep.sc.hist,dec.fix,30,seed,K=320)
        rows.append({'scale':scale,'predicted':p,'mc_upper':upper,'true_risk':truth,
                     'fix':dec.fix,'kind':dec.kind,'absolute_error':abs(p-truth)})
    return {'seed':seed,'rows':rows,'extra_conf':prep.sc.params.extra_conf,'ambiguity':prep.sc.params.ambiguity}


def inspected_failure(seed,record):
    prep=prepare_cached(seed); prior=np.array([w.weight for w in prep.worlds])
    used=next(r for r in record['rows'] if r['policy']=='dop')['applied_probes']
    hist=plant_state(prep.sc); A=prep.A.copy(); transcript=[]
    for k,p in enumerate(used):
        path,hist,failed=run_probe_on_plant(prep.sc,hist,tuple(p),seed,k)
        transcript.append((A[-TAU:].copy(),path,p[0])); A=np.vstack([A,path])
        if failed: break
    variants=[]
    for name,temp,budget in [('legacy',1.,1e6),('joint_ar_t',1.,1e6),
                             ('joint_ar_t_tempered',.1,1e6),('joint_ar_t_bounded',.1,4.)]:
        W=prior.copy()
        for history,path,lever in transcript:
            W=(apply_posterior(prep.worlds,W,history,path,lever) if name=='legacy' else
               update_weights(prep.worlds,W,prior,history,path,{lever},temp,budget))
        dec,p,upper=action_forecast(prep.worlds,W,A[-TAU:],CANDS,30-sum(p[2] for p in used),
                                   TrajectoryConfig(),seed,validate=True)
        P=pfail_matrix(prep.worlds,A[-TAU:],[] if dec.fix is None else [dec.fix],
                       30-sum(p[2] for p in used),M=128,seed=seed)
        true=eval_fix(prep.sc,hist,dec.fix,30-sum(p[2] for p in used),seed,K=320)
        variants.append({'variant':name,'posterior_max':float(W.max()),'posterior_ess':float(1/(W@W)),
                         'predicted_conditional_risk':p,'true_conditional_risk':true,'mc_upper':upper,
                         'world_risk_envelope':[float(P[:,-1].min()),float(P[:,-1].max())],
                         'fix':dec.fix,'kind':dec.kind})
    return {'seed':seed,'scope':'inspected development case, not fresh evidence',
            'observations':'identical legacy DoP probe transcript for every posterior ablation',
            'prefix_failed':any((p[:,IDX['rk']]>6).any() for _,p,_ in transcript),
            'variants':variants}


if __name__=='__main__':
    from joblib import Parallel,delayed
    parser=argparse.ArgumentParser(); parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    out=ROOT/'results/trajectory_development.json'
    if out.exists(): raise SystemExit('Development artifact exists; use a new explicit version rather than overwrite.')
    results=Parallel(n_jobs=args.jobs)(delayed(development)(s) for s in range(12000,12024))
    summary={}
    for scale in (1.,1.5,2.):
        rows=[r for x in results for r in x.get('rows',[]) if r['scale']==scale]
        summary[str(scale)]={'n':len(rows),'mae':float(np.mean([r['absolute_error'] for r in rows])),
                             'predicted':float(np.mean([r['predicted'] for r in rows])),
                             'true_risk':float(np.mean([r['true_risk'] for r in rows]))}
    # Predetermined choice criterion: minimum development MAE; smaller scale breaks ties.
    chosen=min((1.,1.5,2.),key=lambda s:(summary[str(s)]['mae'],s))
    training=[x for x in results if x['seed']<12016 and not x.get('skipped')]
    pairs=[(x['seed'],r) for x in training for r in x['rows'] if r['scale']==chosen]
    calibration=fit_calibration([r['predicted'] for _,r in pairs],
                                [r['true_risk'] for _,r in pairs],[s for s,_ in pairs])
    validation=[r for x in results if x['seed']>=12016 for r in x.get('rows',[]) if r['scale']==chosen]
    cal_validation={'n':len(validation),'raw_mae':float(np.mean([abs(r['predicted']-r['true_risk']) for r in validation])),
                    'adjusted_mae':float(np.mean([abs(calibrated_risk(r['predicted'],calibration)-r['true_risk']) for r in validation]))}
    # Reporting calibration is frozen regardless of whether this small validation favors it.
    original=json.loads((ROOT/'results/confirmation_500-699.json').read_text())
    failures=Parallel(n_jobs=args.jobs)(delayed(inspected_failure)(s,next(x for x in original if x['seed']==s))
                                       for s in [537,545,550,614])
    report={'scope':'Development only; 500-699 already inspected and never reused as fresh evidence.',
            'seeds':list(range(12000,12024)),'selection':'lowest development MAE; smaller scale breaks ties',
            'residual_scale_summary':summary,'selected_residual_scale':chosen,
            'calibration':calibration,'calibration_validation':cal_validation,'cases':results,'inspected_failures':failures,
            'limitations':['A risk-envelope miss suggests model-family/noise error; it does not identify which mechanism is absent.',
                           'Residual scaling is a sensitivity variant, not a general parameter-uncertainty model.',
                           'Posterior ablations reuse identical actual legacy experiments, not hypothetical new outcomes.']}
    out.write_text(json.dumps(report,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['residual_scale_summary','selected_residual_scale','calibration_validation']},indent=2))

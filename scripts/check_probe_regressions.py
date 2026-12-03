"""Replay the four inspected failures as development regressions, never new evidence."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin.pipeline import prepare_cached
from causaltwin.reliability import execute_policy,public_row
from causaltwin.trajectory import TrajectoryConfig

if __name__=='__main__':
    out=ROOT/'results/trajectory_regressions.json'
    if out.exists(): raise SystemExit('Regression artifact exists; refusing to overwrite.')
    rows=[]
    old=json.loads((ROOT/'results/confirmation_500-699.json').read_text())
    for seed in [537,545,550,614]:
        prep=prepare_cached(seed)
        row=public_row(execute_policy(prep,seed,'full',TrajectoryConfig(),score_samples=512))
        legacy=next(r for r in next(x for x in old if x['seed']==seed)['rows'] if r['policy']=='dop')
        row['legacy_record']={k:legacy[k] for k in ['harm','p_fail','failed_probe','fix','probe_min','p_model_after']}
        row['scope']='Inspected development example; different policies and scoring noise; no fresh generalization claim.'
        rows.append(row)
        print(seed,row['mode'],row['p_fail'],row['failed_probe'],row['fix'],flush=True)
    out.write_text(json.dumps({'config':asdict(TrajectoryConfig()),'cases':rows,
                              'scope':'Development regression replay only; historical cases already inspected.'},indent=2),encoding='utf-8')

"""Run development, freeze sources, then execute the prospective nonlinear pilot."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin.mechanism_evaluation import CANDIDATES,evaluate,summarize
from causaltwin.reliability import STRATA

SOURCES=['causaltwin/mechanisms.py','causaltwin/nonlinear.py','causaltwin/mechanism_evaluation.py',
         'causaltwin/engine.py','causaltwin/plant.py','causaltwin/pipeline.py','causaltwin/discovery.py',
         'causaltwin/graph.py','causaltwin/reliability.py','scripts/nonlinear_study.py',
         'docs/superpowers/plans/2026-12-04-nonlinear-model-family.md']


def hashes():
    return {p:hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in SOURCES}


def write_new(path,data):
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['development','freeze','fresh'])
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    if args.jobs<1:parser.error('jobs must be positive')
    manifest_path=ROOT/'results/nonlinear_freeze.json'
    meta={'created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':hashes(),
          'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'candidate_actions':CANDIDATES,'model_samples':64,'score_samples':512,
          'fresh_seeds':[52000,52039],'strata':STRATA,
          'family_selection':'Linear, quadratic, tanh2, tanh4; chronological70/30; nonlinear requires2% MSE gain.',
          'truth_boundary':'Hidden outcomes used only by scorer, never model selection or planner.',
          'sample_size':'40-case pilot fixed by compute budget; descriptive, not powered for a small safety improvement.'}
    if args.mode=='freeze':
        write_new(manifest_path,meta);print('Frozen:',manifest_path);return
    if args.mode=='fresh':
        frozen=json.loads(manifest_path.read_text(encoding='utf-8'))
        if frozen['source_sha256']!=hashes():raise SystemExit('Sources changed after freeze.')
        start,count=52000,40
        meta['frozen_manifest']=frozen
    else:start,count=51000,12
    out=ROOT/f'results/nonlinear_{args.mode}_retained.json'
    journal=out.with_suffix('.jsonl')
    for path in (out,journal,out.with_suffix('.summary.json'),out.with_suffix('.manifest.json')):
        if path.exists():raise SystemExit(f'Refusing to overwrite {path}')
    write_new(out.with_suffix('.manifest.json'),meta)
    from joblib import Parallel,delayed,parallel_config
    results=[]
    with journal.open('x',encoding='utf-8') as f,parallel_config(backend='loky',inner_max_num_threads=1):
        jobs=Parallel(n_jobs=args.jobs,return_as='generator_unordered')(
            delayed(evaluate)(seed,STRATA[(seed-start)%4]) for seed in range(start,start+count))
        for row in jobs:
            results.append(row);f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
            print(f"{len(results)}/{count}: seed{row['seed']} excluded={row.get('excluded',False)} error={row.get('error')}",flush=True)
    results.sort(key=lambda r:r['seed']);write_new(out,results)
    summary=summarize(results);write_new(out.with_suffix('.summary.json'),summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

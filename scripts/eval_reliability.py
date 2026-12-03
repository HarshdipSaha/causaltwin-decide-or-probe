"""Freeze a prospective protocol, or run development/frozen trajectory evaluation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causaltwin.engine import CFG
from causaltwin.reliability import POLICIES, STRATA, evaluate_incident
from causaltwin.reliability_report import markdown_summary, summarize
from causaltwin.trajectory import TrajectoryConfig

SOURCE_FILES = ['causaltwin/reliability.py','causaltwin/reliability_report.py',
                'causaltwin/trajectory.py','causaltwin/confidence.py','causaltwin/engine.py',
                'causaltwin/pipeline.py','causaltwin/plant.py','causaltwin/discovery.py',
                'causaltwin/graph.py','requirements.txt','scripts/eval_reliability.py',
                'docs/trajectory-evaluation-protocol.md']


def source_digest(content):
    """Hash source after portable physical-newline normalization, without edits."""
    return hashlib.sha256(content.replace(b'\r\n', b'\n').replace(b'\r', b'\n')).hexdigest()


def hashes():
    return {name:source_digest((ROOT/name).read_bytes()) for name in SOURCE_FILES}


def verify_source_hashes(expected):
    if expected != hashes():
        raise ValueError('Frozen source differs; refusing to label this run prospective.')


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as handle:
        handle.write(value if isinstance(value,str) else json.dumps(value,indent=2,allow_nan=False)+'\n')


def metadata(config):
    return {'created_utc':datetime.now(timezone.utc).isoformat(),
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':hashes(),
            'source_hash_convention':'SHA256 after CRLF and CR physical newlines are normalized to LF; source files are not modified.',
            'raw_source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCE_FILES},
            'trajectory_config':asdict(config),'legacy_cfg':CFG,
            'policies':POLICIES,'python':sys.version,'platform':platform.platform(),
            'packages':{p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','joblib','tigramite')},
            'protocol':'docs/trajectory-evaluation-protocol.md'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('development','freeze','fresh'),default='development')
    parser.add_argument('--config',type=Path,help='JSON object of TrajectoryConfig values; frozen before fresh data.')
    parser.add_argument('--freeze-manifest',type=Path,default=ROOT/'results/trajectory_freeze.json')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--count',type=int,default=None)
    parser.add_argument('--start-seed',type=int,default=None)
    parser.add_argument('--branches',type=int,default=4)
    parser.add_argument('--score-samples',type=int,default=160)
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--bootstrap-samples',type=int,default=2000)
    args = parser.parse_args()
    config = TrajectoryConfig(**(json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}))
    count = args.count if args.count is not None else (4 if args.mode=='development' else 80)
    start_seed = args.start_seed if args.start_seed is not None else (12000 if args.mode=='development' else 30000)
    if count<1 or args.branches<1 or args.score_samples<1 or args.jobs<1:
        parser.error('Counts, branches, scoring samples and jobs must be positive.')
    if args.mode=='freeze':
        if count not in (80,160) or start_seed!=30000 or count%4:
            parser.error('Fresh cohort is fixed to 80 or 160 seeds starting at 30000.')
        # A prospective run must refer to committed, reviewable source/protocol.
        for name in SOURCE_FILES:
            subprocess.run(['git','ls-files','--error-unmatch',name],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
        subprocess.run(['git','diff','--exit-code','HEAD','--',*SOURCE_FILES],cwd=ROOT,check=True)
        manifest = metadata(config)
        manifest.update(count=count,start_seed=start_seed,branches=args.branches,
                        score_samples=args.score_samples,jobs=args.jobs,
                        bootstrap_samples=args.bootstrap_samples,
                        status='Frozen before any fresh-cohort execution; no outcomes observed.')
        write_new(args.freeze_manifest,manifest)
        print(f'Frozen {count} requested incidents in {args.freeze_manifest}')
        return
    if args.mode=='fresh':
        frozen = json.loads(args.freeze_manifest.read_text(encoding='utf-8'))
        try:
            verify_source_hashes(frozen['source_sha256'])
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if frozen['legacy_cfg'] != CFG:
            raise SystemExit('Frozen configuration differs; refusing to label this run prospective.')
        config = TrajectoryConfig(**frozen['trajectory_config'])
        count,start_seed = frozen['count'],frozen['start_seed']
        args.branches,args.score_samples,args.jobs = frozen['branches'],frozen['score_samples'],frozen['jobs']
        args.bootstrap_samples = frozen['bootstrap_samples']
        manifest = metadata(config)
        manifest.update(frozen_manifest=frozen,count=count,start_seed=start_seed,
                        branches=args.branches,score_samples=args.score_samples,jobs=args.jobs,
                        bootstrap_samples=args.bootstrap_samples,
                        status='Prospective execution started; completion recorded in summary artifact.')
    else:
        if start_seed<12000 or start_seed+count>20000:
            parser.error('Development seeds must remain in the disjoint range 12000-19999.')
        manifest = metadata(config)
        manifest.update(count=count,start_seed=start_seed,branches=args.branches,
                        score_samples=args.score_samples,jobs=args.jobs,status='DEVELOPMENT; not prospective evidence.')
    out = args.out or (ROOT/'results'/'trajectory_results.json' if args.mode=='fresh' else
                      ROOT/'results'/f'trajectory_{args.mode}_{start_seed}-{start_seed+count-1}.json')
    manifest_path = out.with_suffix('.manifest.json')
    summary_path = ROOT/'results'/'trajectory_summary.json' if args.mode=='fresh' and args.out is None else out.with_suffix('.summary.json')
    markdown_path = out.with_suffix('.md')
    journal_path = out.with_suffix('.jsonl')
    for path in (out,manifest_path,summary_path,markdown_path,journal_path):
        if path.exists():
            raise SystemExit(f'Refusing to overwrite existing evaluation artifact: {path}')
    write_new(manifest_path,manifest)
    requested = [(start_seed+i,STRATA[i%4]) for i in range(count)]
    # Persist each completed incident before summarizing; a failed process leaves
    # an auditable partial journal instead of pretending an evaluation completed.
    records = []
    if args.jobs==1:
        iterator = (evaluate_incident(seed,stratum,config,args.branches,args.score_samples)
                    for seed,stratum in requested)
    else:
        from joblib import Parallel, delayed
        iterator = Parallel(n_jobs=args.jobs,return_as='generator',verbose=5)(
            delayed(evaluate_incident)(seed,stratum,config,args.branches,args.score_samples)
            for seed,stratum in requested)
    with journal_path.open('x',encoding='utf-8',newline='\n') as journal:
        for record in iterator:
            records.append(record)
            journal.write(json.dumps(record,allow_nan=False)+'\n')
            journal.flush()
            print(f"{len(records)}/{count} seed={record['seed']} stratum={record['stratum']}",flush=True)
    write_new(out,records)
    report = summarize(records,args.bootstrap_samples)
    report.update(mode=args.mode,source=out.name,freeze_manifest=str(args.freeze_manifest) if args.mode=='fresh' else None,
                  status='complete',completed_incidents=len(records))
    write_new(summary_path,report)
    write_new(markdown_path,markdown_summary(report))
    print(json.dumps({'output':str(out),'comparisons':report['comparisons']},indent=2))


if __name__=='__main__':
    main()

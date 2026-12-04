"""Development/tuning and a source-frozen prospective act-observe-correct study."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin.engine import CFG
from causaltwin.feedback import FeedbackConfig
from causaltwin.feedback_evaluation import (EngineeringConfig,POLICIES,evaluate_incident,summarize,tune_engineering)
from causaltwin.reliability import STRATA

SOURCES=['causaltwin/feedback.py','causaltwin/feedback_evaluation.py','causaltwin/trajectory.py',
         'causaltwin/confidence.py','causaltwin/engine.py','causaltwin/plant.py','causaltwin/pipeline.py',
         'causaltwin/discovery.py','causaltwin/graph.py','causaltwin/reliability.py','causaltwin/reliability_report.py',
         'scripts/eval_feedback.py','docs/feedback-evaluation-protocol.md','requirements.txt']


def source_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n').replace(b'\r',b'\n')).hexdigest() for name in SOURCES}


def write_new(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as handle:
        handle.write(value if isinstance(value,str) else json.dumps(value,indent=2,allow_nan=False)+'\n')


def metadata(config,engineering):
    return {'created_utc':datetime.now(timezone.utc).isoformat(),
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':source_hashes(),'source_hash_convention':'SHA256 with physical CRLF/CR normalized to LF; no files modified.',
            'feedback_config':asdict(config),'engineering_config':asdict(engineering),'legacy_cfg':CFG,
            'python':sys.version,'platform':platform.platform(),
            'packages':{p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','joblib','tigramite')},
            'policies':POLICIES,'protocol':'docs/feedback-evaluation-protocol.md'}


def markdown(report):
    lines=['# '+('Frozen feedback evaluation' if report['mode']=='fresh' else 'Development feedback diagnostics'),'',
           report['denominator_note'],'','| Policy | Risk | Success | Corrections | Cost | Errors |',
           '|---|---:|---:|---:|---:|---:|']
    for policy,row in report['policies'].items():
        risk=row['operational_risk_error_as_failure']
        def number(value):return 'unavailable' if value is None else f'{value:.3f}'
        lines.append(f"| {policy} | {risk['mean']:.3f} [{risk['lo']:.3f},{risk['hi']:.3f}] | {row['success']:.3f} | {number(row['changed'])} | {number(row['total_cost'])} | {row['errors']} |")
    lines+=['',report['uncertainty_note'],'',
            'Primary risk differences are guarded minus immediate robust and guarded minus engineering PD, with 97.5% intervals each. Negative values favor guarded. Unguarded comparison is secondary.']
    for label,row in report['comparisons'].items():
        lines.append(f"- {label}: {row['mean']:.3f} [{row['lo']:.3f},{row['hi']:.3f}]; n={row['n_incidents']}.")
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('tune','development','freeze','fresh'),default='development')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--engineering-config',type=Path,help='EngineeringConfig object, or tuning artifact with selected field.')
    parser.add_argument('--freeze-manifest',type=Path,default=ROOT/'results/feedback_freeze.json')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--count',type=int)
    parser.add_argument('--start-seed',type=int)
    parser.add_argument('--branches',type=int)
    parser.add_argument('--score-samples',type=int)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--bootstrap-samples',type=int,default=2000)
    args=parser.parse_args()
    config=FeedbackConfig(**(json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}))
    if config.observe_minutes!=2:
        parser.error('This frozen study uses a fixed two-minute checkpoint.')
    engineering_data=json.loads(args.engineering_config.read_text(encoding='utf-8')) if args.engineering_config else {}
    engineering=EngineeringConfig(**engineering_data.get('selected',engineering_data))
    count=args.count if args.count is not None else (16 if args.mode=='tune' else 4 if args.mode=='development' else 40)
    start_seed=args.start_seed if args.start_seed is not None else (41000 if args.mode in ('development','tune') else 42000)
    branches=args.branches if args.branches is not None else (2 if args.mode=='tune' else 4)
    samples=args.score_samples if args.score_samples is not None else (64 if args.mode=='tune' else 160)
    if min(count,branches,samples,args.jobs,args.bootstrap_samples)<1:
        parser.error('All counts must be positive.')
    if args.mode!='fresh' and args.mode!='freeze' and (start_seed<41000 or start_seed+count>42000):
        parser.error('Development/tuning restricted to41000–41999.')
    if args.mode=='freeze':
        if count not in (40,80) or start_seed!=42000 or branches!=4:
            parser.error('Fresh cohort must be40 or80 seeds starting42000, four branches.')
        if args.engineering_config is None:
            parser.error('Freeze requires an explicit development-selected engineering configuration.')
        for name in SOURCES:
            subprocess.run(['git','ls-files','--error-unmatch',name],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
        subprocess.run(['git','diff','--exit-code','HEAD','--',*SOURCES],cwd=ROOT,check=True)
        manifest=metadata(config,engineering)
        manifest.update(count=count,start_seed=start_seed,branches=branches,score_samples=samples,jobs=args.jobs,
                        bootstrap_samples=args.bootstrap_samples,status='Frozen before fresh execution.',
                        engineering_selection_source=str(args.engineering_config),
                        engineering_selection_sha256=hashlib.sha256(args.engineering_config.read_bytes()).hexdigest())
        write_new(args.freeze_manifest,manifest)
        print(json.dumps({'freeze_manifest':str(args.freeze_manifest),'count':count,'engineering':asdict(engineering)},indent=2))
        return
    if args.mode=='fresh':
        frozen=json.loads(args.freeze_manifest.read_text(encoding='utf-8'))
        if frozen['source_sha256']!=source_hashes() or frozen['legacy_cfg']!=CFG:
            raise SystemExit('Source/config differs from prospective freeze; refusing to execute fresh cohort.')
        config=FeedbackConfig(**frozen['feedback_config']);engineering=EngineeringConfig(**frozen['engineering_config'])
        count,start_seed,branches,samples=frozen['count'],frozen['start_seed'],frozen['branches'],frozen['score_samples']
        args.jobs,args.bootstrap_samples=frozen['jobs'],frozen['bootstrap_samples']
        manifest=metadata(config,engineering)
        manifest.update(frozen_manifest=frozen,status='Execution started; completion recorded in summary.')
    else:
        manifest=metadata(config,engineering)
        manifest['status']='Development only; not prospective evidence.'
    manifest.update(count=count,start_seed=start_seed,branches=branches,score_samples=samples,jobs=args.jobs)
    out=args.out or ROOT/'results'/('feedback_results.json' if args.mode=='fresh' else
                                  'feedback_engineering_tuning.json' if args.mode=='tune' else
                                  f'feedback_execution_{start_seed}-{start_seed+count-1}.json')
    manifest_path=out.with_suffix('.manifest.json')
    summary_path=ROOT/'results/feedback_summary.json' if args.mode=='fresh' and args.out is None else out.with_suffix('.summary.json')
    journal_path=out.with_suffix('.jsonl')
    markdown_path=out.with_suffix('.md')
    for path in (out,manifest_path,summary_path,journal_path,markdown_path):
        if path.exists():raise SystemExit(f'Refusing to overwrite existing evidence artifact:{path}')
    write_new(manifest_path,manifest)
    if args.mode=='tune':
        result=tune_engineering(start_seed,count,branches,samples)
        write_new(out,result)
        print(json.dumps({'selected':result['selected'],'objective':result['selected_objective']},indent=2))
        return
    requested=[(start_seed+i,STRATA[i%4]) for i in range(count)]
    if args.jobs==1:
        iterator=(evaluate_incident(seed,stratum,config,engineering,branches,samples) for seed,stratum in requested)
    else:
        from joblib import Parallel,delayed
        iterator=Parallel(n_jobs=args.jobs,return_as='generator',verbose=5)(
            delayed(evaluate_incident)(seed,stratum,config,engineering,branches,samples) for seed,stratum in requested)
    records=[]
    with journal_path.open('x',encoding='utf-8',newline='\n') as journal:
        for record in iterator:
            records.append(record);journal.write(json.dumps(record,allow_nan=False)+'\n');journal.flush()
            print(f"{len(records)}/{count} seed={record['seed']} stratum={record['stratum']} errors={record.get('preparation_error')}",flush=True)
    write_new(out,records)
    report=summarize(records,args.bootstrap_samples)
    report.update(mode=args.mode,status='complete',source=out.name,feedback_config=asdict(config),
                  engineering_config=asdict(engineering),completed_incidents=len(records))
    write_new(summary_path,report);write_new(markdown_path,markdown(report))
    print(json.dumps({'output':str(out),'comparisons':report['comparisons']},indent=2))


if __name__=='__main__':main()

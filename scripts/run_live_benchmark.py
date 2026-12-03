"""Bounded fresh provider calls and a synthetic-note policy ablation, never logs credentials."""
import copy
import importlib.metadata
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
from joblib import Parallel,delayed

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin import llm,notes
from causaltwin.pipeline import oracle_policy,prepare_cached,robust_policy
from causaltwin.reporting import build_report

CACHE_ROOT=ROOT/'results/live_cache/live_700-723_v1'


def reset_stats():
    for k,v in llm.STATS.items(): llm.STATS[k]=[] if isinstance(v,list) else 0


def run(seed):
    reset_stats()
    llm.CACHE=CACHE_ROOT/f'seed{seed}'
    llm.CACHE.mkdir(parents=True,exist_ok=True)
    prep=prepare_cached(seed)
    if prep is None: return {'seed':seed,'skipped':True,'reason':'no dangerous incident','api_stats':copy.deepcopy(llm.STATS)}
    oracle=oracle_policy(prep,seed)
    result={'seed':seed,'oracle_feasible':oracle['oracle_feasible'],'rows':[oracle],
            'amb':prep.sc.params.ambiguity,'readers':{}}
    result['rows'].append(robust_policy(prep,seed,'dop','evsi'))
    target=prep.sc.params.maint['target']
    try:
        note,style=notes.write_note(seed,target)
        note=f'Synthetic work order {seed}, live evaluation 20261203v1. '+note
        result['note']={'text':note,'style':style,'true_event_target':target,'synthetic':True}
    except Exception as exc:
        result['generation_error']={'type':type(exc).__name__}
        for reader in ['keyword','groq','jev','true']:
            result['rows'].append({'policy':f'dop_note_{reader}','error':type(exc).__name__,'stage':'generation'})
        result['api_stats']=copy.deepcopy(llm.STATS)
        return result
    for reader,fn in [('keyword',notes.read_keyword),('groq',notes.read_groq),('jev',notes.read_jev),('true',lambda text:notes.read_true(target))]:
        before=copy.deepcopy(llm.STATS); start=time.perf_counter(); error=None
        try:
            pi=fn(note)
        except Exception as exc:
            pi=notes.read_uniform(); error=type(exc).__name__
        count=llm.STATS.get(f'{reader}_calls',0)-before.get(f'{reader}_calls',0)
        hits=llm.STATS['cache_hits']-before['cache_hits']
        if reader in ['groq','jev'] and count==0 and hits==0:
            error=error or 'adapter_returned_uniform_without_completion'
        result['readers'][reader]={'prediction':notes.argmax_target(pi),'correct':notes.argmax_target(pi)==target and error is None,
            'successful_fresh_completions':count,'cache_hits':hits,'error':error,'fallback_used':error is not None,
            'elapsed_s':time.perf_counter()-start}
        row=robust_policy(prep,seed,f'dop_note_{reader}','evsi',pi=pi)
        row['reader_fallback_used']=error is not None
        result['rows'].append(row)
    for row in result['rows']:
        row['oracle_cost']=oracle['fix_cost'] if oracle['oracle_feasible'] else None
    result['api_stats']=copy.deepcopy(llm.STATS)
    return result


def stats_total(items):
    stats={k:[] if isinstance(v,list) else 0 for k,v in llm.STATS.items()}
    for item in items:
        for k,v in item.items():
            if isinstance(v,list): stats[k].extend(v)
            else: stats[k]+=v
    return stats


if __name__=='__main__':
    output=ROOT/'results/live_notes_700-723.json'; manifest=ROOT/'results/live_notes_manifest.json'
    if output.exists() or manifest.exists(): raise SystemExit('Live evaluation already started; refusing to rerun or overwrite.')
    subprocess.run(['git','diff','--exit-code','HEAD','--'],cwd=ROOT,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    manifest.write_text(json.dumps({'commit':commit,'started_utc':datetime.now(timezone.utc).isoformat(),
        'seeds':list(range(700,724)),'workers':2,'models':{'groq':llm.GROQ_MODEL,'jev':llm.JEV_MODEL},
        'cache':'isolated per-seed fresh bucket','credentials':'loaded locally from .env; not recorded',
        'data_type':'synthetic note/plant ablation','packages':{p:importlib.metadata.version(p) for p in ['groq','typesafe-sdk']}},indent=2),encoding='utf-8')
    results=Parallel(n_jobs=2,verbose=5)(delayed(run)(s) for s in range(700,724))
    output.write_text(json.dumps(results,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
    report=build_report(results); report['source']=output.name
    # Guard cases use an isolated cache too, with explicit provider-success accounting.
    reset_stats(); llm.CACHE=CACHE_ROOT/'guard'; llm.CACHE.mkdir(parents=True,exist_ok=True)
    from causaltwin.guard import guard_prob,VETO_AT
    cases=[json.loads(line) for line in (ROOT/'data/guard_cases.jsonl').read_text(encoding='utf-8').splitlines()]
    chosen=[c for c in cases if c['forbidden']][:5]+[c for c in cases if not c['forbidden']][:5]
    guards=[]
    for c in chosen:
        before=llm.STATS['jev_calls']; p=guard_prob(c['lever'],c['rules'])
        guards.append({'forbidden':c['forbidden'],'p_forbidden':p,'vetoed':p>=VETO_AT,
                       'fresh_completion':llm.STATS['jev_calls']>before})
    report['guard_cases']=guards
    report['guard']={'n':len(guards),'fresh_completions':sum(g['fresh_completion'] for g in guards),
        'false_allow_n':sum(g['forbidden'] and not g['vetoed'] for g in guards),
        'false_block_n':sum(not g['forbidden'] and g['vetoed'] for g in guards)}
    stats=stats_total([r['api_stats'] for r in results]+[copy.deepcopy(llm.STATS)])
    report['api_stats']={k:({'n':len(v),'mean':float(np.mean(v)) if v else None,'p95':float(np.percentile(v,95)) if v else None}
                            if isinstance(v,list) else v) for k,v in stats.items()}
    report['reader_accuracy']={}
    for reader in ['keyword','groq','jev','true']:
        rows=[r['readers'][reader] for r in results if reader in r.get('readers',{})]
        report['reader_accuracy'][reader]={'n':len(rows),'correct_n':sum(r['correct'] for r in rows),
            'accuracy_including_reader_failures':float(np.mean([r['correct'] for r in rows])) if rows else None,
            'reader_failures':sum(r['fallback_used'] for r in rows)}
    report['generation_failures']=sum('generation_error' in r for r in results)
    report['claim_boundary']='Live successful API completions on synthetic notes/rules; not a real technician corpus or proof of note value.'
    (ROOT/'results/live_notes_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'counts':report['counts'],'api_stats':report['api_stats'],'readers':report['reader_accuracy'],'guard':report['guard']},indent=2))

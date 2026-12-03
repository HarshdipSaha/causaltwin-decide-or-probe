"""One-shot prospective confirmation, with a frozen manifest and paired controls."""
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin.engine import CFG,MODEL_VERSION
from causaltwin.bench import paired_ci
from causaltwin.reporting import build_report

if __name__=='__main__':
    out=ROOT/'results/confirmation_500-699.json'
    manifest=ROOT/'results/confirmation_manifest.json'
    if out.exists() or manifest.exists(): raise SystemExit('Confirmation already started; refusing to rerun or overwrite.')
    subprocess.run(['git','diff','--exit-code','HEAD','--'],cwd=ROOT,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    args=[sys.executable,'-u','-m','causaltwin.bench','--seeds','500-699','--jobs','4','--policies',
          'oracle,correlational,single_random,single_map,single_map_probes,zero_probe_robust,random_probes_robust,dop,matched_map_probes',
          '--out',str(out)]
    manifest.write_text(json.dumps({'commit':commit,'started_utc':datetime.now(timezone.utc).isoformat(),
        'cfg':CFG,'model_version':MODEL_VERSION,'command':args,'platform':platform.platform(),'python':sys.version,
        'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','tigramite','psutil']}},indent=2),encoding='utf-8')
    subprocess.run(args,cwd=ROOT,check=True)
    results=json.loads(out.read_text(encoding='utf-8'))
    report=build_report(results); report['source']=out.name
    report['primary_risk_comparisons']={f'dop - {b} [p_fail]':paired_ci(results,'dop',b,'p_fail',confidence=.975)
                                       for b in ['single_map','random_probes_robust']}
    report['primary_interval_confidence']=.975
    report['primary_family']='Two comparisons; Bonferroni-adjusted percentile intervals for nominal family-wise95%.'
    (ROOT/'results/confirmation_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'counts':report['counts'],'primary':report['primary_risk_comparisons']},indent=2))

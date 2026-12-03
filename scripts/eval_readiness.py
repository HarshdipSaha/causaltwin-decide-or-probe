"""Fixed, explicitly synthetic upload checks. No intervention outcomes or simulator calls."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin.observed import analyse_logs
from causaltwin.readiness import ANALYSIS_VERSION, audit_plan

if __name__=='__main__':
    raw=(ROOT/'data/example_cooling.csv').read_bytes()
    original=pd.read_csv(ROOT/'data/example_cooling.csv')
    cutoff=audit_plan(original)['train_end']
    shifted=original.copy()
    shifted.loc[cutoff:,'rk']+=8
    cases={'example_simulated_csv':original,'same_csv_with_8C_heldout_shift':shifted,
           'short_400_row_prefix':original.iloc[:400].copy()}
    rows=[]
    for label,frame in cases.items():
        result=analyse_logs(frame)
        rows.append({'case':label,'rows':len(frame),'training_rows':result['training_rows'],
                     'withheld_rows':result['withheld_rows'],'readiness':result['readiness'],
                     'raw_model_kind':result['raw_model_kind'],'final_kind':result['kind'],
                     'context_outside_range':result['support']['context_outside_range'],
                     'command_within_range':result['support']['command_within_range'],
                     'audit':{k:v for k,v in result['audit'].items() if k!='series'},
                     'elapsed_s':result['elapsed_s']})
        print(label,rows[-1]['readiness'],flush=True)
    evidence={'analysis_version':ANALYSIS_VERSION,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'source':'data/example_cooling.csv','source_sha256':hashlib.sha256(raw).hexdigest(),
              'data_type':'synthetic development-log checks, not new causal benchmark evidence',
              'criteria_tuned_on_results':False,'cases':rows,
              'claim_boundary':'Forecast criticism and marginal support checks cannot establish causal validity or real intervention safety.'}
    (ROOT/'results/readiness_checks.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')

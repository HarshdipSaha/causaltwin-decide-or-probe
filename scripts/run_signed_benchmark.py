"""One-shot evaluation of the documented cooling-control rule and deterministic worlds."""
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin.engine import CFG, MIN_WORLD_WEIGHT, MODEL_VERSION

if __name__ == '__main__':
    out=ROOT/'results/signed_400-499.json'
    manifest=ROOT/'results/signed_manifest.json'
    if out.exists() or manifest.exists():
        raise SystemExit('Evaluation already exists; refusing to overwrite or rerun.')
    subprocess.run(['git','diff','--exit-code','HEAD','--'],cwd=ROOT,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    args=[sys.executable,'-m','causaltwin.bench','--seeds','400-499','--jobs','6','--policies',
          'oracle,correlational,single_random,single_map,zero_probe_robust,dop,legacy_single_map,legacy_robust',
          '--out',str(out)]
    manifest.write_text(json.dumps({'commit':commit,'started_utc':datetime.now(timezone.utc).isoformat(),
        'cfg':CFG,'min_world_weight':MIN_WORLD_WEIGHT,'candidate_rule':'positive cooling effort; legacy controls bidirectional',
        'cache_version':'ordered1','model_version':MODEL_VERSION,'platform':platform.platform(),'python':sys.version,'command':args,
        'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','tigramite','scikit-learn','joblib','psutil']}},indent=2),encoding='utf-8')
    subprocess.run(args,cwd=ROOT,check=True)

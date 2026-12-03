"""Rebuild the current-version replays from the signed-control frozen evaluation."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from causaltwin.engine import MODEL_VERSION
from causaltwin.replay import build_replay, pick_examples

if __name__ == '__main__':
    results=json.loads((ROOT/'results/signed_400-499.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'results/signed_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('model_version') != MODEL_VERSION:
        raise SystemExit('Engine and evaluation versions differ; do not rebuild old results with a different method.')
    out=ROOT/'results/signed_demo'
    out.mkdir(exist_ok=True)
    index=[]
    for label,run in pick_examples(results):
        case=build_replay(label,run)
        case.update(evaluation_commit=manifest['commit'],model_version=MODEL_VERSION)
        (out/f'{run["seed"]}.json').write_text(json.dumps(case),encoding='utf-8')
        index.append({'label':label,'seed':run['seed']})
        print('Built',label,run['seed'],flush=True)
    (out/'index.json').write_text(json.dumps(index),encoding='utf-8')

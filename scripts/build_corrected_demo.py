"""Pick labelled examples after evaluation; precompute every candidate without API calls."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from causaltwin.replay import build_replay, pick_examples

if __name__ == "__main__":
    raise SystemExit("The corrected v1 demo is frozen. Rebuild it at commit 16f376a; use build_current_demo.py for v2.")
    source = ROOT / "results/corrected_300-399.json"
    results = json.loads(source.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "results/corrected_manifest.json").read_text(encoding="utf-8"))
    out = ROOT / "results/corrected_demo"
    out.mkdir(exist_ok=True)
    index = []
    for label, run in pick_examples(results):
        case = build_replay(label, run)
        case["evaluation_commit"] = manifest["commit"]
        (out / f'{run["seed"]}.json').write_text(json.dumps(case), encoding="utf-8")
        index.append({"label": label, "seed": run["seed"]})
        print("Built", label, run["seed"], flush=True)
    (out / "index.json").write_text(json.dumps(index), encoding="utf-8")

"""Run the predeclared corrected benchmark once; record provenance before computing."""
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from causaltwin.engine import CFG, MIN_WORLD_WEIGHT

if __name__ == "__main__":
    output = ROOT / "results/corrected_300-399.json"
    manifest = ROOT / "results/corrected_manifest.json"
    if output.exists() or manifest.exists():
        raise SystemExit("Corrected evaluation already exists; refusing to overwrite or rerun.")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=ROOT, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    args = [sys.executable, "-m", "causaltwin.bench", "--seeds", "300-399", "--jobs", "6",
            "--policies", "oracle,correlational,single_random,single_map,zero_probe_robust,dop",
            "--out", str(output)]
    manifest.write_text(json.dumps({"commit": commit, "started_utc": datetime.now(timezone.utc).isoformat(),
        "cfg": CFG, "min_world_weight": MIN_WORLD_WEIGHT, "platform": platform.platform(),
        "python": sys.version, "command": args, "packages": {p: importlib.metadata.version(p)
        for p in ["numpy", "scipy", "tigramite", "scikit-learn", "joblib", "psutil"]}}, indent=2), encoding="utf-8")
    subprocess.run(args, cwd=ROOT, check=True)

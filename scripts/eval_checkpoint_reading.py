"""Develop, freeze, and score the independent CartPole sensor-gap benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from causaltwin.checkpoint_reading import collect, fit_policies, learn_recovery, score

TASKS = {"stress_hold8": (True, 8), "stress_hold4": (True, 4), "default_hold8": (False, 8)}
SOURCES = ("causaltwin/checkpoint_reading.py", "scripts/eval_checkpoint_reading.py",
           "docs/checkpoint-reading-protocol.md", "requirements-external.txt")


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def trial(item):
    task, (stressed, hold), start, size, expected = item
    recovery = learn_recovery()
    train = collect(range(74000, 76048), stressed, hold, recovery)
    policies = fit_policies(train)
    fingerprint = hashlib.sha256(json.dumps(train, separators=(",", ":")).encode()).hexdigest()
    output = {"task": task, "hold": hold, "stressed": stressed, "recovery_gain": recovery.tolist(),
              "training_data_sha256": fingerprint, "training_pairs": len(train)}
    if expected is not None and output != expected:
        raise RuntimeError(f"Training data or recovery gain changed after freeze for {task}.")
    if size:
        records = collect(range(start, start + size), stressed, hold, recovery)
        output["summary"] = score(records, policies, stressed, hold, recovery)
        output["incidents"] = records
    return task, output


def write_new(path, record):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")


def main():
    import gymnasium.envs.classic_control.cartpole as upstream

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["development", "freeze", "fresh"])
    options = parser.parse_args()
    manifest_path = ROOT / "results/checkpoint_reading_freeze.json"
    suffix = "development_v2" if options.mode == "development" else options.mode
    output = ROOT / f"results/checkpoint_reading_{suffix}.json"
    target = manifest_path if options.mode == "freeze" else output
    if target.exists():
        raise SystemExit("Refusing to overwrite existing evidence.")
    signature = {
        "sources": {name: digest(ROOT / name) for name in SOURCES},
        "upstream_cartpole_sha256": digest(Path(inspect.getfile(upstream))),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("gymnasium", "numpy", "scipy", "scikit-learn")},
        "python": sys.version, "fresh_seeds": [80000, 81023],
    }
    if signature["packages"]["gymnasium"] != "1.2.3":
        raise SystemExit("Install Gymnasium 1.2.3 from requirements-external.txt.")
    frozen = None
    if options.mode == "fresh":
        frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
        if frozen["signature"] != signature:
            raise SystemExit("Sources or dependencies changed after the freeze.")
    start, size = {"freeze": (0, 0), "development": (78000, 256), "fresh": (80000, 1024)}[options.mode]
    jobs = [(name, config, start, size, frozen["training"][name] if frozen else None)
            for name, config in TASKS.items()]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        result = dict(pool.map(trial, jobs))
    utc = datetime.now(timezone.utc).isoformat()
    if options.mode == "freeze":
        write_new(manifest_path, {"utc": utc, "signature": signature, "training": result})
    else:
        write_new(output, {"utc": utc, "signature": signature, "tasks": result})
        print(json.dumps({k: v["summary"] for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    main()

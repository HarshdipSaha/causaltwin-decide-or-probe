"""Verify a saved matched CartPole intervention with the pinned simulator."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from causaltwin.checkpoint_reading import first_step, features, simulate_hold


def main():
    import gymnasium
    from gymnasium.envs.classic_control import cartpole

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Seed in the primary cohort. Defaults to its first rescue.")
    args = parser.parse_args()
    artifact = ROOT / "results/checkpoint_reading_fresh.json"
    report = json.loads(artifact.read_text(encoding="utf-8"))
    source = Path(inspect.getfile(cartpole)).read_bytes().replace(b"\r\n", b"\n")
    signature = report["signature"]
    if (gymnasium.__version__ != signature["packages"]["gymnasium"]
            or hashlib.sha256(source).hexdigest() != signature["upstream_cartpole_sha256"]):
        raise SystemExit("Simulator package or source differs from the frozen experiment.")
    task = report["tasks"]["stress_hold8"]
    if args.seed is None:
        record = next((r for r in task["incidents"] if r["blind"]["failed"] and not r["fresh"]["failed"]), None)
    else:
        record = next((r for r in task["incidents"] if r["seed"] == args.seed), None)
    if record is None:
        parser.error("No matching case in the primary cohort.")
    verified = {"seed": record["seed"], "hold_steps": task["hold"]}
    with first_step(record["seed"], task["stressed"]) as prefix:
        shared, fresh = features(prefix.initial, prefix.first, prefix.reading)
        if shared.tolist() != record["before"] or float(fresh[-1]) != record["reading"]:
            raise SystemExit("Replay did not reproduce the frozen shared prefix.")
        verified.update(opening_action=prefix.first, angular_velocity_rad_per_s=float(fresh[-1]))
        for arm in ("blind", "fresh"):
            action = record[arm]["action"]
            outcome = simulate_hold(prefix, action, task["hold"], np.array(task["recovery_gain"])).__dict__
            if any(record[arm][key] != value for key, value in outcome.items()):
                raise SystemExit(f"Replay did not reproduce the {arm} outcome.")
            verified[arm] = {"action": action, **outcome}
    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()

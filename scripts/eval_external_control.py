"""Prospective independent simulator evaluation; see external-control-protocol.md."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from causaltwin.external_control import (PROTOCOL, RESET_OPTIONS, TRAIN_EPISODES, TEST_EPISODES,
                                        POLICIES, collect_transitions, external_seeds, fit_logs,
                                        make_environment, run_episode)

FROZEN_FILES = ("causaltwin/external_control.py", "scripts/eval_external_control.py",
                "tests/test_external_control.py", "docs/external-control-protocol.md", "requirements-external.txt")


def text_hash(data):
    """Portable digest for these UTF-8 text artifacts; retain raw hashes as well."""
    return sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if result.returncode:
        raise ValueError("freeze commit/revision unavailable: " + result.stderr.strip())
    return result.stdout.strip()


def verify_freeze(root, revision):
    """Refuse test execution if implementation/protocol differs from the commit."""
    commit = git(root, "rev-parse", "--verify", revision + "^{commit}")
    for name in FROZEN_FILES:
        expected = git(root, "rev-parse", commit + ":" + name)
        actual = git(root, "hash-object", "--path=" + name, name)
        if actual != expected:
            raise ValueError("freeze mismatch: " + name)
    if git(root, "merge-base", "--is-ancestor", commit, "HEAD"):
        raise ValueError("freeze commit is not an ancestor")
    return commit


def wilson(failures, count):
    z, p = 1.959963984540054, failures / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def summarize(rows):
    metrics = ("native_cost_sum", "effort_squared_sum", "absolute_torque_sum", "decision_seconds", "wall_seconds")
    summary = {"policies": {}}
    for policy in POLICIES:
        subset = [r for r in rows if r["policy"] == policy]
        count, failures = len(subset), sum(r["failure"] for r in subset)
        summary["policies"][policy] = {
            "episodes": count, "failures": failures, "failure_rate": failures / count,
            "failure_wilson_95_ci": wilson(failures, count),
            "safety_failures": sum(r["safety_failure"] for r in subset),
            "recoveries_final_20": sum(r["recovered_final_20"] for r in subset),
            **{metric + "_mean": float(np.mean([r[metric] for r in subset])) for metric in metrics},
            "feasible_decision_fraction_mean": float(np.mean([r["feasible_decision_fraction"] for r in subset])) if policy == "learned_mpc" else None}
    learned = {r["seed"]: r for r in rows if r["policy"] == "learned_mpc"}
    for baseline in ("pd", "zero"):
        controls = {r["seed"]: r for r in rows if r["policy"] == baseline}
        if learned.keys() != controls.keys():
            raise ValueError("paired policies must have identical seeds")
        paired = {}
        for metric in (*metrics, "failure"):
            differences = np.array([float(learned[seed][metric]) - float(controls[seed][metric]) for seed in learned])
            rng = np.random.default_rng(77329)
            estimates = differences[rng.integers(0, len(differences), (4000, len(differences)))].mean(axis=1)
            paired[metric] = {"mean": float(differences.mean()), "paired_sd": float(differences.std(ddof=1)) if len(differences) > 1 else 0.,
                              "bootstrap_95_ci": [float(x) for x in np.quantile(estimates, [.025, .975])]}
        summary["paired_learned_minus_" + baseline] = paired
    return summary


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(phase, prefix, *, dev_count=16, freeze_commit=None):
    if phase not in ("dev", "test"):
        raise ValueError("phase must be dev or test")
    if phase == "test" and not freeze_commit:
        raise ValueError("fresh test requires a committed freeze revision")
    frozen = verify_freeze(ROOT, freeze_commit) if phase == "test" else None
    prefix = Path(prefix)
    paths = {suffix: prefix.parent / (prefix.name + suffix) for suffix in
             (".json", "_training.csv", "_model.json", "_episodes.csv", "_steps.csv")}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("refusing to overwrite external-control evidence")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    train_seeds = external_seeds("train", TRAIN_EPISODES)
    evaluation_seeds = external_seeds(phase, TEST_EPISODES if phase == "test" else dev_count)
    if set(train_seeds) & set(evaluation_seeds):
        raise ValueError("training/evaluation seed overlap")
    training = collect_transitions(train_seeds)
    fit_started = perf_counter()
    model = fit_logs(training)
    fit_seconds = perf_counter() - fit_started
    episodes, transitions = [], []
    for seed in evaluation_seeds:
        for policy in POLICIES:
            row, trace = run_episode(policy, seed, model=model)
            episodes.append(row)
            transitions.extend(trace)
    # Hash/source inspection is provenance-only and occurs after all decisions.
    import gymnasium
    env = make_environment()
    try:
        source_path = Path(inspect.getfile(type(env.unwrapped)))
        source_hash = sha256(source_path.read_bytes()).hexdigest()
    finally:
        env.close()
    model_artifact = {"features": ["intercept", "sin(theta)", "angular_velocity", "torque"],
                      "targets": ["wrapped angle increment", "angular velocity increment"],
                      "coefficients": model.coefficients.tolist(), "fit_rows": model.fit_rows,
                      "rejected_rows": model.rejected_rows, "residual_rmse": model.residual_rmse.tolist(),
                      "bootstrap_seed": 9027, "worlds": len(model.coefficients), "fit_seconds": fit_seconds}
    write_csv(paths["_training.csv"], training)
    write_csv(paths["_episodes.csv"], episodes)
    write_csv(paths["_steps.csv"], transitions)
    paths["_model.json"].write_text(json.dumps(model_artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    artifact_hashes = {path.name: sha256(path.read_bytes()).hexdigest() for suffix, path in paths.items() if suffix != ".json"}
    portable_hashes = {path.name: text_hash(path.read_bytes()) for suffix, path in paths.items() if suffix != ".json"}
    manifest = {
        "protocol": PROTOCOL, "phase": phase, "fresh_test_claim": phase == "test", "freeze_commit": frozen,
        "worktree_head_at_evaluation": git(ROOT, "rev-parse", "HEAD"), "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_seeds": train_seeds, "evaluation_seeds": evaluation_seeds,
        "episodes": len(episodes), "training_transitions": len(training), "evaluation_transitions": len(transitions),
        "reset_options": RESET_OPTIONS, "exclusions": [], "policies": list(POLICIES),
        "provenance": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
                       "gymnasium": gymnasium.__version__, "environment_id": "Pendulum-v1", "rendering": False,
                       "simulator_source_sha256": source_hash,
                       "official_docs": "https://gymnasium.farama.org/environments/classic_control/pendulum/",
                       "official_source": "https://github.com/Farama-Foundation/Gymnasium/blob/v1.2.3/gymnasium/envs/classic_control/pendulum.py",
                       "implementation_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FROZEN_FILES if (ROOT / name).exists()},
                       "implementation_sha256_lf": {name: text_hash((ROOT / name).read_bytes()) for name in FROZEN_FILES if (ROOT / name).exists()}},
        "summary": summarize(episodes), "artifacts_sha256": artifact_hashes, "artifacts_sha256_lf": portable_hashes,
        "wall_seconds": perf_counter() - started,
        "limitations": ["Independent adapter; no cooling-engine transfer was tested.",
                        "Near-upright reset-selected recovery only; not the default swing-up task.",
                        "Deterministic, fully observed simulator; bootstrap worlds do not cover structural misspecification.",
                        "Restricted feedback shooting; no global minimum-effort guarantee.",
                        "No human operator review or real-plant safety evidence."]}
    if phase == "test":
        verify_freeze(ROOT, freeze_commit)
    paths[".json"].write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dev-count", type=int, default=16)
    parser.add_argument("--freeze-commit", help="required for test; frozen implementation must match this commit")
    args = parser.parse_args()
    if args.phase == "test" and not args.freeze_commit:
        parser.error("--freeze-commit is required for fresh test evaluation")
    if args.dev_count < 1:
        parser.error("--dev-count must be positive")
    result = evaluate(args.phase, args.output or ROOT / "results" / ("external_control_" + args.phase),
                      dev_count=args.dev_count, freeze_commit=args.freeze_commit)
    print(json.dumps({"phase": result["phase"], "episodes": result["episodes"], "wall_seconds": result["wall_seconds"],
                      "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()

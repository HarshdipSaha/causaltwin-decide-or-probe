"""Collect the BESTEST Air pilot and run a gated prospective comparison."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin.boptest_probe import Action, Boptest, RestrictedCooling, fit_policy, pilot_gate, run_branch, same_prefix, select

DEVELOPMENT = (*range(146, 154), *range(282, 290))
HOLDOUT = (*range(167, 183), *range(298, 314))
AIRFLOW_DEV = (*range(194, 200), *range(255, 261))
AIRFLOW_HELDOUT = (*range(214, 222), *range(270, 278))
RESTRICTIONS = ("airflow", "supply")
SOURCE_FILES = ["causaltwin/boptest_probe.py", "causaltwin/boptest_fmu.py",
                "scripts/eval_boptest_probe.py", "docs/boptest-cooling-protocol.md"]


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(path, result):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


def trace_id(day):
    return f"day {day}"


def collect(client, days, run, restricted=False):
    rows = []
    for day in days:
        for restriction in RESTRICTIONS if restricted else (None,):
            try:
                record = run(RestrictedCooling(client, restriction) if restricted else client, day)
            except (OSError, TimeoutError, KeyError, ValueError, RuntimeError) as exc:
                # Preserve backend errors without leaking simulator session IDs.
                record = {"day": day, "error_type": type(exc).__name__}
            if restricted:
                record["restriction"] = restriction
            rows.append(record)
            print(f"{trace_id(day)} {restriction or ''} "
                  f"{'error: ' + record['error_type'] if 'error_type' in record else 'complete'}", flush=True)
    return rows


def dev_day(client, day, protocol=None):
    protocol = protocol or {}
    branches = [run_branch(client, day, lambda initial, checkpoint: 0, **protocol),
                run_branch(client, day, lambda initial, checkpoint: 1, **protocol)]
    if not same_prefix(branches[0]["readings"][:2], branches[1]["readings"][:2]):
        raise RuntimeError("Development branches did not share an identical prefix.")
    ref = run_branch(client, day, engineering=True, **protocol)
    if not same_prefix(ref["readings"][:1], branches[0]["readings"][:1]):
        raise RuntimeError("Engineering branch did not start from the same incident.")
    return {"day": day, "branches": branches, "engineering": ref}


def summarize_dev(rows, sensor="temperature"):
    complete = [row for row in rows if "branches" in row]
    pairs = []
    if len(complete) > 2:
        for row in complete:
            train = [other for other in complete if other["day"] != row["day"]]
            initial, checkpoint = row["branches"][0]["readings"][:2]
            pair = {}
            for key, with_reading in (("blind", False), ("reading", True)):
                action = select(fit_policy(train, with_reading, sensor), initial, checkpoint)
                pair[key] = {"action": action, **row["branches"][action]}
            row["out_of_day"] = pair
            pairs.append(pair)
    gate = pilot_gate(pairs, errors=len(rows) - len(complete))
    gate.update(completed=len(complete), attempted=len(rows),
                one_candidate_succeeds=sum(a["success"] != b["success"] for a, b in
                                           (row["branches"] for row in complete)),
                choices_changed=sum(p["blind"]["action"] != p["reading"]["action"] for p in pairs))
    return gate


def prospective_day(client, day, policies, protocol):
    reading = run_branch(client, day, lambda initial, checkpoint: select(policies["reading"], initial, checkpoint),
                         **protocol)
    blind = run_branch(client, day, lambda initial, checkpoint: select(policies["blind"], initial, checkpoint),
                       **protocol)
    immediate = run_branch(client, day, engineering=True, **protocol)
    if not same_prefix(blind["readings"][:2], reading["readings"][:2]):
        raise RuntimeError("Staged policies did not share the same prefix.")
    if not same_prefix(immediate["readings"][:1], reading["readings"][:1]):
        raise RuntimeError("Immediate policy did not share the starting incident.")
    return {"day": day, "blind": blind, "reading": reading, "engineering": immediate}


def paired_difference(rows, reference):
    import numpy as np

    # Transport failures remain in the denominator as failures for all arms.
    y = np.array([row.get("reading", {}).get("success", False) for row in rows], dtype=int)
    b = np.array([row.get(reference, {}).get("success", False) for row in rows], dtype=int)
    improved, worsened = int(((y - b) == 1).sum()), int(((b - y) == 1).sum())
    rng = np.random.default_rng(310728)
    day_clusters = {}
    for row, effect in zip(rows, y - b):
        day_clusters.setdefault(row["day"], []).append(effect)
    means = np.array([np.mean(effects) for effects in day_clusters.values()])
    distribution = means[rng.integers(0, len(means), (20_000, len(means)))].mean(1)
    interval = np.quantile(distribution, [.025, .975])
    return {"reading_success": int(y.sum()), "reference_success": int(b.sum()),
            "rescued": improved, "worsened": worsened, "risk_difference_success": float((y - b).mean()),
            "paired_95_interval": interval.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "pilot", "freeze", "fresh"))
    parser.add_argument("--url", default="http://127.0.0.1")
    parser.add_argument("--design", choices=("temperature", "airflow"), default="temperature")
    parser.add_argument("--fmu", type=Path, help="Execute the official BESTEST Air co-simulation FMU locally.")
    parser.add_argument("--fmu-sha256", help="Expected archive hash for local FMU execution.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    restricted = args.design == "airflow"
    development = AIRFLOW_DEV if restricted else DEVELOPMENT
    holdout = AIRFLOW_HELDOUT if restricted else HOLDOUT
    protocol = {"interruption": 1800, "pulse": Action(.55, 18.),
                "menu": (Action(.33, 12.5), Action(.70, 18.5))} if restricted else {}
    prefix = args.output_dir / ("boptest_airflow" if restricted else "boptest_probe")
    file_for = lambda stage: prefix.with_name(f"{prefix.name}_{stage}.json")
    target = file_for(args.mode)
    if target.exists():
        parser.error(f"{target} already exists.")
    hashes = {name: digest(ROOT / name) for name in SOURCE_FILES}
    now = datetime.now(timezone.utc).isoformat()
    if args.mode == "freeze":
        pilot = json.loads(file_for("pilot").read_text(encoding="utf-8"))
        if not pilot["gate"]["proceed"]:
            parser.error("Pilot failed the preregistered gate. Held-out days remain unevaluated.")
        if pilot["sources"] != hashes:
            parser.error("Pilot sources changed; freeze refused.")
        policies = {name: fit_policy(pilot["days"], flag, args.design)
                    for name, flag in (("blind", False), ("reading", True))}
        write(target, {"utc": now, "sources": hashes, "metadata": pilot["metadata"],
                       "pilot_sha256": digest(file_for("pilot")), "heldout_days": holdout, "policies": policies})
        return
    frozen = None
    if args.mode == "fresh":
        frozen = json.loads(file_for("freeze").read_text(encoding="utf-8"))
        if frozen["sources"] != hashes or frozen["heldout_days"] != list(holdout):
            parser.error("Frozen protocol differs from current sources.")
    client = Boptest(args.url)
    if args.fmu:
        if not args.fmu_sha256:
            parser.error("--fmu requires --fmu-sha256.")
        from causaltwin.boptest_fmu import LocalBoptest
        client = LocalBoptest(args.fmu, args.fmu_sha256)
    with client.session() as client:
        metadata = client.metadata()
        result = {"utc": now, "sources": hashes, "metadata": metadata, "design": args.design}
        if args.mode == "smoke":
            result["day"] = dev_day(RestrictedCooling(client, "airflow") if restricted else client,
                                    development[0], protocol)
        elif args.mode == "pilot":
            result["days"] = collect(client, development, lambda api, day: dev_day(api, day, protocol), restricted)
            result["gate"] = summarize_dev(result["days"], args.design)
        else:
            if metadata != frozen["metadata"]:
                parser.error("Emulator metadata differs from the freeze.")
            rows = collect(client, holdout, lambda api, day: prospective_day(api, day, frozen["policies"], protocol),
                           restricted)
            result["days"] = rows
            result["comparisons"] = {ref: paired_difference(rows, ref) for ref in ("blind", "engineering")}
            result["freeze_sha256"] = digest(file_for("freeze"))
            result["transport_errors"] = sum("error_type" in row for row in rows)
        write(target, result)
        print(json.dumps(result.get("gate", result.get("comparisons", metadata)), indent=2))


if __name__ == "__main__":
    main()

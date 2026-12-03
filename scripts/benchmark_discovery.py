"""Run the frozen, isolated-process numeric discovery scaling protocol."""
from __future__ import annotations

import os

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
for _key in THREAD_ENV:
    os.environ[_key] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SENSOR_COUNTS = (9, 25, 50, 100)
SEEDS = (11, 23, 37)
TIMEOUT_SECONDS = 180


def effective_pcmciplus_options():
    """Record untouched installed defaults alongside explicit protocol options."""
    from tigramite.pcmci import PCMCI
    options = {}
    for name, parameter in inspect.signature(PCMCI.run_pcmciplus).parameters.items():
        if name != "self":
            options[name] = parameter.default
    options.update(tau_min=0, tau_max=1, pc_alpha=.01)
    return options


def generate_var(sensor_count, seed):
    rng = np.random.default_rng(seed)
    values = np.zeros((1800, sensor_count))
    for t in range(1, len(values)):
        values[t] = .5 * values[t - 1] + .3 * np.roll(values[t - 1], 1) + rng.normal(size=sensor_count)
    names = [f"sensor_{j:03d}" for j in range(sensor_count)]
    truth = {((names[(j - 1) % sensor_count], 1), (names[j], 0)) for j in range(sensor_count)}
    return pd.DataFrame(values[300:], columns=names), truth


def _counts(truth, predicted):
    tp = len(truth & predicted)
    return {"true_positive": tp, "false_positive": len(predicted - truth),
            "false_negative": len(truth - predicted),
            "precision": tp / len(predicted) if predicted else None,
            "recall": tp / len(truth) if truth else None}


def score_edges(names, truth, directed, undirected, lag):
    cross = {edge for edge in lag if edge[0][0] != edge[1][0] and edge[0][1] == 1}
    selfs = {edge for edge in lag if edge[0][0] == edge[1][0] and edge[0][1] == 1}
    self_truth = {((name, 1), (name, 0)) for name in names}
    adjacent = set(undirected) | {frozenset(edge) for edge in directed}
    return {"cross_lag1": _counts(truth, cross), "self_lag1": _counts(self_truth, selfs),
            "contemporaneous_directed_edges": len(directed),
            "contemporaneous_undirected_adjacencies": len(undirected),
            "contemporaneous_false_adjacencies": len(adjacent)}


def _worker(sensor_count, seed):
    from causaltwin.discovery import discover_numeric
    df, truth = generate_var(sensor_count, seed)
    started = time.perf_counter()
    directed, undirected, lag = discover_numeric(df, alpha=.01, tau_max=1)
    elapsed = time.perf_counter() - started
    memory = psutil.Process().memory_info()
    peak = getattr(memory, "peak_wset", None)
    peak_method = "Windows peak working set" if peak is not None else None
    if peak is None:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak *= 1 if sys.platform == "darwin" else 1024
        peak_method = "Unix ru_maxrss"
    return {"status": "ok", "discovery_seconds": elapsed,
            "worker_peak_rss_bytes": peak, "worker_peak_method": peak_method,
            **score_edges(df.columns, truth, directed, undirected, lag)}


def run_replicate(sensor_count, seed):
    start = time.perf_counter()
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                "--worker", str(sensor_count), str(seed)],
                               cwd=ROOT, env=os.environ.copy(), text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    observer = psutil.Process(process.pid)
    peak, cpus = 0, []
    psutil.cpu_percent(interval=None)
    timed_out = False
    while process.poll() is None:
        try:
            memory = observer.memory_info()
            peak = max(peak, memory.rss, getattr(memory, "peak_wset", 0))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        cpus.append(psutil.cpu_percent(interval=None))
        if time.perf_counter() - start >= TIMEOUT_SECONDS:
            timed_out = True
            process.kill()
            break
        time.sleep(.05)
    stdout, stderr = process.communicate()
    result = {"sensor_count": sensor_count, "seed": seed,
              "worker_wall_seconds": time.perf_counter() - start,
              "sampled_peak_rss_bytes": peak,
              "host_cpu_percent_mean": float(np.mean(cpus)) if cpus else None,
              "host_cpu_percent_max": max(cpus) if cpus else None,
              "peak_rss_method": "max of sampled RSS and child OS high-water RSS",
              "exit_code": process.returncode}
    if timed_out:
        result.update(status="timeout", peak_rss_bytes=peak, peak_rss_is_lower_bound=True)
    elif process.returncode:
        result.update(status="error", error=stderr or stdout, peak_rss_bytes=peak,
                      peak_rss_is_lower_bound=True)
    else:
        try:
            result.update(json.loads(stdout))
            result["peak_rss_bytes"] = max(peak, result["worker_peak_rss_bytes"])
            result["peak_rss_is_lower_bound"] = False
        except (ValueError, KeyError):
            result.update(status="error", error=f"Invalid worker output: {stdout}\n{stderr}",
                          peak_rss_bytes=peak, peak_rss_is_lower_bound=True)
    if stderr:
        result["worker_stderr"] = stderr
    return result


def aggregate(records):
    summaries = []
    for count in SENSOR_COUNTS:
        group = [record for record in records if record["sensor_count"] == count]
        complete = [record for record in group if record["status"] == "ok"]
        summary = {"sensor_count": count, "planned_replicates": len(SEEDS),
                   "attempted_replicates": len(group), "completed_replicates": len(complete),
                   "timeouts": sum(record["status"] == "timeout" for record in group),
                   "errors": sum(record["status"] == "error" for record in group)}
        for field in ("discovery_seconds", "worker_wall_seconds", "peak_rss_bytes",
                      "contemporaneous_false_adjacencies", "cross_lag1.precision", "cross_lag1.recall",
                      "self_lag1.precision", "self_lag1.recall"):
            values = []
            for record in complete:
                value = record
                for part in field.split("."):
                    value = value[part]
                if value is not None:
                    values.append(value)
            summary[field] = ({"mean": float(np.mean(values)), "min": min(values), "max": max(values),
                               "defined_replicates": len(values)} if values else None)
        summaries.append(summary)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/discovery_scaling.json")
    parser.add_argument("--worker", nargs=2, type=int, metavar=("SENSORS", "SEED"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            print(json.dumps(_worker(*args.worker)))
        except Exception:
            traceback.print_exc()
            sys.exit(1)
        return
    protocol = ROOT / "docs/discovery-scaling-protocol.md"
    report = {
        "protocol": str(protocol.relative_to(ROOT)),
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "settings": {"sensor_counts": SENSOR_COUNTS, "seeds": SEEDS, "retained_rows": 1500,
                     "burn_in_rows": 300, "self_coefficient": .5, "ring_cross_coefficient": .3,
                     "noise": "independent standard normal", "initialization": "zeros",
                     "rng": "numpy.default_rng", "tau_min": 0, "tau_max": 1, "pc_alpha": .01,
                     "algorithm": "PCMCI+", "conditional_independence": "ParCorr analytic",
                     "run_pcmciplus_effective_options": effective_pcmciplus_options(),
                     "injected_edges": False, "thread_environment": {key: os.environ[key] for key in THREAD_ENV},
                     "replicate_wall_timeout_seconds": TIMEOUT_SECONDS, "rss_poll_interval_seconds": .05,
                     "memory_cap_bytes": None, "parallel_replicates": 1},
        "environment": {"platform": platform.platform(), "python": sys.version,
                        "logical_cpu_count": psutil.cpu_count(), "processor": platform.processor(),
                        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "tigramite", "psutil")}},
        "scheduling_note": "Sequential discovery children scheduled before parent six-worker intervention benchmark; host utilization sampled, exclusive CPU access not guaranteed.",
        "scope": "Synthetic fully observed stationary linear VAR only; no field-data accuracy or whole-application 100-sensor support claim.",
        "replicates": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report["summaries"] = aggregate(report["replicates"])
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save()
    for count in SENSOR_COUNTS:
        for seed in SEEDS:
            record = run_replicate(count, seed)
            report["replicates"].append(record)
            save()
            print(f"sensors={count} seed={seed} status={record['status']} wall={record['worker_wall_seconds']:.2f}s", flush=True)
    report["status"] = "complete"
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    save()


if __name__ == "__main__":
    main()

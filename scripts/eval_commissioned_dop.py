"""Development and source-frozen evaluation of the commissioned DoP pilot."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from joblib import Parallel, delayed, parallel_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin.commissioned_dop import RACK, Policy, choose_leaf, fit_dynamics, select_policy
from causaltwin.mechanism_evaluation import CANDIDATES, interval, plan
from causaltwin.pipeline import prepare
from causaltwin.plant import FAIL_DEV, IDX, LEVERS, NODES
from causaltwin.reliability import STRATA, scenario_for_stratum

SOURCES = ('scripts/eval_commissioned_dop.py', 'causaltwin/commissioned_dop.py',
           'causaltwin/mechanism_evaluation.py', 'causaltwin/mechanisms.py', 'causaltwin/nonlinear.py',
           'causaltwin/plant.py', 'causaltwin/reliability.py', 'causaltwin/pipeline.py',
           'causaltwin/engine.py', 'causaltwin/discovery.py', 'causaltwin/graph.py',
           'docs/commissioned-dop.md')
POLICIES = ('observational_immediate', 'commissioned_immediate', 'decide_or_probe', 'ignore_probe_observation')
SAMPLES = 512
FRESH_COUNT = 48


def collect_commissioning(scenario, seed):
    """Collect only pre-incident observations in the documented post-maintenance regime."""
    plant = deepcopy(scenario.plant)
    # Regenerate the ordinary history and restore the last *observed* regime. Any
    # evaluation-only future change happens after the commissioning sessions.
    plant.maint_scale = dict.fromkeys(plant.maint_scale, 1.)
    past, _, _ = plant.burn_and_history(rng=np.random.default_rng(seed))
    eligible = np.arange(plant.p.maint['t'] + 60, len(past))
    eligible = eligible[past[eligible, RACK] < 2.]
    if not len(eligible):
        raise ValueError('No commissioning start below the declared temperature limit.')
    rng = np.random.default_rng(seed + 710_781)
    panels, masks = [], []
    for lever in (None, *LEVERS):
        count = 64
        starts = rng.choice(eligible, count)
        history = past[starts[:, None] - np.arange(5, -1, -1)]
        forced = None if lever is None else {lever: rng.uniform(0, 6.6, count)}
        readings = [history[:, -1, :len(NODES)]]
        for _ in range(18):
            next_row = plant.step(history, rng, forced=forced)
            readings.append(next_row[:, :len(NODES)])
            history = np.concatenate((history[:, 1:], next_row[:, None]), axis=1)
        panel = np.stack(readings, axis=1)
        mask = np.zeros_like(panel, dtype=bool)
        if lever is not None:
            mask[:, 1:, IDX[lever]] = True
        panels.append(panel)
        masks.append(mask)
    return np.concatenate(panels), np.concatenate(masks)


def action_grid(initial):
    commands = np.full((len(CANDIDATES) + 1, len(LEVERS)), np.nan)
    costs = np.zeros(len(commands))
    for i, (lever, delta, cost) in enumerate(CANDIDATES, start=1):
        commands[i, LEVERS.index(lever)] = initial[IDX[lever]] + delta
        costs[i] = cost
    return commands, costs


def execute(scenario, commands, costs, policy, horizon, seed):
    """Execute the observed branch and include every prefix breach."""
    rng = np.random.default_rng(seed)
    plant = scenario.plant
    history = np.repeat(scenario.hist, SAMPLES, axis=0)

    def step_many(current, actions, minutes):
        failed = np.zeros(len(current), dtype=bool)
        for _ in range(minutes):
            next_state = np.empty_like(current[:, -1])
            # Same action groups consume fixed step seeds. Identical policies and
            # common prefixes replay exactly. Distinct commands need not share shocks.
            step_seed = int(rng.integers(2**63))
            for action in np.unique(actions):
                subset = actions == action
                values = commands[action]
                forced = {lever: values[i] for i, lever in enumerate(LEVERS) if np.isfinite(values[i])}
                next_state[subset] = plant.step(current[subset],
                    np.random.default_rng(np.random.SeedSequence([step_seed, int(action)])), forced=forced)
            failed |= next_state[:, RACK] > FAIL_DEV
            current = np.concatenate((current[:, 1:], next_state[:, None]), axis=1)
        return current, failed

    actions = np.full(SAMPLES, policy.first, dtype=int)
    if policy.minutes:
        history, prefix = step_many(history, actions, policy.minutes)
        actions = choose_leaf(history[:, -1, RACK], policy.threshold, policy.cool, policy.warm)
    else:
        prefix = np.zeros(SAMPLES, dtype=bool)
    _, remainder = step_many(history, actions, horizon - policy.minutes)
    effort = (policy.minutes * costs[policy.first] + (horizon - policy.minutes) * costs[actions]) / horizon
    return {'risk': float((prefix | remainder).mean()), 'prefix_failure': float(prefix.mean()),
            'cost': float(effort.mean()), 'action_coverage': float(((actions > 0) | (policy.first > 0)).mean()),
            'warm_fraction': float((actions == policy.warm).mean()) if policy.cool != policy.warm else None}


def evaluate(seed, stratum):
    record = {'seed': seed, 'stratum': stratum}
    try:
        scenario, horizon = scenario_for_stratum(seed, stratum)
        if not scenario.ok:
            return dict(record, excluded=True, reason='Dangerous-incident eligibility rule failed.')
        prepared = prepare(scenario, seed)
        initial = prepared.A[-1]
        commands, costs = action_grid(initial)
        panel, mask = collect_commissioning(scenario, seed)
        model = fit_dynamics(panel, mask)
        policies = select_policy(model, initial, commands, costs,
                                 (2, 4, 8, 10, 14, 16), horizon, seed + 813)

        rows = np.arange(prepared.t_maint + 60, len(prepared.A))
        observational = plan(prepared.worlds, prepared.A, prepared.dep, rows, horizon, ('linear',), seed)
        old_action = CANDIDATES.index(tuple(observational['fix'])) + 1 if observational['fix'] else 0
        policies['observational_immediate'] = (Policy(old_action, old_action, old_action, 0., 0),
                                               observational['model_risk'])
        score_seed = seed + 1_081_199
        native = execute(scenario, commands, costs, Policy(0, 0, 0, 0., 0), horizon, score_seed)['risk']
        # Evaluate recoverability using a second stream, never supplied to the planner.
        oracle_risk = min(execute(scenario, commands, costs, Policy(i, i, i, 0., 0),
                                 horizon, score_seed + 910_003)['risk']
                          for i in range(len(commands)))
        outputs = {}
        for name in POLICIES:
            choice, estimate = policies[name]
            scored = execute(scenario, commands, costs, choice, horizon, score_seed)
            scored.update(model_risk=estimate, absolute_risk_error=abs(estimate-scored['risk']),
                          success=scored['risk'] <= .15, harm=scored['risk'] > native + .05,
                          missed_recoverable=oracle_risk <= .15 and scored['risk'] > .15,
                          policy=choice.__dict__, adaptive=choice.cool != choice.warm)
            outputs[name] = scored
        serialized_commands = [{lever: float(command[i]) for i, lever in enumerate(LEVERS)
                                if np.isfinite(command[i])} for command in commands]
        return dict(record, horizon=horizon, no_change_risk=native, best_fixed_grid_risk=oracle_risk,
                    commands=serialized_commands, policies=outputs)
    except Exception as exc:
        return dict(record, error=f'{type(exc).__name__}: {exc}')


def summarize(rows):
    eligible = [row for row in rows if 'policies' in row]
    metrics = ('risk', 'cost', 'absolute_risk_error', 'success', 'harm', 'action_coverage',
               'prefix_failure', 'missed_recoverable')
    result = {'attempted': len(rows), 'eligible': len(eligible),
              'excluded': sum(bool(row.get('excluded')) for row in rows),
              'errors': sum('error' in row for row in rows), 'policies': {}, 'comparisons': {}}
    for name in POLICIES:
        outcomes = [row['policies'][name] for row in eligible]
        result['policies'][name] = dict(
            {metric: interval([item[metric] for item in outcomes]) for metric in metrics},
            staged=sum(item['policy']['minutes'] > 0 for item in outcomes),
            adaptive=sum(item['adaptive'] for item in outcomes),
            all_attempted_risk=interval([row['policies'][name]['risk'] if 'policies' in row else 1. for row in rows]),
        )
    for lhs, rhs in (('commissioned_immediate', 'observational_immediate'),
                     ('decide_or_probe', 'commissioned_immediate'),
                     ('decide_or_probe', 'ignore_probe_observation')):
        result['comparisons'][f'{lhs}_minus_{rhs}'] = {
            metric: interval([row['policies'][lhs][metric]-row['policies'][rhs][metric] for row in eligible])
            for metric in metrics}
    result['strata'] = {key: {'eligible': sum(row['stratum'] == key for row in eligible),
        'commissioned_minus_observational_risk': interval([
            row['policies']['commissioned_immediate']['risk'] - row['policies']['observational_immediate']['risk']
            for row in eligible if row['stratum'] == key])} for key in STRATA}
    return result


def write(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('development', 'freeze', 'fresh'))
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    manifest = ROOT / 'results/commissioned_dop_freeze.json'
    source = {name: hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
              for name in SOURCES}
    if args.mode == 'freeze':
        write(manifest, {'sha256': source, 'seeds': [62000, 62000 + FRESH_COUNT - 1],
                         'samples_per_policy': SAMPLES, 'strata': STRATA, 'candidate_grid': CANDIDATES,
                         'python': sys.version, 'numpy': np.__version__,
                         'samples_per_policy': SAMPLES, 'strata': STRATA,
                         'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                         'utc': datetime.now(timezone.utc).isoformat()})
        return
    if args.mode == 'fresh' and json.loads(manifest.read_text(encoding='utf-8'))['sha256'] != source:
        raise SystemExit('Prospective study sources changed after freeze.')
    start, count = (61000, 12) if args.mode == 'development' else (62000, FRESH_COUNT)
    suffix = 'development_v2' if args.mode == 'development' else 'fresh'
    out = ROOT / f'results/commissioned_dop_{suffix}.json'
    journal = out.with_suffix('.jsonl')
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    rows = []
    with journal.open('x', encoding='utf-8') as handle, parallel_config(backend='loky', inner_max_num_threads=1):
        completed = Parallel(n_jobs=args.jobs, return_as='generator_unordered')(
            delayed(evaluate)(start + i, STRATA[i % len(STRATA)]) for i in range(count))
        for row in completed:
            rows.append(row)
            handle.write(json.dumps(row, allow_nan=False) + '\n')
            handle.flush()
            print(f'{len(rows)}/{count}: seed {row["seed"]} {row.get("error", row.get("reason", ""))}', flush=True)
    rows.sort(key=lambda row: row['seed'])
    write(out, {'sha256': source, 'summary': summarize(rows), 'incidents': rows})


if __name__ == '__main__':
    main()

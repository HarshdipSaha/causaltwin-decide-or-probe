"""Two-stage Decide-or-Probe using observed commissioning runs."""
from dataclasses import dataclass

import numpy as np

from .plant import FAIL_DEV, IDX, LEVERS, NODES, SENSOR, UMAX

ACTUATORS = [IDX[name] for name in LEVERS]
RACK = IDX['rk']
PULSE_MINUTES = 4
FAILURE_COST = 30.0

# Lag-one equipment wiring. The fan readout does not drive the plant.
PARENTS = {
    'load': ['load'],
    'rk': ['rk', 'load', *SENSOR.values()],
    'fn': ['fn', 'rk', 'u_air'],
    **{lever: [lever, sensor, 'load'] for lever, sensor in SENSOR.items()},
    **{sensor: [sensor, lever, 'load'] for lever, sensor in SENSOR.items()},
}


def _features(rows, columns, hinge):
    values = rows[..., columns]
    if hinge is None:
        return values
    u = rows[..., hinge]
    return np.concatenate((values, np.maximum(u - 2, 0)[..., None],
                           np.minimum(u + 2, 0)[..., None]), axis=-1)


@dataclass(frozen=True)
class Dynamics:
    equations: tuple
    residuals: np.ndarray

    def rollout(self, last, commands, noise):
        """Simulate fixed absolute commands with shared noise across model choices."""
        last, commands, noise = (np.asarray(value, dtype=float) for value in (last, commands, noise))
        if (last.ndim != 2 or last.shape[1] != len(NODES) or not len(last)
                or commands.ndim != 2 or commands.shape[1] != len(LEVERS) or not len(commands)
                or noise.ndim != 3 or noise.shape[1:] != last.shape or not len(noise)
                or not np.isfinite(last).all() or not np.isfinite(noise).all()
                or np.isinf(commands).any()):
            raise ValueError('Expected finite state and noise, and one command or NaN per actuator.')
        current = np.broadcast_to(last, (len(commands), *last.shape))
        paths = np.empty((len(commands), len(last), len(noise), len(NODES)))
        for minute, residual in enumerate(noise):
            next_row = np.empty_like(current)
            for index, (columns, hinge, intercept, slopes) in enumerate(self.equations):
                basis = _features(current, columns, hinge)
                next_row[..., index] = intercept + basis @ slopes + residual[:, index]
            natural = np.clip(next_row[..., ACTUATORS], -UMAX, UMAX)
            next_row[..., ACTUATORS] = np.where(np.isnan(commands[:, None, :]), natural, commands[:, None, :])
            paths[:, :, minute] = current = next_row
        if not np.isfinite(paths).all():
            raise ValueError('Commissioned rollout is unstable.')
        return paths, current


def fit_dynamics(panels, forced):
    """Fit from episode rows and an explicit mask of externally commanded targets."""
    panels = np.asarray(panels, dtype=float)
    forced = np.asarray(forced)
    if (panels.ndim != 3 or panels.shape != forced.shape or forced.dtype != bool
            or panels.shape[-1] != len(NODES) or panels.shape[1] < 2
            or not np.isfinite(panels).all() or forced[..., [i for i in range(len(NODES)) if i not in ACTUATORS]].any()):
        raise ValueError('Expected finite episode panels and a matching actuator command mask.')
    previous = panels[:, :-1].reshape(-1, len(NODES))
    targets = panels[:, 1:].reshape(-1, len(NODES))
    mask = forced[:, 1:].reshape(-1, len(NODES))
    residuals = np.zeros_like(targets)
    equations = []
    for index, node in enumerate(NODES):
        columns = [IDX[parent] for parent in PARENTS[node]]
        hinge = next((IDX[lever] for lever, sensor in SENSOR.items() if sensor == node), None)
        available = ~mask[:, index]
        if available.sum() < 40:
            raise ValueError(f'At least 40 natural transitions are required for {node}.')
        features = _features(previous[available], columns, hinge)
        target = targets[available, index]
        center = features.mean(0)
        scale = np.maximum(features.std(0), .05)
        normalized = (features - center) / scale
        ridge = .001 * len(target) * np.eye(len(columns) + (2 if hinge is not None else 0))
        slopes = np.linalg.solve(normalized.T @ normalized + ridge,
                                 normalized.T @ (target - target.mean())) / scale
        intercept = float(target.mean() - center @ slopes)
        residuals[available, index] = target - intercept - features @ slopes
        equations.append((columns, hinge, intercept, slopes))
    # Only complete natural residual rows are valid for joint resampling.
    residuals = residuals[~mask.any(axis=1)]
    if len(residuals) < 40:
        raise ValueError('At least 40 jointly natural transitions are required for noise estimation.')
    return Dynamics(tuple(equations), residuals)


def sample_losses(paths, failed_prefix=None):
    failures = (paths[..., RACK] > FAIL_DEV).any(axis=-1)
    return failures if failed_prefix is None else failures | failed_prefix


def choose_leaf(temperature, threshold, cool, warm):
    return np.where(np.asarray(temperature) <= threshold, cool, warm)


@dataclass(frozen=True)
class Policy:
    first: int
    cool: int
    warm: int
    threshold: float
    minutes: int

    def continuation(self, temperature):
        return int(choose_leaf(temperature, self.threshold, self.cool, self.warm))


def _noise(model, horizon, samples, seed):
    rng = np.random.default_rng(seed)
    return model.residuals[rng.integers(len(model.residuals), size=(horizon, samples))]


def _paired(model, initial, commands, noise, first=None):
    starts = np.broadcast_to(initial, (noise.shape[1], len(NODES)))
    if first is None:
        paths, _ = model.rollout(starts, commands, noise)
        return sample_losses(paths), None
    prefix, state = model.rollout(starts, commands[[first]], noise[:PULSE_MINUTES])
    remainder, _ = model.rollout(state[0], commands, noise[PULSE_MINUTES:])
    return sample_losses(remainder, sample_losses(prefix)[0]), state[0, :, RACK]


def _outcomes(policy, failures, temperatures, costs, horizon):
    if not policy.minutes:
        risk = failures[policy.first]
        effort = np.full(len(risk), costs[policy.first])
    else:
        indices = choose_leaf(temperatures, policy.threshold, policy.cool, policy.warm)
        risk = failures[indices, np.arange(len(indices))]
        fraction = policy.minutes / horizon
        effort = fraction * costs[policy.first] + (1 - fraction) * costs[indices]
    return FAILURE_COST * risk + effort, risk, effort


def select_policy(model, initial, commands, costs, pulse_indices, horizon, seed):
    """Fit rules, rank on a separate draw, and check the selected rule once."""
    costs = np.asarray(costs, dtype=float)
    training = _noise(model, horizon, 256, seed)
    ranking = _noise(model, horizon, 384, seed + 1)
    validation = _noise(model, horizon, 1024, seed + 2)
    immediate, _ = _paired(model, initial, commands, training)
    incumbent = int(np.argmin(FAILURE_COST * immediate.mean(1) + costs))
    fixed = Policy(incumbent, incumbent, incumbent, 0., 0)
    ranked = []
    incumbent_rank, _ = _paired(model, initial, commands, ranking)
    reference_score = _outcomes(fixed, incumbent_rank, None, costs, horizon)[0].mean()
    if horizon > PULSE_MINUTES:
        for first in pulse_indices:
            failures, readings = _paired(model, initial, commands, training, first)
            continuation_costs = (1 - PULSE_MINUTES / horizon) * costs
            loss = FAILURE_COST * failures + continuation_costs[:, None]
            best_fixed = int(np.argmin(loss.mean(1)))
            threshold = float(np.median(readings))
            cooler = readings <= threshold
            rules = [Policy(first, best_fixed, best_fixed, threshold, PULSE_MINUTES)]
            if min(cooler.sum(), (~cooler).sum()) >= 32:
                cool = int(np.argmin(loss[:, cooler].mean(1)))
                warm = int(np.argmin(loss[:, ~cooler].mean(1)))
                if cool != warm:
                    rules.append(Policy(first, cool, warm, threshold, PULSE_MINUTES))
            ranked_failures, ranked_readings = _paired(model, initial, commands, ranking, first)
            for rule in rules:
                score = _outcomes(rule, ranked_failures, ranked_readings, costs, horizon)[0].mean()
                ranked.append((score, rule, rules[0]))
    eval_failure, _ = _paired(model, initial, commands, validation)
    baseline_loss, baseline_risk, _ = _outcomes(fixed, eval_failure, None, costs, horizon)
    selected = ignored = fixed
    selected_risk = ignored_risk = float(baseline_risk.mean())
    if ranked:
        score, proposed, same_prefix = min(ranked, key=lambda entry: entry[0])
        if score < reference_score:
            failure, observations = _paired(model, initial, commands, validation, proposed.first)
            loss, risk, _ = _outcomes(proposed, failure, observations, costs, horizon)
            difference = loss - baseline_loss
            # A model-only margin checked on independent innovations.
            upper = difference.mean() + 1.96 * difference.std(ddof=1) / np.sqrt(len(difference))
            if upper < 0 and risk.mean() <= baseline_risk.mean():
                selected, ignored = proposed, same_prefix
                selected_risk = float(risk.mean())
                ignored_risk = float(_outcomes(ignored, failure, observations, costs, horizon)[1].mean())
    return {
        'commissioned_immediate': (fixed, float(baseline_risk.mean())),
        'decide_or_probe': (selected, selected_risk),
        'ignore_probe_observation': (ignored, ignored_risk),
    }

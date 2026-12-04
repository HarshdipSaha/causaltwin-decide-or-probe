"""Matched sensor ablation on the upstream Gymnasium CartPole simulator."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.stats import binomtest

HORIZON = 60
STRESS_BOUNDS = np.array([.35, .35, .09, 1.4])


@dataclass
class Prefix:
    env: object
    initial: np.ndarray
    reading: np.ndarray
    first: int
    failed: bool


@dataclass(frozen=True)
class Outcome:
    failed: bool
    steps: int
    peak_angle: float


@contextmanager
def first_step(seed, stressed, first=None, initial_state=None):
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    try:
        rng = np.random.default_rng(seed + 715_019)
        initial, _ = env.reset(seed=seed)
        if stressed or initial_state is not None:
            state = (rng.uniform(-STRESS_BOUNDS, STRESS_BOUNDS) if initial_state is None
                     else np.asarray(initial_state, dtype=float))
            env.unwrapped.state = state.copy()
            initial = state.astype(np.float32)
        action = int(rng.integers(2)) if first is None else first
        obs, _, failed, truncated, _ = env.step(action)
        if truncated:
            raise RuntimeError("Unexpected truncation during the shared prefix.")
        yield Prefix(env, initial.copy(), obs.copy(), action, bool(failed))
    finally:
        env.close()


def features(initial, first, reading):
    """Do not pass the post-push angle or the initial rate to either policy."""
    common = np.array([*initial[:3], first], dtype=float)
    return common, np.append(common, float(reading[3]))


def simulate_hold(prefix, action, hold, recovery):
    peak = max(abs(float(prefix.initial[2])), abs(float(prefix.reading[2])))
    if prefix.failed:
        return Outcome(True, 1, peak)
    env = deepcopy(prefix.env)
    try:
        state = prefix.reading
        for step in range(2, HORIZON + 1):
            command = action if step <= hold + 1 else int(-recovery @ state >= 0)
            state, _, failed, truncated, _ = env.step(command)
            peak = max(peak, abs(float(state[2])))
            if failed or truncated:
                if truncated and not failed:
                    raise RuntimeError("Upstream time limit preceded the benchmark horizon.")
                return Outcome(True, step, peak)
        return Outcome(False, HORIZON, peak)
    finally:
        env.close()


def learn_recovery():
    """Identify local dynamics from public observations and randomized commands."""
    rows, targets = [], []
    for seed in range(73100, 73484):
        with first_step(seed, stressed=False) as prefix:
            state = prefix.reading
            rng = np.random.default_rng(seed + 316_199)
            for _ in range(24):
                command = int(rng.integers(2))
                after, _, failed, truncated, _ = prefix.env.step(command)
                rows.append([*state, 2 * command - 1])
                targets.append(after)
                state = after
                if failed or truncated:
                    break
    coefficients = np.linalg.lstsq(rows, targets, rcond=None)[0].T
    A, B = coefficients[:, :4], coefficients[:, 4:]
    R = np.array([[.15]])
    P = solve_discrete_are(A, B, np.diag([1., .15, 18., 1.]), R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)[0]


def collect(seeds, stressed, hold, recovery):
    records = []
    for seed in seeds:
        with first_step(seed, stressed) as prefix:
            blind, fresh = features(prefix.initial, prefix.first, prefix.reading)
            outcomes = [simulate_hold(prefix, direction, hold, recovery) for direction in (0, 1)]
            records.append({
                "seed": seed, "before": blind.tolist(), "reading": float(fresh[-1]),
                "stale_rate": float(prefix.initial[3]),
                "prefix_failed": prefix.failed, "alternatives": [o.__dict__ for o in outcomes],
            })
    return records


def design_matrix(records, rate_column=None):
    before = np.asarray([row["before"] for row in records])
    if rate_column is None:
        return before
    return np.column_stack((before, [row[rate_column] for row in records]))


def fit_policies(records):
    from sklearn.ensemble import ExtraTreesRegressor

    labels = [[int(o["failed"]) for o in row["alternatives"]] for row in records]
    policies = []
    for column in (None, "reading", "stale_rate"):
        model = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=18, random_state=8156, n_jobs=1)
        model.fit(design_matrix(records, column), labels)
        policies.append(model)
    return policies


def choose(model, observations):
    """Minimize fitted failure risk with a reflection-symmetric tie rule."""
    risks = model.predict(observations)
    return np.where(risks[:, 0] == risks[:, 1], observations[:, 3],
                    np.argmin(risks, axis=1)).astype(int), risks


def compare(blind, fresh):
    blind = np.asarray(blind, dtype=bool)
    fresh = np.asarray(fresh, dtype=bool)
    if blind.ndim != 1 or blind.shape != fresh.shape or not len(blind):
        raise ValueError("Compare two nonempty matched outcome vectors.")
    n = len(blind)
    helped, harmed = int((blind & ~fresh).sum()), int((~blind & fresh).sum())
    probabilities = np.array([helped, n - helped - harmed, harmed]) / n
    bootstrap = np.random.default_rng(513).multinomial(n, probabilities, 20_000)
    ci = np.quantile((bootstrap[:, 2] - bootstrap[:, 0]) / n, [.025, .975])
    return {"pairs": n, "blind_failures": int(blind.sum()), "fresh_failures": int(fresh.sum()),
            "helped": helped, "harmed": harmed, "risk_difference": (harmed - helped) / n,
            "paired_95_ci": ci.tolist(), "exact_mcnemar_p": float(binomtest(helped, helped + harmed).pvalue)
            if helped + harmed else 1.}


def marginal_risk(before, stressed, hold, recovery):
    """Integrate over the rate prior with the simulator and shared inputs only."""
    bound = STRESS_BOUNDS[3] if stressed else .05
    grid = (np.arange(25) + .5) / 25 * (2 * bound) - bound
    failures = np.zeros(2)
    for rate in grid:
        with first_step(0, False, first=int(before[3]), initial_state=[*before[:3], rate]) as prefix:
            failures += [simulate_hold(prefix, action, hold, recovery).failed for action in (0, 1)]
    return failures / len(grid)


def score(records, policies, stressed, hold, recovery):
    blind_X = design_matrix(records)
    fresh_X = design_matrix(records, "reading")
    stale_X = design_matrix(records, "stale_rate")
    shuffled = fresh_X.copy()
    rng = np.random.default_rng(3951)
    for first in (0, 1):
        group = fresh_X[:, 3] == first
        shuffled[group, 4] = rng.permutation(shuffled[group, 4])
    labels = np.asarray([[o["failed"] for o in row["alternatives"]] for row in records])
    prior_risks = np.stack([marginal_risk(before, stressed, hold, recovery) for before in blind_X])
    prior_actions = np.where(prior_risks[:, 0] == prior_risks[:, 1], blind_X[:, 3],
                             prior_risks.argmin(1)).astype(int)
    arms = {"blind": choose(policies[0], blind_X), "fresh": choose(policies[1], fresh_X),
            "stale": choose(policies[2], stale_X), "prior_blind": (prior_actions, prior_risks),
            "shuffled_reading": choose(policies[1], shuffled)}
    values = {}
    for name, (actions, risks) in arms.items():
        selected = labels[np.arange(len(records)), actions]
        values[name] = selected
        for i, row in enumerate(records):
            row[name] = {"action": int(actions[i]), "predicted_risk": risks[i].tolist(),
                         **row["alternatives"][actions[i]]}
    pairs = compare(values["blind"], values["fresh"])
    return {
        **pairs, "prefix_failures": sum(row["prefix_failed"] for row in records),
        "switched_actions": int((arms["blind"][0] != arms["fresh"][0]).sum()),
        "fixed_left_failures": int(labels[:, 0].sum()), "fixed_right_failures": int(labels[:, 1].sum()),
        "best_action_per_episode_failures": int(labels.all(axis=1).sum()),
        "shuffled_reading_failures": int(values["shuffled_reading"].sum()),
        "fresh_vs_prior_blind": compare(values["prior_blind"], values["fresh"]),
        "fresh_vs_stale": compare(values["stale"], values["fresh"]),
        "shuffled_vs_blind": compare(values["blind"], values["shuffled_reading"]),
    }

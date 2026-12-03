"""Independent, observation-only learned adapter for Gymnasium Pendulum-v1.

This module does not call the cooling engine and is not a domain-transfer claim.
Only collectors/evaluators own an environment. Predictors consume transition logs.
"""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np


PROTOCOL = "external-pendulum-recovery-v1"
RESET_OPTIONS = {"x_init": .35, "y_init": .5}
SAFETY_ANGLE = .75
RECOVERY_ANGLE = .12
RECOVERY_VELOCITY = .35
EPISODE_STEPS = 100
TRAIN_EPISODES = 32
TRAIN_STEPS = 100
TEST_EPISODES = 80
POLICIES = ("learned_mpc", "pd", "zero")


def external_seeds(namespace, count):
    """Namespaced streams, independent of the cooling benchmark's integer seeds."""
    if namespace not in {"train", "dev", "test", "unit_train", "unit_eval"}:
        raise ValueError("unknown external seed namespace")
    namespace_id = int.from_bytes(sha256((PROTOCOL + ":" + namespace).encode()).digest()[:8], "little")
    return [int(x) for x in np.random.SeedSequence([20261203, namespace_id]).generate_state(count)]


def angle(observation):
    return np.arctan2(np.asarray(observation)[..., 1], np.asarray(observation)[..., 0])


def wrap(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


def features(theta, velocity, torque):
    theta, velocity, torque = np.broadcast_arrays(theta, velocity, torque)
    return np.stack([np.ones_like(theta), np.sin(theta), velocity, torque], axis=-1)


@dataclass(frozen=True)
class LearnedDynamics:
    coefficients: np.ndarray
    fit_rows: int
    rejected_rows: int
    residual_rmse: np.ndarray

    @classmethod
    def fit(cls, observations, torques, following, *, worlds=5, seed=9027):
        """Fit angle/velocity increments; no env, source equations or parameters.

        Public observation support is used to omit velocity-saturated transitions;
        this declares the model's limitation instead of fitting the clipping kink.
        """
        observations, following = np.asarray(observations), np.asarray(following)
        torques = np.asarray(torques)
        if observations.ndim != 2 or observations.shape[1] != 3 or following.shape != observations.shape:
            raise ValueError("observations must be paired (n, 3) arrays")
        if torques.shape != (len(observations),) or worlds < 1:
            raise ValueError("one torque per transition and at least one world required")
        keep = (np.abs(observations[:, 2]) < 7) & (np.abs(following[:, 2]) < 7.5)
        x = features(angle(observations), observations[:, 2], torques)[keep]
        y = np.column_stack([wrap(angle(following) - angle(observations)), following[:, 2] - observations[:, 2]])[keep]
        if len(x) < 30 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.linalg.matrix_rank(x) < 4:
            raise ValueError("insufficient excitation or rank-deficient transition logs")
        rng = np.random.default_rng(seed)
        coefficients = [np.linalg.lstsq(x, y, rcond=None)[0]]
        for _ in range(worlds - 1):
            indices = rng.integers(0, len(x), len(x))
            coefficients.append(np.linalg.lstsq(x[indices], y[indices], rcond=None)[0])
        residual = y - x @ coefficients[0]
        return cls(np.asarray(coefficients), len(x), int((~keep).sum()), np.sqrt(np.mean(residual ** 2, axis=0)))

    def predict(self, theta, velocity, torque):
        """Predict every fitted world on the same batch of observed input states."""
        x = features(theta, velocity, torque)
        delta = np.einsum("...f,wfo->w...o", x, self.coefficients)
        return np.stack([wrap(np.asarray(theta) + delta[..., 0]), np.asarray(velocity) + delta[..., 1]], axis=-1)


def make_environment():
    # Import stays optional: the cooling application never needs Gymnasium.
    import gymnasium as gym
    return gym.make("Pendulum-v1")


def collect_transitions(seeds, *, steps=TRAIN_STEPS):
    """Log public observations under independent uniform random torque commands."""
    env = make_environment()
    rows = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=int(seed))
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), 771]))
            for step in range(steps):
                torque = float(rng.uniform(-2, 2))
                following, reward, terminated, truncated, _ = env.step(np.array([torque], dtype=np.float32))
                rows.append({"seed": int(seed), "step": step, "cos": float(observation[0]),
                             "sin": float(observation[1]), "velocity": float(observation[2]),
                             "torque": float(np.float32(torque)), "next_cos": float(following[0]),
                             "next_sin": float(following[1]), "next_velocity": float(following[2]),
                             "reward": float(reward)})
                observation = following
                if terminated or truncated:
                    break
    finally:
        env.close()
    return rows


def fit_logs(rows):
    return LearnedDynamics.fit(
        [[r["cos"], r["sin"], r["velocity"]] for r in rows],
        [r["torque"] for r in rows],
        [[r["next_cos"], r["next_sin"], r["next_velocity"]] for r in rows])


@dataclass(frozen=True)
class Decision:
    torque: float
    feasible: bool
    predicted_max_angle: float
    predicted_terminal_angle: float
    predicted_terminal_velocity: float
    predicted_effort: float


class EffortMPC:
    """Receding-horizon feedback shooting over a declared family of PD plans.

    Actions are continuous torque values. At every observation, compare 48
    feedback plans across five learned worlds for 30 steps. Minimize mean squared
    torque among plans satisfying angle safety and terminal recovery constraints
    in every world. If none qualify, minimize summed normalized constraint excess
    (then effort); that fallback is explicitly logged as infeasible.

    This restricted search is not a globally optimal continuous MPC solver, and
    bootstrap unanimity is not an empirical safety probability or guarantee.
    """
    def __init__(self, model):
        self.model = model
        self.gains = np.array([(p, d) for p in (0, 2, 4, 6, 8, 10, 12, 16) for d in (0, 1, 2, 3, 4, 6)])
        self.horizon = 30

    def decide(self, observation):
        theta0, velocity0 = float(angle(observation)), float(observation[2])
        shape = (len(self.model.coefficients), len(self.gains))
        theta, velocity = np.full(shape, theta0), np.full(shape, velocity0)
        max_angle, effort = np.abs(theta), np.zeros(shape)
        first_actions = np.clip(-self.gains[:, 0] * theta0 - self.gains[:, 1] * velocity0, -2, 2)
        for _ in range(self.horizon):
            torque = np.clip(-self.gains[:, 0] * theta - self.gains[:, 1] * velocity, -2, 2)
            delta = np.einsum("wcf,wfo->wco", features(theta, velocity, torque), self.model.coefficients)
            theta, velocity = wrap(theta + delta[..., 0]), velocity + delta[..., 1]
            max_angle = np.maximum(max_angle, np.abs(theta))
            effort += torque ** 2
        worst_angle = max_angle.max(axis=0)
        terminal_angle, terminal_velocity = np.abs(theta).max(axis=0), np.abs(velocity).max(axis=0)
        feasible = (worst_angle <= SAFETY_ANGLE) & (terminal_angle <= .10) & (terminal_velocity <= .25)
        mean_effort = effort.mean(axis=0)
        if feasible.any():
            index = int(np.argmin(np.where(feasible, mean_effort, np.inf)))
        else:
            violation = (np.maximum(worst_angle / SAFETY_ANGLE - 1, 0)
                         + np.maximum(terminal_angle / .10 - 1, 0)
                         + np.maximum(terminal_velocity / .25 - 1, 0))
            index = int(np.lexsort((mean_effort, violation))[0])
        return Decision(float(first_actions[index]), bool(feasible[index]), float(worst_angle[index]),
                        float(terminal_angle[index]), float(terminal_velocity[index]), float(mean_effort[index]))


def run_episode(policy, seed, *, model=None, steps=EPISODE_STEPS):
    """Score the chosen controller exclusively through actual external env.step."""
    if policy not in POLICIES or (policy == "learned_mpc" and model is None):
        raise ValueError("valid policy and learned model required")
    env = make_environment()
    controller = EffortMPC(model) if policy == "learned_mpc" else None
    transitions = []
    started = perf_counter()
    try:
        observation, _ = env.reset(seed=int(seed), options=dict(RESET_OPTIONS))
        initial_theta, initial_velocity = float(angle(observation)), float(observation[2])
        for step in range(steps):
            decision_start = perf_counter()
            decision = controller.decide(observation) if controller else None
            torque = decision.torque if decision else (float(np.clip(-8 * angle(observation) - 2 * observation[2], -2, 2)) if policy == "pd" else 0.)
            torque = float(np.float32(torque))
            decision_seconds = perf_counter() - decision_start
            step_start = perf_counter()
            following, reward, terminated, truncated, _ = env.step(np.array([torque], dtype=np.float32))
            simulator_seconds = perf_counter() - step_start
            transitions.append({"policy": policy, "seed": int(seed), "step": step,
                                "theta_before": float(angle(observation)), "velocity_before": float(observation[2]),
                                "torque": torque, "theta_after": float(angle(following)), "velocity_after": float(following[2]),
                                "reward": float(reward), "terminated": bool(terminated), "truncated": bool(truncated),
                                "decision_seconds": decision_seconds, "simulator_seconds": simulator_seconds,
                                "model_feasible": decision.feasible if decision else None,
                                "predicted_max_angle": decision.predicted_max_angle if decision else None,
                                "predicted_terminal_angle": decision.predicted_terminal_angle if decision else None,
                                "predicted_terminal_velocity": decision.predicted_terminal_velocity if decision else None,
                                "predicted_effort": decision.predicted_effort if decision else None})
            observation = following
            if terminated or truncated:
                break
    finally:
        env.close()
    max_angle = max([abs(initial_theta)] + [abs(r["theta_after"]) for r in transitions])
    tail = transitions[-min(20, len(transitions)):]
    recovered = all(abs(r["theta_after"]) <= RECOVERY_ANGLE and abs(r["velocity_after"]) <= RECOVERY_VELOCITY for r in tail)
    safety_failure = max_angle > SAFETY_ANGLE
    row = {"policy": policy, "seed": int(seed), "steps": len(transitions), "initial_theta": initial_theta,
           "initial_velocity": initial_velocity, "final_theta": float(angle(observation)), "final_velocity": float(observation[2]),
           "max_abs_theta": max_angle, "safety_failure": safety_failure, "recovered_final_20": recovered,
           "failure": bool(safety_failure or not recovered),
           "effort_squared_sum": sum(r["torque"] ** 2 for r in transitions),
           "absolute_torque_sum": sum(abs(r["torque"]) for r in transitions),
           "native_cost_sum": -sum(r["reward"] for r in transitions),
           "feasible_decision_fraction": float(np.mean([r["model_feasible"] for r in transitions])) if controller else None,
           "decision_seconds": sum(r["decision_seconds"] for r in transitions),
           "simulator_seconds": sum(r["simulator_seconds"] for r in transitions),
           "wall_seconds": perf_counter() - started}
    return row, transitions

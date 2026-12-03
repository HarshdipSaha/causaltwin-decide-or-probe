"""Regression checks from independent trajectory/residual-state review."""
from types import SimpleNamespace

import numpy as np
import pytest

from causaltwin import trajectory as t
from causaltwin.confidence import binomial_upper, bounded_posterior, innovation_loglik
from causaltwin.engine import IDX, NODES, TAU, World, rollout_world


def deterministic_world(name="deterministic"):
    world = World(name, "ext", {n: [] for n in NODES}, list(NODES))
    world.post = {n: (0., np.array([]), 1.) for n in NODES}
    world.resid = np.zeros((30, len(NODES)))
    world.phi = np.ones(len(NODES)) * .9
    return world


@pytest.mark.parametrize("initial_hidden_driver", [0., .4])
def test_releasing_a_forced_lever_does_not_make_its_displacement_a_hidden_driver(initial_hidden_driver):
    world = deterministic_world()
    before = np.zeros((TAU + 1, len(NODES)))
    before[-1, IDX["u_chw"]] = initial_hidden_driver
    latent = np.zeros(len(NODES))
    latent[IDX["u_chw"]] = initial_hidden_driver
    paths, end_residual = rollout_world(world, before, 2, {"u_chw": np.array([1.5])}, M=1,
                                       initial_residual=latent, return_residual=True)
    prefix = paths[0, 0]
    endpoint = np.vstack([before, prefix])[-(TAU + 1):]
    # The do-command changes observations, while true innovations stay zero.
    # Existing latent AR state must survive, without adopting the do-displacement.
    assert np.all(prefix[:, IDX["u_chw"]] == 1.5)
    assert end_residual[0, 0, IDX["u_chw"]] == pytest.approx(initial_hidden_driver * .9 ** 2)
    after = rollout_world(world, endpoint, 1, M=1, initial_residual=end_residual[0, 0])
    assert after[0, 0, 0, IDX["u_chw"]] == pytest.approx(initial_hidden_driver * .9 ** 3)


def test_lag_three_likelihood_keeps_the_extra_row_needed_for_last_residual():
    world = deterministic_world()
    world.parents["rk"] = [("rk", TAU)]
    world.post["rk"] = (0., np.array([.5]), 1.)
    history = np.zeros((TAU + 1, len(NODES)))
    value = innovation_loglik(world, history, np.zeros((2, len(NODES))), set())
    assert value.shape == (1,)
    assert np.isfinite(value).all()


def test_remaining_history_keeps_tau_plus_one_rows_for_endpoint_residual():
    history = np.arange(6 * len(NODES)).reshape(6, len(NODES))
    path = np.zeros((2, len(NODES)))
    endpoint, remaining = t.remaining_history(history, path, 8)
    assert remaining == 6
    assert endpoint.shape == (TAU + 1, len(NODES))
    assert np.array_equal(endpoint, np.vstack([history, path])[-(TAU + 1):])


@pytest.mark.parametrize("budget", [np.nan, np.inf])
def test_posterior_budget_rejects_nonfinite_limits(budget):
    with pytest.raises(ValueError):
        bounded_posterior([.5, .5], [0., -1.], [.5, .5], log_bf_limit=budget)


def test_binomial_bound_rejects_fractional_trial_counts():
    with pytest.raises(ValueError):
        binomial_upper(.5, 2.5)


def test_delayed_option_scores_chosen_action_under_its_generating_world(monkeypatch):
    worlds = [deterministic_world("a"), deterministic_world("b")]
    evaluated_generators = []
    final_calls = []

    def forecast(worlds, weights, history, candidates, horizon, config, seed, validate=False, **kwargs):
        final_calls.append((horizon, validate))
        # The controller's tempered posterior forecast differs from the actual
        # generative-world risk. Action choice may use it; outcome scoring may not.
        return SimpleNamespace(fix=("u_chw", 1., 0.), cost=0., kind="UNVERIFIED"), (.9 if horizon == 5 else .212), None

    def matrix(chosen_worlds, history, candidates, horizon, **kwargs):
        return np.full((len(chosen_worlds), len(candidates) + 1), .9)

    def rollout(world, history, horizon, forced=None, M=1, seed=0, **kwargs):
        path = np.zeros((1, M, horizon, len(NODES)))
        path[..., IDX["load"]] = 1 if world.name == "a" else 2
        if kwargs.get("return_residual"):
            return path, np.zeros((1, M, len(NODES)))
        if horizon == 3:
            value = .8 if world.name == "a" else .2
            path[0, :int(value * M), 0, IDX["rk"]] = 7
            evaluated_generators.append(value)
        return path

    monkeypatch.setattr(t, "action_forecast", forecast)
    monkeypatch.setattr(t, "pfail_matrix", matrix)
    monkeypatch.setattr(t, "rollout_world", rollout)
    monkeypatch.setattr(t, "update_weights", lambda *args: np.array([.02, .98]))
    config = t.TrajectoryConfig(observation_paths=4, max_probe_duration=2, validation_samples=20)
    result = t.select_trajectory(worlds, np.array([.5, .5]), np.zeros((TAU + 1, len(NODES))),
                                 [("u_chw", 1., 0.)], horizon=5, config=config, seed=3)
    options = [o for o in result["alternatives"] if o["mode"] in ("probe", "stabilize_probe")]
    assert evaluated_generators, "adaptive outcome risk was never scored in the generating world"
    assert all(any(np.isclose(o["risk"], p) for p in (.2, .35, .5, .65, .8)) for o in options)
    assert all(validated for horizon, validated in final_calls if horizon < 5)

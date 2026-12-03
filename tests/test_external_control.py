"""Behavioral checks for the optional, independent Pendulum adapter."""
from importlib import import_module, util

import numpy as np
import pytest


def adapter():
    assert util.find_spec("causaltwin.external_control") is not None, "external adapter is missing"
    return import_module("causaltwin.external_control")


def test_external_seed_namespaces_are_disjoint_and_stable():
    m = adapter()
    cohorts = [set(m.external_seeds(name, 80)) for name in ("train", "dev", "test")]
    assert not (cohorts[0] & cohorts[1] or cohorts[1] & cohorts[2] or cohorts[0] & cohorts[2])
    assert m.external_seeds("test", 2) == m.external_seeds("test", 80)[:2]
    with pytest.raises(ValueError):
        m.external_seeds("unknown", 1)


def test_model_learns_observed_transitions_without_environment_access():
    m = adapter()
    rng = np.random.default_rng(123)
    theta, velocity, torque = rng.uniform(-1, 1, (3, 300))
    observations = np.column_stack([np.cos(theta), np.sin(theta), velocity])
    # Synthetic transitions deliberately do not use the third-party plant equations.
    following_theta = theta + .07 * velocity + .02 * torque
    following_velocity = velocity + .18 * np.sin(theta) + .11 * torque
    following = np.column_stack([np.cos(following_theta), np.sin(following_theta), following_velocity])
    model = m.LearnedDynamics.fit(observations, torque, following, worlds=3, seed=12)
    predicted = model.predict(theta[:10], velocity[:10], torque[:10])
    assert predicted.shape == (3, 10, 2)
    assert np.allclose(predicted[:, :, 0], following_theta[:10], atol=1e-5)
    assert np.allclose(predicted[:, :, 1], following_velocity[:10], atol=1e-5)


def test_uninformative_transition_logs_are_rejected():
    m = adapter()
    observations = np.tile([1., 0., 0.], (100, 1))
    with pytest.raises(ValueError, match="rank|excitation"):
        m.LearnedDynamics.fit(observations, np.zeros(100), observations, worlds=3, seed=2)


def test_training_executes_random_actions_and_is_reproducible():
    pytest.importorskip("gymnasium")
    m = adapter()
    a = m.collect_transitions(m.external_seeds("unit_train", 3), steps=20)
    b = m.collect_transitions(m.external_seeds("unit_train", 3), steps=20)
    assert a == b
    assert len(a) == 60
    assert max(row["torque"] for row in a) - min(row["torque"] for row in a) > 3
    assert all(abs(row["torque"]) <= 2 for row in a)


def test_controller_uses_learned_worlds_and_releases_torque_at_rest():
    pytest.importorskip("gymnasium")
    m = adapter()
    model = m.fit_logs(m.collect_transitions(m.external_seeds("unit_train", 4), steps=40))
    controller = m.EffortMPC(model)
    decision = controller.decide(np.array([1., 0., 0.]))
    assert abs(decision.torque) < 1e-4
    assert decision.feasible
    disturbed = controller.decide(np.array([np.cos(.2), np.sin(.2), .1]))
    assert -2 <= disturbed.torque < 0
    assert np.isfinite(disturbed.predicted_max_angle)


def test_episode_executes_external_steps_and_accounts_for_all_actions():
    pytest.importorskip("gymnasium")
    m = adapter()
    seed = m.external_seeds("unit_eval", 1)[0]
    row, transitions = m.run_episode("zero", seed, steps=12)
    assert row["steps"] == len(transitions) == 12
    assert row["effort_squared_sum"] == 0
    assert row["native_cost_sum"] == pytest.approx(-sum(t["reward"] for t in transitions))
    assert row["initial_theta"] == pytest.approx(transitions[0]["theta_before"])
    assert row["final_theta"] == pytest.approx(transitions[-1]["theta_after"])
    assert all(t["torque"] == 0 for t in transitions)
    again, _ = m.run_episode("zero", seed, steps=12)
    for key in ("initial_theta", "native_cost_sum", "failure", "final_theta"):
        assert row[key] == again[key]


def test_fixed_pd_and_learned_controller_are_executed_from_identical_reset():
    pytest.importorskip("gymnasium")
    m = adapter()
    model = m.fit_logs(m.collect_transitions(m.external_seeds("unit_train", 4), steps=40))
    seed = m.external_seeds("unit_eval", 1)[0]
    pd, pd_steps = m.run_episode("pd", seed, steps=10)
    learned, learned_steps = m.run_episode("learned_mpc", seed, model=model, steps=10)
    assert pd["initial_theta"] == learned["initial_theta"]
    assert pd["initial_velocity"] == learned["initial_velocity"]
    assert pd["effort_squared_sum"] > 0
    assert learned["effort_squared_sum"] > 0
    assert len(learned_steps) == len(pd_steps) == 10
    assert all(t["decision_seconds"] >= 0 for t in learned_steps)
    with pytest.raises(ValueError):
        m.run_episode("learned_mpc", seed, steps=1)


def runner():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "eval_external_control.py"
    assert path.is_file(), "external evaluation runner is missing"
    spec = util.spec_from_file_location("external_eval_runner", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_uses_paired_seed_differences_and_retains_adverse_results():
    script = runner()
    rows = []
    for seed in (7, 9):
        for policy, cost in (("learned_mpc", 4.), ("pd", 2.), ("zero", 8.)):
            rows.append({"seed": seed, "policy": policy, "failure": policy != "pd",
                         "safety_failure": False, "recovered_final_20": policy == "pd",
                         "native_cost_sum": cost, "effort_squared_sum": cost,
                         "absolute_torque_sum": cost, "decision_seconds": .01,
                         "wall_seconds": .02, "feasible_decision_fraction": .5 if policy == "learned_mpc" else None})
    summary = script.summarize(rows)
    assert summary["policies"]["learned_mpc"]["failures"] == 2
    assert summary["paired_learned_minus_pd"]["native_cost_sum"]["mean"] == 2
    assert summary["paired_learned_minus_pd"]["native_cost_sum"]["bootstrap_95_ci"] == [2., 2.]


def test_freeze_gate_rejects_uncommitted_protocol():
    from pathlib import Path
    script = runner()
    root = Path(__file__).resolve().parents[1]
    # A fake revision can never authorize fresh test evaluation.
    with pytest.raises(ValueError, match="freeze|commit|revision"):
        script.verify_freeze(root, "0" * 40)


def test_text_evidence_hash_survives_git_newline_conversion():
    script = runner()
    assert hasattr(script, "text_hash"), "portable evidence hashing is missing"
    assert script.text_hash(b"alpha\nbeta\n") == script.text_hash(b"alpha\r\nbeta\r\n")
    assert script.text_hash(b"alpha\nbeta\n") != script.text_hash(b"alpha\nchanged\n")


def test_development_export_has_complete_hashed_simulator_evidence(tmp_path):
    pytest.importorskip("gymnasium")
    from hashlib import sha256
    from pathlib import Path
    import csv
    import json
    script = runner()
    prefix = tmp_path / "external_control_dev"
    manifest = script.evaluate("dev", prefix, dev_count=2)
    assert manifest["episodes"] == 6
    assert manifest["evaluation_seeds"] == adapter().external_seeds("dev", 2)
    assert manifest["provenance"]["gymnasium"] == "1.2.3"
    assert len(manifest["provenance"]["simulator_source_sha256"]) == 64
    assert manifest["fresh_test_claim"] is False
    for name, expected in manifest["artifacts_sha256"].items():
        assert sha256((prefix.parent / name).read_bytes()).hexdigest() == expected
    rows = list(csv.DictReader((tmp_path / "external_control_dev_steps.csv").open()))
    assert len(rows) == 600
    assert len(json.loads((tmp_path / "external_control_dev_model.json").read_text())["coefficients"]) == 5
    with pytest.raises(FileExistsError):
        script.evaluate("dev", prefix, dev_count=2)

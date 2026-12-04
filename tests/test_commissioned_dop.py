import numpy as np

from causaltwin.commissioned_dop import fit_dynamics, sample_losses, choose_leaf
from causaltwin.plant import IDX, NODES


def test_forced_rows_teach_actuator_response_without_teaching_natural_controller():
    rng = np.random.default_rng(4)
    panel = rng.normal(0, .01, (64, 16, len(NODES)))
    commands = np.zeros_like(panel, dtype=bool)
    actuator, zone = IDX['u_chw'], IDX['s_chw']
    commands[::2, 1:, actuator] = True
    panel[::2, 1:, actuator] = rng.uniform(2, 5, (32, 15))
    panel[:, 1:, zone] = -2 * panel[:, :-1, actuator]
    model = fit_dynamics(panel, commands)
    last = np.zeros((32, len(NODES)))
    noise = np.zeros((3, 32, len(NODES)))
    steps, _ = model.rollout(last, np.array([[4, np.nan, np.nan]]), noise)
    assert np.all(steps[0, :, 0, actuator] == 4)
    assert abs(steps[0, :, 1, zone].mean() + 8) < .5
    assert abs(model.rollout(last, np.full((1, 3), np.nan), noise)[0][0, :, 0, actuator].mean()) < .05


def test_prefix_failure_cannot_be_erased_by_a_corrective_action():
    paths = np.zeros((2, 4, 3, len(NODES)))
    paths[0, 1, 0, IDX['rk']] = 7
    failed = sample_losses(paths, np.array([True, False, False, False]))
    assert failed.tolist() == [[True, True, False, False], [True, False, False, False]]


def test_a_branch_uses_only_the_measured_temperature_and_fixed_threshold():
    assert choose_leaf(np.array([1., 2., 3.]), 2., 4, 7).tolist() == [4, 4, 7]

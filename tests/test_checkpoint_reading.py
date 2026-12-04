import numpy as np
import pytest

pytest.importorskip("gymnasium")

from causaltwin.checkpoint_reading import compare, features, first_step, simulate_hold


def test_the_two_policies_differ_by_only_one_input_column():
    initial = np.array([.2, -.1, .03, 0.])
    private_checkpoint = np.array([.8, 1.2, .17, -1.1])
    blind, fresh = features(initial, 1, private_checkpoint)
    np.testing.assert_array_equal(blind, [.2, -.1, .03, 1])
    np.testing.assert_array_equal(fresh[:-1], blind)
    assert fresh[-1] == -1.1


def test_same_seed_and_opening_command_match_the_prefix():
    with first_step(80123, stressed=True, first=1) as a:
        with first_step(80123, stressed=True, first=1) as b:
            np.testing.assert_array_equal(a.initial, b.initial)
            np.testing.assert_array_equal(a.reading, b.reading)
            assert a.failed == b.failed
            assert simulate_hold(a, 0, 8, np.zeros(4)) == simulate_hold(b, 0, 8, np.zeros(4))


def test_failing_prefix_is_absorbing_even_if_a_later_action_is_available():
    with first_step(80123, stressed=True, first=1) as prefix:
        prefix.failed = True
        failure = simulate_hold(prefix, 1, 8, np.zeros(4))
    assert failure.failed and failure.steps == 1


def test_discordance_preserves_both_harm_and_benefit():
    result = compare([1, 0, 1, 1], [0, 1, 0, 1])
    assert result["helped"] == 2
    assert result["harmed"] == 1
    assert result["risk_difference"] == -.25

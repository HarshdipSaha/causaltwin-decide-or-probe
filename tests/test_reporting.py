import pytest

from causaltwin.reporting import calibration


def test_calibration_keeps_verified_and_best_guesses_separate():
    rows = [dict(kind="DECIDE", p_model_after=0.01, p_fail=0.21, failed_probe=False),
            dict(kind="UNVERIFIED", p_model_after=0.5, p_fail=0.5, failed_probe=False),
            dict(kind="DECIDE", p_model_after=0.01, p_fail=1, failed_probe=True)]
    c = calibration(rows)
    assert c["DECIDE"]["n"] == 1
    assert c["DECIDE"]["mae"] == pytest.approx(0.2)
    assert c["DECIDE"]["bias_predicted_minus_true"] == pytest.approx(-0.2)
    assert c["UNVERIFIED"]["mae"] == 0


def test_missing_historical_model_estimates_are_not_zero():
    assert calibration([dict(kind="DECIDE", p_fail=0.1)]) == {}

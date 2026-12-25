"""Known-answer tests for the scoring rules in src/models/metrics.py."""

import numpy as np
import pytest

from src.models.metrics import accuracy, brier, expected_calibration_error, log_loss, rps

y = np.array([0, 1, 2])
perfect = np.eye(3)
uniform = np.full((3, 3), 1 / 3)


def test_perfect_forecast_scores_zero():
    assert log_loss(y, perfect) == pytest.approx(0, abs=1e-9)
    assert brier(y, perfect) == 0
    assert rps(y, perfect) == 0
    assert accuracy(y, perfect) == 1


def test_uniform_forecast_known_values():
    assert log_loss(y, uniform) == pytest.approx(np.log(3))
    assert brier(y, uniform) == pytest.approx(2 / 3)


def test_rps_rewards_near_misses():
    # home win happened; predicting draw is less wrong than predicting away win
    home = np.array([0])
    said_draw = np.array([[0.0, 1.0, 0.0]])
    said_away = np.array([[0.0, 0.0, 1.0]])
    assert rps(home, said_draw) < rps(home, said_away)
    # Brier cannot tell the difference: both are equally wrong to it
    assert brier(home, said_draw) == brier(home, said_away)


def test_calibration_error_zero_when_rates_match():
    # forecast 50/25/25 on 4 matches with outcomes 0,0,1,2: exactly calibrated
    yy = np.array([0, 0, 1, 2])
    p = np.tile([0.5, 0.25, 0.25], (4, 1))
    assert expected_calibration_error(yy, p) == pytest.approx(0)

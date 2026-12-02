import numpy as np
import pytest

from electrochem.esw import ESWConfig
from electrochem.esw.events import Observation, forward_event_evidence, forward_events, level_intervals, quiet_width, reverse_tail


def observation(x, y, *, raw=None, interpolated=None):
    x, y = np.asarray(x), np.asarray(y)
    return Observation(
        0, x, y, y if raw is None else np.asarray(raw), y, np.arange(x.size),
        np.zeros(x.size, dtype=bool) if interpolated is None else np.asarray(interpolated, dtype=bool),
    )


def test_fractional_crossings_and_two_sided_quiet_zone():
    x, y = np.array([0.0, 0.1]), np.array([-2.0, 2.0])
    interval, = level_intervals(x, y, 1.0)
    assert interval.start == pytest.approx(0.075)
    assert interval.end == 0.1
    assert quiet_width(observation(x, y), 0, 0.1, 1.0) == pytest.approx(0.05)


def test_reverse_density_uses_voltage_length_over_highly_clustered_samples():
    x = np.r_[np.linspace(0, .59, 60), np.linspace(.591, .596, 200), np.linspace(.597, 1.0, 45)]
    y = np.ones_like(x)
    y[60:260] = 0.8
    result = reverse_tail(observation(x, y), 1.0, ESWConfig())
    assert result.start_x == 0
    assert not result.crossing_observed
    assert result.above_fraction == pytest.approx(.993)
    assert len(result.gaps) == 1
    assert result.gaps[0].width == pytest.approx(.007)
    assert result.measured_support == 105


def test_suffix_expansion_can_recover_density_lost_by_a_short_gap():
    x = np.arange(1001) / 1000
    y = np.where(x >= .8, 2.0, 0.0)
    y[(x >= .954) & (x < .960)] = .8
    result = reverse_tail(observation(x, y), 1.0, ESWConfig())
    assert result.start_x == pytest.approx(.7995)
    assert len(result.gaps) == 1
    assert result.above_fraction > .95


def test_gap_limit_restarts_at_later_sustained_crossing():
    x = np.arange(1001) / 1000
    y = np.where(x >= .50, 2.0, 0.0)
    y[(x >= .70) & (x < .73)] = .60
    result = reverse_tail(observation(x, y), 1, ESWConfig())
    assert result.start_x == pytest.approx(.729286, abs=1e-6)
    assert not result.gaps


def test_raw_sample_support_rejects_synthetic_interpolated_plateau():
    x = np.linspace(0, .20, 201)
    y = np.where(x >= .10, .20, .0)
    interpolated = x >= .10
    interpolated[-1] = False
    candidate = observation(x, y, interpolated=interpolated)
    assert reverse_tail(candidate, .10, ESWConfig()) is None
    events, unsupported, overshoot = forward_event_evidence(candidate, .10, ESWConfig())
    assert not events and not forward_events(candidate, .10, ESWConfig())
    assert unsupported == pytest.approx((.0995,))
    assert not overshoot


def test_hysteresis_records_high_onset_and_low_exit_separately():
    x = np.linspace(0, .20, 201)
    y = np.interp(x, [.0, .03, .06, .12, .16, .20], [.0, .0, .2, .2, .0, .0])
    candidate = observation(x, y)
    (event,), unsupported, overshoot = forward_event_evidence(candidate, .10, ESWConfig())
    assert forward_events(candidate, .10, ESWConfig()) == (event,)
    assert not unsupported and not overshoot
    assert event.significant and event.closes and event.crossing_observed
    assert event.start_x == pytest.approx(.045)
    assert event.end_x == pytest.approx(.146)
    assert event.above_width == pytest.approx(.095)

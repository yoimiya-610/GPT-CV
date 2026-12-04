"""Piecewise-linear event geometry and independent terminal backtracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from electrochem.core.models import FloatArray, IndexArray
from electrochem.core.signal import PeakFeature

from .config import ESWConfig


@dataclass(frozen=True, slots=True)
class Interval:
    start: float
    end: float

    @property
    def width(self) -> float:
        return self.end - self.start


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    segment_index: int
    x: FloatArray
    y: FloatArray
    raw_y: FloatArray
    current: FloatArray
    source_indices: IndexArray
    interpolated: np.ndarray


@dataclass(frozen=True, slots=True)
class EventCandidate:
    start_x: float
    end_x: float
    above_width: float
    measured_support: int
    crossing_observed: bool
    closes: bool
    significant: bool


@dataclass(frozen=True, slots=True)
class TailCandidate:
    start_x: float
    end_x: float
    above_fraction: float
    gaps: tuple[Interval, ...]
    measured_support: int
    crossing_observed: bool
    positive_slope_fraction: float


def level_intervals(x: FloatArray, y: FloatArray, level: float) -> tuple[Interval, ...]:
    """Return intervals at or above level, with crossings on the actual axis."""
    above = y >= level
    crossing = np.flatnonzero(above[1:] != above[:-1])
    cuts = x[crossing] + (level - y[crossing]) * (
        (x[crossing + 1] - x[crossing]) / (y[crossing + 1] - y[crossing])
    )
    starts, ends = cuts[above[crossing + 1]], cuts[above[crossing]]
    if above[0]:
        starts = np.r_[x[0], starts]
    if above[-1]:
        ends = np.r_[ends, x[-1]]
    intervals: list[Interval] = []
    for start, end in zip(starts, ends):
        if end <= start:
            continue
        if intervals and start == intervals[-1].end:
            intervals[-1] = Interval(intervals[-1].start, float(end))
        else:
            intervals.append(Interval(float(start), float(end)))
    return tuple(intervals)


def support_prefix(observation: Observation, threshold: float, low_threshold: float) -> IndexArray:
    measured = (~observation.interpolated & (observation.y >= threshold) & (observation.raw_y >= low_threshold))
    return np.r_[0, np.cumsum(measured, dtype=np.int64)]


def _support(x: FloatArray, prefix: IndexArray, start: float, end: float) -> int:
    left = np.searchsorted(x, start)
    right = np.searchsorted(x, end, side="right")
    return int(prefix[right] - prefix[left])


def _forward_groups(highs: list[Interval], maximum_gap: float) -> list[tuple[float, float, float]]:
    if not highs:
        return []
    start, end, width = highs[0].start, highs[0].end, highs[0].width
    groups = []
    for high in highs[1:]:
        if high.start - end > maximum_gap:
            groups.append((start, end, width))
            start, width = high.start, 0.0
        end, width = high.end, width + high.width
    groups.append((start, end, width))
    return groups


def forward_event_evidence(
    observation: Observation, threshold: float, config: ESWConfig,
) -> tuple[tuple[EventCandidate, ...], tuple[float, ...], bool]:
    """Find hysteresis events, unsupported crossings, and filter-only overshoot."""
    x, y = observation.x, observation.y
    low_threshold = config.hysteresis_fraction * threshold
    high_intervals = level_intervals(x, y, threshold)
    low_intervals = level_intervals(x, y, low_threshold)
    prefix = support_prefix(observation, threshold, low_threshold)
    high_index = 0
    events = []
    unsupported = []
    filter_overshoot = False
    for low in low_intervals:
        highs = []
        while high_index < len(high_intervals) and high_intervals[high_index].start < low.end:
            high = high_intervals[high_index]
            high_index += 1
            if high.end > low.start:
                highs.append(high)
        supported = []
        for start, end, width in _forward_groups(highs, config.maximum_gap_v):
            points = _support(x, prefix, start, end)
            if points >= config.minimum_measured_support_points:
                supported.append((start, width, points))
            else:
                # Include the samples bracketing the crossings to distinguish filter ringing from a raw rise.
                before = max(0, np.searchsorted(x, start, side="right") - 1)
                after = min(x.size, np.searchsorted(x, end) + 1)
                section = slice(before, after)
                plausible = (np.any(observation.raw_y[section] >= low_threshold)
                             or np.any(observation.interpolated[section]))
                if plausible:
                    unsupported.append(start)
                else:
                    filter_overshoot = True
        if not supported:
            continue
        significant = next((entry for entry in supported if entry[1] >= config.minimum_event_width_v), None)
        start, above_width, points = significant or max(supported, key=lambda entry: entry[1])
        events.append(EventCandidate(
            start, low.end, above_width, points, bool(start > x[0] or y[0] < threshold),
            bool(low.end < x[-1] or y[-1] < low_threshold), significant is not None,
        ))
    return tuple(events), tuple(unsupported), filter_overshoot


def forward_events(observation: Observation, threshold: float, config: ESWConfig) -> tuple[EventCandidate, ...]:
    """Return supported events, retaining the original candidate-only helper API."""
    return forward_event_evidence(observation, threshold, config)[0]


def reverse_tail(
    observation: Observation, threshold: float, config: ESWConfig,
) -> TailCandidate | None:
    """Walk backward from the terminal high region, budgeting real-voltage gaps."""
    x, y = observation.x, observation.y
    low_threshold = config.hysteresis_fraction * threshold
    high_intervals = level_intervals(x, y, threshold)
    if not high_intervals:
        return None
    terminal = float(x[-1])
    prefix = support_prefix(observation, threshold, low_threshold)
    # A deep drop at the endpoint calls for more observation, even when the
    # duration of that drop is short.
    if y[-1] < low_threshold:
        return None
    above_width = 0.0
    right = terminal
    gaps: list[Interval] = []
    selected = None
    for high in reversed(high_intervals):
        gap = right - high.end
        if gap > config.maximum_gap_v:
            break
        if gap > 0:
            gaps.append(Interval(high.end, right))
        above_width += high.width
        width = terminal - high.start
        fraction = min(1.0, above_width / width)
        support = _support(x, prefix, high.start, terminal)
        if (width >= config.minimum_sustained_width_v
                and fraction >= config.above_threshold_fraction
                and support >= config.minimum_measured_support_points):
            # Continue past a density failure. Extending through an earlier
            # long high interval can make the full suffix qualify again.
            selected = high.start, fraction, len(gaps), support
        right = high.start
    if selected is None:
        return None
    start, fraction, gap_count, support = selected
    lengths = np.maximum(0, x[1:] - np.maximum(start, x[:-1]))
    positive_slope_fraction = float(np.sum(lengths[np.diff(y) > 0]) / (terminal - start))
    return TailCandidate(
        start, terminal, fraction, tuple(reversed(gaps[:gap_count])), support,
        bool(start > x[0] or y[0] < threshold), min(1.0, positive_slope_fraction),
    )


def quiet_width(observation: Observation, start: float, stop: float, tolerance: float) -> float:
    """Longest continuous interval within a two-sided background tolerance."""
    if stop <= start:
        return 0.0
    first = max(0, np.searchsorted(observation.x, start) - 1)
    last = min(observation.x.size, np.searchsorted(observation.x, stop, side="right") + 1)
    x, y = observation.x[first:last], observation.y[first:last]
    intervals = sorted(
        (*level_intervals(x, y, tolerance), *level_intervals(x, -y, tolerance)),
        key=lambda interval: interval.start,
    )
    cursor = start
    longest = 0.0
    for interval in intervals:
        if interval.end <= cursor:
            continue
        longest = max(longest, min(stop, interval.start) - cursor)
        cursor = max(cursor, interval.end)
        if cursor >= stop:
            return longest
    return max(longest, stop - cursor)


def recurring_peaks(peaks: tuple[PeakFeature, ...], maximum_period_v: float) -> set[float]:
    """Identify trains of similarly spaced extrema on the terminal wall."""
    recurring = set()
    for triple in zip(peaks, peaks[1:], peaks[2:]):
        a, b, c = (peak.potential_v for peak in triple)
        first, second = b - a, c - b
        period = max(first, second)
        if period > maximum_period_v or abs(first - second) > .20 * period:
            continue
        prominences = sorted(peak.prominence for peak in triple)
        widths = sorted(peak.width_v for peak in triple)
        if prominences[-1] <= 2 * prominences[1] and widths[-1] <= 2 * widths[1]:
            recurring.update((a, b, c))
    return recurring

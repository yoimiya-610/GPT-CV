"""Acquisition-order scan segmentation and analysis-ready signal intervals."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .config import CommonConfig, ScanConfig
from .ir import AxisCheck, IRResult, apply_ir, check_corrected_axis
from .models import Direction, FloatArray, IndexArray, QCFlag, Severity, TraceData, readonly_array
from .validation import TraceQuality, validate_trace

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedBranch:
    index: int
    acquisition_run: int
    direction: Direction
    source_indices: IndexArray
    source_rows: IndexArray
    potential_raw_v: FloatArray
    potential_corr_v: FloatArray | None
    potential_v: FloatArray
    axis_basis: Literal["exported", "ir_corrected"]
    scan_potential_v: FloatArray
    current_a: FloatArray | None
    current_density_ma_cm2: FloatArray | None
    time_s: FloatArray | None
    axis_check: AxisCheck | None
    qc_flags: tuple[QCFlag, ...]


@dataclass(frozen=True, slots=True)
class CVCycle:
    cycle_index: int
    acquisition_run: int
    start_source_index: int
    end_source_index: int
    branch_indexes: tuple[int, ...]
    complete: bool


@dataclass(frozen=True, slots=True, eq=False)
class PreparedTrace:
    trace: TraceData
    branches: tuple[PreparedBranch, ...]
    cycles: tuple[CVCycle, ...]
    ir: IRResult
    qc_flags: tuple[QCFlag, ...]
    config: CommonConfig


@dataclass(frozen=True, slots=True, eq=False)
class SignalSegment:
    potential_v: FloatArray
    values: FloatArray
    source_indices: IndexArray
    interpolated: np.ndarray


@dataclass(frozen=True, slots=True)
class SignalSegments:
    segments: tuple[SignalSegment, ...]
    qc_flags: tuple[QCFlag, ...]


def _acquisition_runs(trace: TraceData, quality: TraceQuality, axis: FloatArray) -> list[IndexArray]:
    valid = np.isfinite(trace.potential_v) & np.isfinite(axis)
    breaks = set(quality.break_before.tolist())
    runs: list[IndexArray] = []
    start = 0
    indices = quality.acquisition_indices
    for position, source_index in enumerate(indices):
        if not valid[source_index] or source_index in breaks:
            if position > start:
                runs.append(indices[start:position])
            start = position
            if not valid[source_index]:
                start += 1
    if start < indices.size:
        runs.append(indices[start:])
    return runs


def _initial_sign(axis: FloatArray, config: ScanConfig) -> int:
    if axis.size < 2:
        return 0
    steps = np.diff(axis)
    net = axis[1:] - axis[0]
    first = []
    for sign in (1, -1):
        counts = np.cumsum(sign * steps > config.potential_epsilon_v)
        support = (sign * net >= config.minimum_reversal_span_v) & (counts >= config.minimum_reversal_steps)
        observed = np.flatnonzero(support)
        if observed.size:
            first.append((observed[0], sign))
    if first:
        return min(first)[1]
    extent = net[int(np.argmax(np.abs(net)))]
    return int(np.sign(extent)) if abs(extent) > config.potential_epsilon_v else 0


def _split_motion(
    axis: FloatArray, config: ScanConfig, direction: Direction | None,
) -> list[tuple[int, int, int]]:
    """Use sustained departures from a running extremum to confirm reversals."""
    if axis.size < 2:
        return []
    if direction is not None:
        return [(0, axis.size - 1, direction.sign)]
    sign = _initial_sign(axis, config)
    if sign == 0:
        return []
    spans = []
    start = extreme = 0
    opposite_steps = 0
    epsilon = config.potential_epsilon_v
    extreme_value = sign * axis[0]
    for index in range(1, axis.size):
        departure = extreme_value - sign * axis[index]
        if departure <= epsilon:
            extreme_value = max(extreme_value, sign * axis[index])
            extreme = index
            opposite_steps = 0
            continue
        if sign * (axis[index] - axis[index - 1]) < -epsilon:
            opposite_steps += 1
        if departure >= config.minimum_reversal_span_v and opposite_steps >= config.minimum_reversal_steps:
            if extreme > start:
                spans.append((start, extreme, sign))
            start = extreme
            sign = -sign
            opposite_steps = 0
            candidate = sign * axis[start : index + 1]
            peak = float(np.max(candidate))
            extreme = start + int(np.flatnonzero(candidate >= peak - epsilon)[-1])
            extreme_value = peak
    if axis.size - 1 > start:
        spans.append((start, axis.size - 1, sign))
    return spans


def _make_branch(
    trace: TraceData,
    quality: TraceQuality,
    correction: IRResult,
    scan_axis: FloatArray,
    indices: IndexArray,
    sign: int,
    index: int,
    run: int,
    config: CommonConfig,
) -> PreparedBranch:
    raw = readonly_array(trace.potential_v[indices])
    observed = readonly_array(scan_axis[indices])
    rows = readonly_array(trace.source_rows[indices], np.int64)
    corr = None
    axis_check = None
    potential = raw
    axis_basis = "exported"
    flags = []
    epsilon = config.scan.potential_epsilon_v
    observed_steps = sign * np.diff(observed)
    if np.any(observed_steps < -epsilon):
        flags.append(QCFlag("NONMONOTONIC_SCAN", "Acquisition direction reverses within the assigned branch",
                            source_row=int(rows[0])))
        backward = np.maximum.accumulate(sign * observed) - sign * observed
        if np.max(backward) >= config.scan.minimum_reversal_span_v:
            flags.append(QCFlag("SCAN_DIRECTION_UNRELIABLE", "The branch has a substantial conflict with its assigned direction",
                                Severity.ERROR, source_row=int(rows[0])))
    if not np.any(observed_steps > epsilon):
        flags.append(QCFlag("SCAN_NO_DIRECTIONAL_PROGRESS", "No recorded step supports the assigned sweep direction",
                            Severity.ERROR, source_row=int(rows[0])))
    if np.any(np.abs(observed_steps) <= epsilon):
        flags.append(QCFlag("REPEATED_POTENTIAL_OR_HOLD", "Repeated scan potentials are retained in acquisition order",
                            Severity.INFO, source_row=int(rows[0])))
    if trace.programmed_potential_v is not None and np.any(sign * np.diff(raw) < -epsilon):
        flags.append(QCFlag("EXPORTED_AXIS_NONMONOTONIC", "The exported potential folds within a programmed branch",
                            source_row=int(rows[0])))
    if correction.potential_corr_v is not None:
        corr = readonly_array(correction.potential_corr_v[indices])
        if correction.remaining_resistance_ohm == 0:
            potential, axis_basis = corr, "ir_corrected"
        else:
            axis_check = check_corrected_axis(raw, corr, sign, config.scan, config.ir)
            if axis_check.backtrack_fraction > 0 or axis_check.max_backtrack_v > epsilon:
                flags.append(QCFlag("IR_AXIS_NONMONOTONIC", "The corrected potential folds back within this branch",
                                    source_row=int(rows[0]), value=axis_check.max_backtrack_v, unit="V"))
            if axis_check.duplicate_fraction > 0:
                flags.append(QCFlag("IR_AXIS_DUPLICATE_POTENTIAL", "Compensation creates repeated potentials",
                                    source_row=int(rows[0])))
            if axis_check.severe:
                flags.append(QCFlag("IR_AXIS_DISTORTED", "Correction distorts this branch; exported potential retained for review",
                                    Severity.ERROR, source_row=int(rows[0])))
            else:
                potential, axis_basis = corr, "ir_corrected"
    return PreparedBranch(
        index, run, Direction.ANODIC if sign > 0 else Direction.CATHODIC,
        readonly_array(indices, np.int64), rows, raw, corr, potential, axis_basis, observed,
        None if quality.current_a is None else readonly_array(quality.current_a[indices]),
        None if quality.current_density_ma_cm2 is None else readonly_array(quality.current_density_ma_cm2[indices]),
        None if trace.time_s is None else readonly_array(trace.time_s[indices]),
        axis_check, tuple(flags),
    )


def _find_cycles(branches: list[PreparedBranch], start_number: int, config: ScanConfig) -> list[CVCycle]:
    """A cycle returns to its starting potential after a measured reversal."""
    if not branches:
        return []
    initial = branches[0]
    original_sign = initial.direction.sign
    target = original_sign * initial.scan_potential_v[0]
    cycle_start = int(initial.source_indices[0])
    contributing: list[int] = []
    cycles = []
    seen_opposite = False
    steps = np.abs(np.concatenate([np.diff(branch.scan_potential_v) for branch in branches]))
    advances = steps[steps > config.potential_epsilon_v]
    closure_tolerance = min(config.cycle_closure_tolerance_v, float(np.median(advances))) if advances.size else 0
    for branch in branches:
        contributing.append(branch.index)
        same_direction = branch.direction is initial.direction
        axis = original_sign * branch.scan_potential_v
        close_index = None
        if not same_direction:
            seen_opposite = True
            if abs(axis[-1] - target) <= closure_tolerance + config.potential_epsilon_v:
                close_index = axis.size - 1
        elif seen_opposite and axis[0] < target:
            crossing = np.flatnonzero((axis[:-1] < target) & (axis[1:] >= target))
            if crossing.size:
                close_index = int(crossing[0]) + 1
            elif abs(axis[-1] - target) <= closure_tolerance + config.potential_epsilon_v:
                close_index = axis.size - 1
        if close_index is not None:
            close = int(branch.source_indices[close_index])
            cycles.append(CVCycle(start_number + len(cycles), branch.acquisition_run, cycle_start,
                                  close, tuple(contributing), True))
            cycle_start = close
            seen_opposite = False
            contributing = [branch.index] if close_index < axis.size - 1 else []
    end = int(branches[-1].source_indices[-1])
    if end > cycle_start:
        cycles.append(CVCycle(start_number + len(cycles), initial.acquisition_run, cycle_start,
                              end, tuple(contributing), False))
    return cycles


def prepare_trace(
    trace: TraceData,
    config: CommonConfig | None = None,
    *,
    direction: Direction | str | None = None,
) -> PreparedTrace:
    """Process a CV in acquisition order, or constrain an LSV to a known direction."""
    config = CommonConfig() if config is None else config
    direction = None if direction is None else Direction(direction)
    correction = apply_ir(trace, config.ir)
    quality = validate_trace(trace, config.scan)
    flags = [*quality.qc_flags, *correction.qc_flags]
    scan_axis = trace.potential_v
    if trace.programmed_potential_v is not None:
        usable_program = np.isfinite(trace.programmed_potential_v)
        if not np.any(usable_program):
            flags.append(QCFlag("PROGRAMMED_POTENTIAL_UNAVAILABLE", "The entire programmed axis is missing; using exported potential"))
        else:
            scan_axis = trace.programmed_potential_v
            if not np.all(usable_program):
                flags.append(QCFlag("INVALID_PROGRAMMED_POTENTIAL", "Missing programmed potentials split the acquisition record"))
    branches = []
    cycles = []
    for run, indices in enumerate(_acquisition_runs(trace, quality, scan_axis), start=1):
        motion = _split_motion(scan_axis[indices], config.scan, direction)
        run_branches = [
            _make_branch(trace, quality, correction, scan_axis, indices[left : right + 1], sign,
                         len(branches) + number, run, config)
            for number, (left, right, sign) in enumerate(motion)
        ]
        if direction is None:
            initial_cycle = trace.metadata.cycle_index or 1
            cycles.extend(_find_cycles(run_branches, initial_cycle + len(cycles), config.scan))
        branches.extend(run_branches)
        for branch in run_branches:
            flags.extend(branch.qc_flags)
    if not branches:
        flags.append(QCFlag("NO_SCAN_BRANCH", "No usable sweeping branch was found", Severity.ERROR))
    elif direction is None and not any(cycle.complete for cycle in cycles):
        flags.append(QCFlag("NO_COMPLETE_CV_CYCLE", "No complete cycle is supported by the recorded scan"))
    logger.debug("Prepared trace %s with %d branches, %d cycles and %d findings",
                 trace.source.sha256, len(branches), len(cycles), len(flags))
    return PreparedTrace(trace, tuple(branches), tuple(cycles), correction, tuple(flags), config)


def _index_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2]))


def continuous_segments(
    branch: PreparedBranch,
    quantity: Literal["current_a", "current_density_ma_cm2"],
    config: ScanConfig | None = None,
) -> SignalSegments:
    """Split on unsupported gaps, recover bounded in-branch current dropouts."""
    config = ScanConfig() if config is None else config
    if quantity not in ("current_a", "current_density_ma_cm2"):
        raise ValueError(f"Unsupported current quantity: {quantity}")
    values = getattr(branch, quantity)
    if values is None:
        return SignalSegments((), (QCFlag("SIGNAL_CHANNEL_UNAVAILABLE", f"Unavailable signal: {quantity}"),))

    potential = branch.potential_v
    oriented = branch.direction.sign * potential
    steps = np.diff(oriented)
    epsilon = config.potential_epsilon_v
    positive = steps[np.isfinite(steps) & (steps > epsilon)]
    relative_limit = config.maximum_gap_factor * float(np.median(positive)) if positive.size else np.inf
    large_gap = steps > max(config.maximum_interpolation_gap_v, relative_limit)
    disconnected = ~np.isfinite(steps) | (steps <= epsilon) | large_gap
    edges = np.r_[0, np.flatnonzero(disconnected) + 1, potential.size]
    segments = []
    flags = []
    if np.any(disconnected):
        flags.append(QCFlag("SIGNAL_AXIS_DISCONTINUITY", "Signal processing is split at unsupported gaps, holds or folds",
                            source_row=int(branch.source_rows[np.flatnonzero(disconnected)[0] + 1])))
    for left, right in zip(edges[:-1], edges[1:]):
        if right - left < 2:
            continue
        x = oriented[left:right]
        y = values[left:right].copy()
        interpolated = np.zeros(y.size, dtype=bool)
        for first, stop in _index_runs(~np.isfinite(y)):
            if (
                first > 0 and stop < y.size
                and stop - first <= config.maximum_missing_points
                and x[stop] - x[first - 1] <= min(config.maximum_interpolation_gap_v, relative_limit)
            ):
                y[first:stop] = np.interp(x[first:stop], x[[first - 1, stop]], y[[first - 1, stop]])
                interpolated[first:stop] = True
                flags.append(QCFlag("SHORT_CURRENT_GAP_INTERPOLATED", "A bounded current gap was linearly interpolated",
                                    Severity.INFO, source_row=int(branch.source_rows[left + first])))
            else:
                flags.append(QCFlag("CURRENT_GAP_NOT_BRIDGED", "Current processing stops at a missing or invalid interval",
                                    source_row=int(branch.source_rows[left + first])))
        for first, stop in _index_runs(np.isfinite(y)):
            if stop - first < 2:
                continue
            segments.append(SignalSegment(
                readonly_array(potential[left + first : left + stop]),
                readonly_array(y[first:stop]),
                readonly_array(branch.source_indices[left + first : left + stop], np.int64),
                readonly_array(interpolated[first:stop], np.bool_),
            ))
    if not segments:
        flags.append(QCFlag("NO_CONTINUOUS_SIGNAL", "No continuous interval supports signal evaluation", Severity.ERROR))
    return SignalSegments(tuple(segments), tuple(flags))


def split_branches(
    trace: TraceData, config: CommonConfig | None = None, *, direction: Direction | str | None = None,
) -> tuple[PreparedBranch, ...]:
    return prepare_trace(trace, config, direction=direction).branches

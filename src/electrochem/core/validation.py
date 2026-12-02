"""Quality findings on original measurements, before interpolation or filtering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ScanConfig
from .models import FloatArray, IndexArray, QCFlag, Severity, TraceData, readonly_array


@dataclass(frozen=True, slots=True, eq=False)
class TraceQuality:
    acquisition_indices: IndexArray
    break_before: IndexArray
    current_a: FloatArray | None
    current_density_ma_cm2: FloatArray | None
    qc_flags: tuple[QCFlag, ...]


def same_trace_source(left: TraceData, right: TraceData) -> bool:
    """Identify the same source file and, for workbooks, the same data sheet."""
    return bool(left.source.sha256 and left.source.sha256 == right.source.sha256
                and left.source.sheet_name == right.source.sheet_name)


def same_recorded_trace(left: TraceData, right: TraceData) -> bool:
    return left is right or (same_trace_source(left, right) and np.array_equal(left.source_rows, right.source_rows))


def measured_total_current_a(trace: TraceData) -> FloatArray | None:
    """Use the recorded total current first, or convert measured density with area."""
    if trace.current_a is not None:
        return trace.current_a
    area = trace.metadata.electrode_area_cm2
    if trace.current_density_ma_cm2 is None or area is None:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        return readonly_array(trace.current_density_ma_cm2 * (area / 1000))


def _record_samples(
    flags: list[QCFlag],
    trace: TraceData,
    mask: np.ndarray,
    code: str,
    subject: str,
    *,
    severity: Severity = Severity.WARNING,
) -> None:
    indices = np.flatnonzero(mask)
    if indices.size:
        flags.append(QCFlag(
            code, f"{indices.size} sample(s): {subject}", severity,
            source_row=int(trace.source_rows[indices[0]]),
        ))


def validate_trace(trace: TraceData, config: ScanConfig | None = None) -> TraceQuality:
    """Identify time breaks and exact duplicates without changing acquisition order."""
    config = ScanConfig() if config is None else config
    total = measured_total_current_a(trace)
    density = trace.current_density_ma_cm2
    area = trace.metadata.electrode_area_cm2
    if density is None and total is not None and area is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            density = readonly_array(total * (1000 / area))

    flags = list(trace.qc_flags)
    invalid_potential = ~np.isfinite(trace.potential_v)
    _record_samples(flags, trace, invalid_potential, "INVALID_POTENTIAL", "potential is missing or nonfinite")
    valid_current = np.zeros(trace.potential_v.size, dtype=bool)
    if total is not None:
        valid_current |= np.isfinite(total)
    if density is not None:
        valid_current |= np.isfinite(density)
    _record_samples(flags, trace, ~valid_current, "INVALID_CURRENT", "current is missing or nonfinite")
    if area is not None and trace.current_a is not None and trace.current_density_ma_cm2 is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            density_current = trace.current_density_ma_cm2 * (area / 1000)
            difference = np.abs(trace.current_a - density_current)
            scale = np.maximum(np.abs(trace.current_a), np.abs(density_current))
            tolerance = config.current_consistency_floor_a + config.maximum_current_disagreement_fraction * scale
        comparable = np.isfinite(trace.current_a) & np.isfinite(density_current)
        _record_samples(flags, trace, comparable & (difference > tolerance), "CURRENT_CHANNEL_DISAGREEMENT",
                        "recorded current and area-converted density disagree")
    if np.count_nonzero(~invalid_potential & valid_current) < 2:
        flags.append(QCFlag("INSUFFICIENT_VALID_SAMPLES", "Fewer than two usable potential/current samples",
                            Severity.ERROR))

    duplicates = np.zeros(trace.potential_v.size, dtype=bool)
    break_before = np.zeros_like(duplicates)
    time = trace.time_s
    if time is not None:
        invalid_time = ~np.isfinite(time)
        _record_samples(flags, trace, invalid_time, "INVALID_TIME", "time is missing or nonfinite")
        if np.all(invalid_time):
            flags.append(QCFlag("TIME_CHANNEL_UNAVAILABLE", "No recorded time is usable; voltage order uses acquisition rows"))
    if time is not None and np.any(~invalid_time):
        comparable = ~invalid_time[1:] & ~invalid_time[:-1]
        with np.errstate(invalid="ignore"):
            dt = np.diff(time)
        same_time = comparable & (dt == 0)
        equal = same_time.copy()
        for values in (trace.potential_v, trace.current_a, trace.current_density_ma_cm2, trace.programmed_potential_v):
            if values is not None:
                equal &= (values[:-1] == values[1:]) | (np.isnan(values[:-1]) & np.isnan(values[1:]))
        duplicates[1:] = equal
        reversed_time = np.r_[False, comparable & (dt < 0)]
        conflicting = np.r_[False, same_time & ~equal]
        break_before |= reversed_time | conflicting | invalid_time
        break_before[1:] |= invalid_time[:-1]
        _record_samples(flags, trace, duplicates, "DUPLICATE_SAMPLE", "exact consecutive record at the same time",
                        severity=Severity.INFO)
        _record_samples(flags, trace, reversed_time, "TIME_NOT_MONOTONIC", "time reversed or reset",
                        severity=Severity.ERROR)
        _record_samples(flags, trace, conflicting, "CONFLICTING_TIMESTAMP", "different measurements share a timestamp",
                        severity=Severity.ERROR)
    else:
        identical = np.isfinite(trace.potential_v[1:]) & (trace.potential_v[1:] == trace.potential_v[:-1])
        for values in (trace.current_a, trace.current_density_ma_cm2, trace.programmed_potential_v):
            if values is not None:
                identical &= (values[:-1] == values[1:]) | (np.isnan(values[:-1]) & np.isnan(values[1:]))
        _record_samples(flags, trace, np.r_[False, identical], "POSSIBLE_DUPLICATE_SAMPLE",
                        "identical consecutive measurements without a timestamp; both retained",
                        severity=Severity.INFO)

    return TraceQuality(
        readonly_array(np.flatnonzero(~duplicates), np.int64),
        readonly_array(np.flatnonzero(break_before), np.int64), total, density, tuple(flags),
    )

"""Ohmic-drop compensation on original measured total current."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose

import numpy as np

from .config import IRConfig, ScanConfig
from .models import FloatArray, IRStatus, QCFlag, Severity, TraceData, TraceMetadata, readonly_array
from .validation import measured_total_current_a


@dataclass(frozen=True, slots=True, eq=False)
class IRResult:
    potential_corr_v: FloatArray | None
    remaining_drop_v: FloatArray | None
    remaining_resistance_ohm: float | None
    max_abs_remaining_drop_v: float | None
    qc_flags: tuple[QCFlag, ...]


def remaining_resistance(metadata: TraceMetadata) -> tuple[float | None, QCFlag | None]:
    """Validate compensation metadata without assuming a current waveform."""
    status = metadata.ir_compensation_status
    fraction = metadata.ir_compensation_fraction
    measured = metadata.r_u_ohm
    instrument = metadata.instrument_compensation_ohm
    if status is IRStatus.UNKNOWN:
        return None, QCFlag("IR_COMPENSATION_UNKNOWN", "Instrument compensation of the exported potential is unknown")
    conflict = QCFlag("IR_METADATA_CONFLICT", "Instrument status and compensation amount are inconsistent", Severity.ERROR)
    if status is IRStatus.NONE and (fraction not in (None, 0) or instrument not in (None, 0)):
        return None, conflict
    if status is IRStatus.FULL and fraction not in (None, 1):
        return None, conflict
    if status is IRStatus.PARTIAL and fraction in (0, 1):
        return None, conflict
    if status is IRStatus.PARTIAL and instrument == 0:
        return None, conflict
    if status is IRStatus.PARTIAL and instrument is None and fraction is None:
        return None, QCFlag("IR_FRACTION_MISSING", "Partial compensation has no known equivalent resistance or fraction")
    if status is IRStatus.FULL and instrument is None:
        return 0.0, None
    if measured is None:
        return None, QCFlag("IR_RESISTANCE_MISSING", "Uncompensated solution resistance is unavailable")
    if instrument is None:
        applied_fraction = 0.0 if fraction is None else fraction
        return measured * (1 - applied_fraction), None
    if instrument > measured and not isclose(instrument, measured, rel_tol=1e-12):
        return None, QCFlag(
            "OVERCOMPENSATION_POSSIBLE", "Recorded compensation resistance exceeds the measured solution resistance",
            Severity.ERROR, value=instrument - measured, unit="ohm",
        )
    if status is IRStatus.PARTIAL and instrument >= measured:
        return None, conflict
    if status is IRStatus.FULL:
        return (0.0, None) if isclose(instrument, measured, rel_tol=1e-12) else (None, conflict)
    finding = None
    if fraction is not None and not isclose(instrument, fraction * measured, rel_tol=0.01):
        finding = QCFlag(
            "IR_COMPENSATION_AMOUNT_DISAGREEMENT",
            "The explicit instrument compensation resistance differs from the recorded fraction and is used",
            value=instrument - fraction * measured, unit="ohm",
        )
    return max(0.0, measured - instrument), finding


def apply_ir(trace: TraceData, config: IRConfig | None = None) -> IRResult:
    """Apply only the demonstrably remaining correction and preserve the raw axis."""
    config = IRConfig() if config is None else config
    resistance, finding = remaining_resistance(trace.metadata)
    metadata_flags = () if finding is None else (finding,)
    if resistance is None:
        return IRResult(None, None, None, None, metadata_flags)
    if resistance == 0:
        drop = np.where(np.isfinite(trace.potential_v), 0.0, np.nan)
        return IRResult(trace.potential_v, readonly_array(drop), 0.0, 0.0, metadata_flags)

    current = measured_total_current_a(trace)
    if current is None:
        finding = QCFlag("IR_TOTAL_CURRENT_UNAVAILABLE", "Density-only compensation requires a geometric electrode area")
        return IRResult(None, None, resistance, None, (*metadata_flags, finding))
    with np.errstate(over="ignore", invalid="ignore"):
        drop = current * resistance
        corrected = trace.potential_v - drop
    usable = np.isfinite(corrected) & np.isfinite(drop)
    if not np.any(usable):
        finding = QCFlag("IR_TOTAL_CURRENT_UNAVAILABLE", "No valid current/potential pair supports compensation", Severity.ERROR)
        return IRResult(None, None, resistance, None, (*metadata_flags, finding))
    maximum = float(np.max(np.abs(drop[usable])))
    flags = list(metadata_flags)
    if maximum > config.high_ir_drop_v:
        flags.append(QCFlag("HIGH_IR_DROP", "Maximum absolute remaining ohmic drop exceeds the configured threshold",
                            value=maximum, unit="V"))
    if not np.all(usable):
        flags.append(QCFlag("IR_SAMPLE_UNAVAILABLE", "Some points have no usable current/potential pair for compensation"))
    return IRResult(
        readonly_array(np.where(usable, corrected, np.nan)),
        readonly_array(np.where(usable, drop, np.nan)), resistance, maximum, tuple(flags),
    )


@dataclass(frozen=True, slots=True)
class AxisCheck:
    backtrack_fraction: float
    max_backtrack_v: float
    duplicate_fraction: float
    span_distortion_fraction: float
    severe: bool


def check_corrected_axis(
    raw_v: FloatArray,
    corrected_v: FloatArray,
    direction_sign: int,
    scan: ScanConfig,
    ir: IRConfig,
) -> AxisCheck:
    """Quantify within-branch axis distortions using adjacent acquired samples."""
    epsilon = scan.potential_epsilon_v
    raw_steps = direction_sign * np.diff(raw_v)
    corrected_steps = direction_sign * np.diff(corrected_v)
    comparable = (raw_steps > epsilon) & np.isfinite(corrected_steps)
    numerator = int(np.count_nonzero(comparable))
    if numerator == 0:
        return AxisCheck(0.0, 0.0, 0.0, 0.0, True)
    raw_steps = raw_steps[comparable]
    corrected_steps = corrected_steps[comparable]
    backward = corrected_steps < -epsilon
    duplicate_fraction = float(np.count_nonzero(np.abs(corrected_steps) <= epsilon) / numerator)
    backtrack_fraction = float(np.count_nonzero(backward) / numerator)
    # Track the maximum excursion below the prior extremum over finite runs.
    axis = direction_sign * corrected_v
    usable_indices = np.flatnonzero(np.isfinite(axis))
    splits = np.flatnonzero(np.diff(usable_indices) > 1) + 1
    max_backtrack = max(
        float(np.max(np.maximum.accumulate(axis[run]) - axis[run]))
        for run in np.split(usable_indices, splits) if run.size
    )
    span_distortion = float(abs(np.sum(corrected_steps) - np.sum(raw_steps)) / np.sum(raw_steps))
    severe = (
        backtrack_fraction > ir.maximum_backtrack_fraction
        or max_backtrack > ir.maximum_backtrack_v
        or duplicate_fraction > ir.maximum_duplicate_fraction
        or span_distortion > ir.maximum_span_distortion_fraction
    )
    return AxisCheck(backtrack_fraction, max_backtrack, duplicate_fraction, span_distortion, severe)

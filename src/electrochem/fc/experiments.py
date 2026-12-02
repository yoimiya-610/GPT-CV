"""Admit comparable CV traces independently of their candidate peak outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from unicodedata import normalize

import numpy as np

from electrochem.core import CVInput, CVTrace, Severity
from electrochem.core.validation import same_recorded_trace

from .config import FcConfig
from .cycles import PreparedCV, prepare_cv
from .models import LinearRegression, PeakCandidate, TraceAdmission
from .peaks import detect_candidates


@dataclass(frozen=True, slots=True, eq=False)
class ExperimentTrace:
    trace: CVTrace
    prepared: PreparedCV
    peaks: tuple[PeakCandidate, ...]
    admission: TraceAdmission
    potential_offset_v: float = 0.0


def label(value: str | None) -> str:
    return "" if not value else " ".join(normalize("NFKC", value).casefold().split())


def same_level(left: float | None, right: float | None, tolerance: float) -> bool:
    if left is None or right is None:
        return False
    return abs(left - right) <= tolerance * max(abs(left), abs(right))


def levels(values, measure, *, tolerance: float):
    """Group identical commanded levels (allowing small metadata rounding)."""
    groups = []
    for value in sorted((item for item in values if measure(item) is not None), key=measure):
        level = measure(value)
        if groups and same_level(level, groups[-1][0], tolerance):
            groups[-1][1].append(value)
        else:
            groups.append((level, [value]))
    return tuple((level, tuple(items)) for level, items in groups)


def trace_conditions(main: CVTrace, other: CVTrace, formulation: str, config: FcConfig) -> tuple[str, ...]:
    """Compare acquisition conditions other than deliberately varied dose/rate."""
    left, right = main.trace.metadata, other.trace.metadata
    issues = []
    if main.trace.source.synthetic != other.trace.source.synthetic:
        issues.append("data_origin")
    for name in ("reference_electrode", "electrode_material", "electrode_preparation", "sample_state"):
        a, b = label(getattr(left, name)), label(getattr(right, name))
        if not a or not b or a != b:
            issues.append(name)
    if label(left.reference_scale_id) != label(right.reference_scale_id):
        issues.append("reference_scale_id")
    if any(item.formulation_id and label(item.formulation_id) != label(formulation) for item in (main, other)):
        issues.append("formulation_id")
    if not label(main.solvent_id) or label(main.solvent_id) != label(other.solvent_id):
        issues.append("solvent_id")
    conditions = (
        ("electrode_area_cm2", left.electrode_area_cm2, right.electrode_area_cm2, config.blank_area_tolerance, True),
        ("temperature_k", left.temperature_k, right.temperature_k, config.blank_temperature_tolerance_k, False),
        ("dilution_fraction", main.dilution_fraction, other.dilution_fraction, config.blank_dilution_tolerance, False),
    )
    for name, a, b, tol, relative in conditions:
        if a is None or b is None or abs(a - b) > tol * (max(a, b) if relative else 1):
            issues.append(name)
    if left.scan_rate_v_s is None or right.scan_rate_v_s is None:
        issues.append("scan_rate_v_s")
    return tuple(issues)


def prepare_experiments(
    data: CVInput, primary: CVTrace, prepared: PreparedCV, native: tuple[PeakCandidate, ...],
    blank: PreparedCV | None, blank_eligible: bool, blank_offset_v: float, config: FcConfig,
) -> tuple[ExperimentTrace, ...]:
    """Retain admission reasons even for rejected experimental traces."""
    pool = []
    seen = [(primary.trace_id, primary)]
    items = [item for item in (*data.traces, *data.concentration_series) if item is not primary]
    if data.blank_cv is not None and blank is not None:
        items.append(data.blank_cv)
    primary_usable = prepared.selection.complete and {curve.axis_basis for curve in prepared.curves} == {"ir_corrected"}
    primary_usable &= not any(flag.severity is Severity.ERROR or flag.code == "HIGH_IR_DROP" for flag in prepared.qc_flags)
    pool.append(ExperimentTrace(primary, prepared, native, TraceAdmission(
        primary.trace_id, primary.fc_concentration_mm, primary.trace.metadata.scan_rate_v_s,
        primary.replicate_id or data.replicate_id, primary_usable, () if primary_usable else ("primary_trace_quality",),
    )))
    for item in items:
        if any(item is value for _, value in seen):
            continue
        reasons = list(trace_conditions(primary, item, data.formulation_id, config))
        if any(item.trace_id == previous_id or same_recorded_trace(item.trace, previous.trace) for previous_id, previous in seen):
            reasons.append("duplicate_acquisition_or_trace_id")
        seen.append((item.trace_id, item))
        is_blank = item is data.blank_cv
        offset = blank_offset_v if is_blank and blank_eligible else 0.0
        if is_blank and not blank_eligible:
            reasons.append("blank_not_qualified")
        if is_blank and blank_eligible and data.blank_reference_alignment is not None:
            reasons = [reason for reason in reasons if reason != "reference_scale_id"]
        if not primary_usable:
            reasons.append("primary_trace_quality")
        if not reasons:
            curve = blank if is_blank else prepare_cv(item, config, "spiked", desired_cycle=prepared.selection.cycle_index)
            if not curve.selection.complete or not prepared.selection.complete:
                reasons.append("cycle_quality")
            elif curve.selected.first.direction is not prepared.selected.first.direction:
                reasons.append("sweep_order")
            elif (curve.selection.switch_analysis_v is None or prepared.selection.switch_analysis_v is None
                  or abs(curve.selection.switch_analysis_v + offset - prepared.selection.switch_analysis_v)
                  > config.blank_switch_potential_tolerance_v):
                reasons.append("switching_potential")
            if ({sweep.axis_basis for sweep in curve.curves} != {"ir_corrected"}
                    or any(flag.severity is Severity.ERROR or flag.code == "HIGH_IR_DROP" for flag in curve.qc_flags)):
                reasons.append("verified_ir_axis_or_trace_quality")
        else:
            curve = prepared
        admission = TraceAdmission(item.trace_id, item.fc_concentration_mm, item.trace.metadata.scan_rate_v_s,
                                   item.replicate_id, not reasons, tuple(reasons))
        peaks = detect_candidates(curve.curves, config) if admission.comparable and not is_blank else ()
        pool.append(ExperimentTrace(item, curve, peaks, admission, offset))
    return tuple(pool)


def regress(x, y) -> LinearRegression | None:
    """Ordinary linear fit with exact linear-model leave-one-out residuals."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 2 or x.size != y.size or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None
    centered = x - x.mean()
    xx = float(centered @ centered)
    if xx <= 0:
        return None
    mean = float(y.mean())
    slope = float(centered @ (y - mean) / xx)
    residual = y - mean - slope * centered
    sse = float(residual @ residual)
    sst = float((y - mean) @ (y - mean))
    leverage = 1 / x.size + centered**2 / xx
    loo = (float(np.sqrt(np.mean((residual / (1 - leverage))**2)))
           if x.size >= 3 and np.all(1 - leverage > np.finfo(float).eps) else None)
    return LinearRegression(
        slope, mean - slope * float(x.mean()), 1 - sse / sst if sst > 0 else None,
        float(np.sqrt(sse / x.size)), loo,
        float(np.sqrt(sse / (x.size - 2) / xx)) if x.size > 2 else None, int(x.size),
    )


def match_peak(target: PeakCandidate, peaks: tuple[PeakCandidate, ...], config: FcConfig,
               tolerance_v: float, *, corrected_only: bool = True) -> PeakCandidate | None:
    return min(
        (peak for peak in peaks if peak.direction is target.direction
         and abs(peak.potential_v - target.potential_v) <= tolerance_v
         and (not corrected_only or peak.potential_corr_v is not None)
         and peak.peak_fit is not None and peak.peak_fit.potential_v is not None
         and peak.corrected_current_ma is not None and peak.direction.sign * peak.corrected_current_ma > 0
         and peak.snr is not None and peak.snr >= config.minimum_peak_snr),
        key=lambda peak: (abs(peak.potential_v - target.potential_v), peak.source_index),
        default=None,
    )

"""Supplementary SWV comparison without applying iR to a net-current trace."""

from __future__ import annotations

import numpy as np

from electrochem.core import (
    CVInput, CVTrace, IRStatus, detect_peaks, fit_robust_line, mad_sigma, refine_peak, smooth_and_differentiate,
)
from electrochem.core.ir import remaining_resistance

from .config import FcConfig
from .experiments import label, same_level
from .models import EvidenceState, SWVDiagnostics, SWVEvidence, SWVPeak


def prepare_swv(sample: CVInput, primary: CVTrace, config: FcConfig) -> SWVDiagnostics:
    supplied = sample.swv_data
    if supplied is None:
        return SWVDiagnostics(False, False, None, None, None, None, (), (), ())
    trace = supplied.net_current_trace
    left, right = primary.trace.metadata, trace.metadata
    reasons = []
    if primary.trace.source.synthetic != trace.source.synthetic:
        reasons.append("data_origin")
    for name in ("reference_electrode", "reference_scale_id", "electrode_material"):
        a, b = label(getattr(left, name)), label(getattr(right, name))
        if a != b or not a and name != "reference_scale_id":
            reasons.append(name)
    if (left.temperature_k is None or right.temperature_k is None
            or abs(left.temperature_k - right.temperature_k) > config.blank_temperature_tolerance_k):
        reasons.append("temperature_k")
    if supplied.formulation_id is not None and label(supplied.formulation_id) != label(sample.formulation_id):
        reasons.append("formulation_id")
    if not same_level(supplied.fc_concentration_mm, primary.fc_concentration_mm, config.level_match_relative_tolerance):
        reasons.append("fc_concentration_mm")
    zero_expected = right.ir_compensation_status is IRStatus.FULL or (
        right.ir_compensation_status is IRStatus.NONE and right.r_u_ohm == 0
    )
    residual, ir_finding = remaining_resistance(right)
    if not zero_expected or residual != 0 or ir_finding is not None:
        reasons.append("verified_axis_without_net_current_ir")
        if ir_finding is not None:
            reasons.append(ir_finding.code)
    y = trace.current_ma
    unit = "mA"
    if y is None:
        y, unit = trace.current_density_ma_cm2, "mA/cm²"
    potential = trace.potential_v
    valid = np.isfinite(potential) & np.isfinite(y)
    with np.errstate(invalid="ignore"):
        delta = np.diff(potential)
    directional = delta[np.isfinite(delta) & (np.abs(delta) > config.common.scan.potential_epsilon_v)]
    sign = 1 if not directional.size or np.median(directional) >= 0 else -1
    splits = np.flatnonzero(
        ~valid[:-1] | ~valid[1:] | (sign * delta <= config.common.scan.potential_epsilon_v)
        | (np.abs(delta) > supplied.step_v * config.common.scan.maximum_gap_factor),
    ) + 1
    intervals, peaks = [], []
    edges = np.r_[0, splits, potential.size]
    for start, end in zip(edges[:-1], edges[1:]):
        if end - start < 3 or not np.all(valid[start:end]):
            continue
        x, net = potential[start:end], y[start:end]
        low, high = float(min(x[0], x[-1])), float(max(x[0], x[-1]))
        edge = (high - low) * config.swv_baseline_edge_fraction
        quiet = (x <= low + edge) | (x >= high - edge)
        if np.count_nonzero(quiet) < config.common.signal.peak_fit_minimum_points:
            continue
        baseline = fit_robust_line(x[quiet], net[quiet], config.common.signal)
        corrected = net - baseline.predicted[0] - baseline.slope * (x - x[quiet][0])
        intervals.append((low, high))
        filtered = smooth_and_differentiate(x, corrected, config.common.signal)
        smooth = np.where(np.isfinite(filtered.smooth), filtered.smooth, corrected)
        noise = mad_sigma(corrected - filtered.smooth)
        absolute = config.minimum_peak_prominence_ma if unit == "mA" else config.swv_minimum_prominence_ma_cm2
        threshold = max(absolute, config.minimum_peak_snr * (noise or 0.0))
        for polarity in (1, -1):
            for candidate in detect_peaks(x, smooth, sign=polarity, minimum_prominence=threshold,
                                          minimum_width_v=config.minimum_peak_width_v):
                if polarity * candidate.signal_value < threshold:
                    continue
                fit = refine_peak(x, corrected, candidate.sample_index, config.common.signal, sign=polarity)
                at = candidate.potential_v if fit.potential_v is None else fit.potential_v
                corrected_value = candidate.signal_value if fit.signal_value is None else fit.signal_value
                peaks.append(SWVPeak(
                    at, corrected_value + baseline.intercept + baseline.slope * at,
                    candidate.prominence, candidate.width_v, fit.potential_v is not None, corrected_value,
                ))
    if not intervals:
        reasons.append("continuous_swv_interval_missing")
    return SWVDiagnostics(
        True, not reasons, supplied.frequency_hz, supplied.amplitude_v, supplied.step_v, unit, tuple(intervals),
        tuple(sorted(peaks, key=lambda peak: peak.potential_v)), tuple(reasons),
    )


def evaluate_swv(midpoint: float, diagnostics: SWVDiagnostics, config: FcConfig) -> SWVEvidence:
    if not diagnostics.provided:
        return SWVEvidence(EvidenceState.NOT_PROVIDED, None, None, "No SWV trace was supplied")
    if not diagnostics.compatible:
        return SWVEvidence(EvidenceState.UNUSABLE, None, None, "SWV and CV conditions or voltage scales are unverified")
    margin = config.swv_peak_match_tolerance_v
    if not any(low <= midpoint - margin and midpoint + margin <= high for low, high in diagnostics.coverage_intervals_v):
        return SWVEvidence(EvidenceState.UNUSABLE, None, None, "SWV common coverage does not bracket the CV midpoint")
    choices = sorted((peak for peak in diagnostics.peaks if abs(peak.potential_v - midpoint) <= config.swv_peak_competition_tolerance_v),
                     key=lambda peak: abs(peak.potential_v - midpoint))
    if not choices or abs(choices[0].potential_v - midpoint) > margin:
        return SWVEvidence(EvidenceState.CONTRADICTED, None, None, "Comparable SWV contains no net peak within the midpoint tolerance")
    if len(choices) > 1:
        return SWVEvidence(EvidenceState.UNUSABLE, choices[0], choices[0].potential_v - midpoint, "Multiple SWV peaks compete near the CV midpoint")
    peak = choices[0]
    if not peak.continuous_fit:
        return SWVEvidence(EvidenceState.UNUSABLE, peak, peak.potential_v - midpoint, "The SWV peak is too sparsely sampled")
    return SWVEvidence(EvidenceState.SUPPORTED, peak, peak.potential_v - midpoint, "An isolated net SWV peak agrees with the CV midpoint")

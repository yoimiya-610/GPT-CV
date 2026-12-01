"""Auxiliary estimates compatible with the primary threshold definition."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from electrochem.core import QCFlag, Severity, fit_robust_line, mad_sigma

from .config import ESWConfig
from .events import level_intervals
from .models import (
    DerivativeEvidence, ESWResult, ESWSegment, ExponentialEvidence, LinearFitEvidence,
    SustainedReactionRegion, TangentEvidence,
)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2]))


def _fit_windows(x: np.ndarray, start: int, stop: int, config: ESWConfig) -> set[tuple[int, int]]:
    if stop - start < config.tangent_minimum_points:
        return set()
    minimum = config.tangent_minimum_fit_width_v
    maximum = config.tangent_preferred_fit_width_v
    epsilon = config.common.scan.potential_epsilon_v
    start_x, end_x = x[start], x[stop - 1]
    if end_x - start_x < minimum - epsilon:
        return set()
    seeds = np.searchsorted(x, np.arange(start_x, end_x - minimum + epsilon, minimum / 2))
    windows = {(start, stop)} if end_x - start_x <= maximum + epsilon else set()
    for width in (minimum, maximum):
        for left in (*seeds, int(np.searchsorted(x, end_x - width + epsilon))):
            if not start <= left < stop:
                continue
            right = min(stop, np.searchsorted(x, x[left] + width + epsilon, side="right"))
            if right - left >= config.tangent_minimum_points and x[right - 1] - x[left] >= minimum - epsilon:
                windows.add((left, right))
    return windows


def _tangent(result: ESWResult, segment: ESWSegment, tail: SustainedReactionRegion, threshold: float,
             sigma: float) -> TangentEvidence:
    config = result.analysis_config
    sign = result.direction.sign
    origin = result.diagnostics.scan_origin_v
    baseline = result.diagnostics.selected_baseline
    background_slope = sign * baseline.slope_per_v
    background = LinearFitEvidence(
        baseline.potential_range_v, background_slope, baseline.intercept_at_scan_origin - background_slope * origin,
        baseline.r_squared, baseline.rmse, baseline.n_measured,
    )
    x, smooth, raw = segment.normalized_potential_v, segment.normalized_corrected_smooth, segment.normalized_corrected_raw
    onset = sign * (tail.start_v - origin)
    end = sign * (tail.end_v - origin)
    terminal = (x >= end - config.preferred_tail_width_v / 2) & (x <= end) & np.isfinite(smooth)
    representative = float(np.median(smooth[terminal]))
    eligible = (x >= onset) & (x <= end) & (smooth >= threshold) & np.isfinite(smooth)
    in_band = eligible & (smooth >= config.tangent_current_fraction_low * representative) & (
        smooth <= config.tangent_current_fraction_high * representative
    )
    best_rejected = None
    for mask in (in_band, eligible):
        accepted = []
        for first, stop in _runs(mask):
            for left, right in sorted(_fit_windows(x, first, stop, config)):
                measured = ~segment.interpolated[left:right]
                local_x = x[left:right][measured]
                if local_x.size < config.tangent_minimum_points:
                    continue
                fit = fit_robust_line(local_x, raw[left:right][measured], config.common.signal)
                fitted_span = float(local_x[-1] - local_x[0])
                if fitted_span < config.tangent_minimum_fit_width_v - config.common.scan.potential_epsilon_v:
                    continue
                slope = background_slope + fit.slope
                intercept = baseline.intercept_at_scan_origin + sign * fit.intercept - slope * origin
                evidence = LinearFitEvidence(
                    (origin + sign * float(local_x[0]), origin + sign * float(local_x[-1])),
                    slope, intercept, fit.r_squared, fit.rmse, fit.n_points,
                )
                reasons = []
                if fit.r_squared is None or fit.r_squared < config.tangent_minimum_r_squared:
                    reasons.append("NONLINEAR_OR_FLAT")
                if fit.slope <= 0 or fit.slope * fitted_span <= config.tangent_minimum_slope_snr * sigma:
                    reasons.append("SLOPE_NOT_SUPPORTED")
                elif fit.rmse > config.tangent_maximum_relative_rmse * fit.slope * fitted_span:
                    reasons.append("FIT_RESIDUAL_HIGH")
                intersection = -fit.intercept / fit.slope if fit.slope > 0 else None
                distance = None
                if intersection is not None:
                    distance = max(float(local_x[0]) - intersection, intersection - float(local_x[-1]), 0.0)
                    if distance > config.tangent_maximum_extrapolation_v:
                        reasons.append("EXTRAPOLATION_TOO_FAR")
                    baseline_start = sign * (background.interval_v[0] - origin)
                    if intersection < max(float(x[0]), baseline_start) or intersection > onset + config.tangent_maximum_onset_delay_v:
                        reasons.append("INTERSECTION_OUTSIDE_ONSET_NEIGHBORHOOD")
                candidate = TangentEvidence(
                    background, evidence, None if intersection is None else origin + sign * intersection,
                    distance, tuple(reasons),
                )
                if candidate.valid:
                    accepted.append((fit.slope, fitted_span, fit.r_squared, candidate))
                else:
                    rank = (len(reasons), -(0.0 if fit.r_squared is None else fit.r_squared), -fitted_span)
                    if best_rejected is None or rank < best_rejected[0]:
                        best_rejected = (rank, candidate)
        if accepted:
            return max(accepted, key=lambda item: item[:3])[-1]
    if best_rejected is not None:
        return best_rejected[1]
    return TangentEvidence(background, None, None, None, ("NO_MEASURED_LINEAR_INTERVAL",))


def _derivative(result: ESWResult, segment: ESWSegment, tail: SustainedReactionRegion, threshold: float) -> DerivativeEvidence:
    config = result.analysis_config
    sign = result.direction.sign
    origin = result.diagnostics.scan_origin_v
    x, dy = segment.normalized_potential_v, segment.normalized_first_derivative
    lo, hi = sorted(result.diagnostics.selected_baseline.potential_range_v)
    quiet_samples = []
    for part in result.diagnostics.segments:
        use = (part.potential_v >= lo) & (part.potential_v <= hi) & ~part.interpolated & ~part.filtered.edge_fit
        quiet_samples.extend(part.normalized_first_derivative[use])
    sigma_dy = mad_sigma(quiet_samples)
    level = max(
        config.derivative_minimum_rise_fraction * threshold / config.derivative_minimum_width_v,
        config.derivative_noise_multiplier * (0.0 if sigma_dy is None else sigma_dy),
    )
    onset = sign * (tail.start_v - origin)
    lower = max(float(x[0]), onset - config.derivative_search_before_v)
    upper = min(float(x[-1]), onset + config.derivative_search_after_v)
    previous_ends = [
        sign * (event.end_v - origin) for event in result.reaction_events
        if event.end_v is not None and sign * (event.end_v - tail.start_v) < 0
    ]
    if previous_ends:
        lower = max(lower, max(previous_ends))
    selected = None
    for first, stop in _runs((x >= lower) & (x <= upper) & np.isfinite(dy)):
        local_x, local_dy = x[first:stop], dy[first:stop]
        for interval in level_intervals(local_x, local_dy, level):
            has_crossing = local_dy[0] < level or interval.start > local_x[0]
            sampled = (local_x >= interval.start) & (local_x <= interval.end) & ~segment.interpolated[first:stop]
            if (has_crossing and interval.width >= config.derivative_minimum_width_v
                    and np.count_nonzero(sampled) >= config.minimum_measured_support_points):
                if selected is None or abs(interval.start - onset) < abs(selected.start - onset):
                    selected = interval
    return DerivativeEvidence(
        None if selected is None else origin + sign * selected.start, level, sigma_dy,
        (origin + sign * lower, origin + sign * upper),
        None if selected is None else (origin + sign * selected.start, origin + sign * selected.end),
    )


def _exponential(result: ESWResult, segment: ESWSegment, tail: SustainedReactionRegion, threshold: float,
                 sigma: float) -> ExponentialEvidence:
    config = result.analysis_config
    sign = result.direction.sign
    origin = result.diagnostics.scan_origin_v
    x, y = segment.normalized_potential_v, segment.normalized_corrected_smooth
    start, end = sign * (tail.start_v - origin), sign * (tail.end_v - origin)
    level = max(threshold, config.exponential_noise_multiplier * sigma)
    eligible = (x >= start) & (x <= end) & (y >= level) & np.isfinite(y)
    score = 0.0
    reason = ("INSUFFICIENT_POSITIVE_INTERVAL",)
    best_fit = None
    model_errors = None, None
    widest = 0.0
    for left, right in _runs(eligible):
        measured = ~segment.interpolated[left:right]
        local_x = x[left:right][measured]
        if local_x.size < config.exponential_minimum_points or local_x[-1] - local_x[0] < config.exponential_minimum_width_v:
            continue
        current = y[left:right][measured]
        log_y = np.log10(current)
        fit = fit_robust_line(local_x, log_y, config.common.signal)
        width = float(local_x[-1] - local_x[0])
        slope = sign * fit.slope
        evidence = LinearFitEvidence(
            (origin + sign * float(local_x[0]), origin + sign * float(local_x[-1])), slope,
            fit.intercept - slope * origin, fit.r_squared, fit.rmse, fit.n_points,
        )
        reject = []
        if fit.slope * width < config.exponential_minimum_log10_rise:
            reject.append("INSUFFICIENT_LOG_CURRENT_GROWTH")
        if fit.r_squared is None or fit.r_squared < config.exponential_minimum_r_squared:
            reject.append("LOG_FIT_UNRELIABLE")
        linear = fit_robust_line(local_x, current, config.common.signal)
        with np.errstate(over="ignore", invalid="ignore"):
            exponential_rmse = float(np.sqrt(np.mean((np.power(10.0, fit.predicted) - current)**2)))
        if not np.isfinite(exponential_rmse):
            reject.append("CURRENT_FIT_NONFINITE")
        elif exponential_rmse >= linear.rmse * (1 - config.exponential_minimum_rmse_gain_fraction):
            reject.append("LINEAR_CURRENT_FITS_AS_WELL")
        value = 0.0 if reject else float(np.clip(fit.r_squared, 0, 1) * min(1, width / config.preferred_tail_width_v))
        if value > score or value == score and width > widest:
            best_fit, reason, score, widest = evidence, tuple(reject), value, width
            model_errors = exponential_rmse if np.isfinite(exponential_rmse) else None, linear.rmse
    return ExponentialEvidence(best_fit, score, reason, *model_errors)


def add_auxiliary_estimates(result: ESWResult) -> ESWResult:
    tail = result.diagnostics.reverse_sustained_region
    baseline = result.diagnostics.selected_baseline
    if tail is None or not tail.crossing_observed or baseline is None or not baseline.accepted:
        return result
    segment = result.diagnostics.segments[tail.segment_index]
    threshold = result.threshold_used_ma_cm2 or result.threshold_used_ma
    sigma = baseline.noise_sigma
    tangent = _tangent(result, segment, tail, threshold, sigma)
    derivative = _derivative(result, segment, tail, threshold)
    exponential = _exponential(result, segment, tail, threshold, sigma)
    flags = list(result.qc_flags)
    if not tangent.valid:
        flags.append(QCFlag("TANGENT_FIT_FAILED", "No acceptable linear reaction tangent and intersection were found",
                            Severity.INFO))
    if derivative.onset_v is None:
        flags.append(QCFlag("DERIVATIVE_ONSET_UNAVAILABLE", "No sustained derivative crossing is supported near the boundary",
                            Severity.INFO))
    return replace(
        result, tangent_onset_v=tangent.intersection_v if tangent.valid else None,
        derivative_onset_v=derivative.onset_v, exponential_growth_score=exponential.growth_score, qc_flags=tuple(flags),
        diagnostics=replace(result.diagnostics, tangent=tangent, derivative=derivative, exponential=exponential),
    )

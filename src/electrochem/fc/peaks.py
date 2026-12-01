"""Detect local extrema and refine peak positions on original measurement rows."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from electrochem.core import QCFlag, Severity, detect_peaks, mad_sigma, refine_peak, smooth_and_differentiate
from electrochem.core.signal import PeakFeature

from .baseline import evaluate_baseline, fit_baselines
from .config import FcConfig
from .models import FcCurve, PeakBaseline, PeakCandidate


def _local_fit(curve: FcCurve, values: np.ndarray, seed: int, config: FcConfig, *, raw_axis: bool = False,
               factor: float = 1.0):
    options = replace(config.common.signal, peak_top_fraction=config.peak_top_fraction,
                      peak_fit_maximum_width_v=config.common.signal.peak_fit_maximum_width_v * factor)
    axis = curve.potential_raw_v if raw_axis else curve.potential_v
    half_width = options.peak_fit_maximum_width_v / 2
    # Locality is determined on the active analysis axis; the raw fit uses only
    # the corresponding measured rows from that same neighborhood.
    distance = np.abs(curve.potential_v - curve.potential_v[seed])
    rows = np.flatnonzero((distance <= half_width) & ~curve.interpolated)
    if rows.size < options.peak_fit_minimum_points:
        return None
    anchor = int(np.argmin(np.abs(rows - seed)))
    if anchor == 0 or anchor == rows.size - 1:
        return None
    if not np.all(curve.direction.sign * np.diff(axis[rows]) > config.common.scan.potential_epsilon_v):
        return None
    fit = refine_peak(axis[rows], values[rows], anchor, options, sign=curve.direction.sign)
    return replace(fit, sample_index=int(curve.source_indices[rows[anchor]]))


def _half_peak(
    potential: np.ndarray, oriented: np.ndarray, peak_index: int, peak_v: float, height: float, lower_index: int,
) -> tuple[float | None, float | None, float | None]:
    if height <= 0 or lower_index >= peak_index:
        return None, None, None
    target = height / 2
    upstream = np.flatnonzero((oriented[lower_index:peak_index] <= target) & (oriented[lower_index + 1:peak_index + 1] > target))
    if not upstream.size:
        return None, None, None
    i = int(lower_index + upstream[-1])
    first = float(potential[i] + (target - oriented[i]) * (potential[i + 1] - potential[i]) / (oriented[i + 1] - oriented[i]))
    first_width = abs(peak_v - first)
    downstream = np.flatnonzero((oriented[peak_index:-1] > target) & (oriented[peak_index + 1:] <= target))
    symmetry = None
    if downstream.size:
        j = int(peak_index + downstream[0])
        second = float(potential[j] + (target - oriented[j]) * (potential[j + 1] - potential[j]) / (oriented[j + 1] - oriented[j]))
        if first_width > 0:
            symmetry = abs(second - peak_v) / first_width
    return first, first_width, symmetry


def _feature_seed(curve: FcCurve, feature: PeakFeature, corrected_smooth: np.ndarray,
                  previous: PeakFeature | None, following: PeakFeature | None, config: FcConfig) -> int:
    sign = curve.direction.sign
    x = sign * curve.potential_v
    center = x[feature.sample_index]
    lower = center - config.peak_match_tolerance_v
    upper = center + config.peak_match_tolerance_v
    if previous is not None:
        lower = max(lower, (x[previous.sample_index] + center) / 2)
    if following is not None:
        upper = min(upper, (x[following.sample_index] + center) / 2)
    measured = np.flatnonzero((x >= lower) & (x <= upper) & ~curve.interpolated)
    if not measured.size:
        return feature.sample_index
    return int(measured[np.argmax(sign * corrected_smooth[measured])])


def _shape_overlap(
    curve: FcCurve, feature: PeakFeature, previous: PeakFeature | None, following: PeakFeature | None,
    config: FcConfig,
) -> bool:
    sign = curve.direction.sign
    oriented = sign * curve.current_ma
    for adjacent in (previous, following):
        if adjacent is None:
            continue
        left, right = sorted((adjacent.sample_index, feature.sample_index))
        spacing = abs(adjacent.potential_v - feature.potential_v)
        common_width = config.peak_overlap_width_fraction * (adjacent.width_v + feature.width_v)
        dip = min(oriented[left], oriented[right]) - float(np.min(oriented[left:right + 1]))
        if spacing < common_width and dip < min(adjacent.prominence, feature.prominence):
            return True
        if spacing < min(common_width, config.peak_merge_tolerance_v * 2):
            return True
    return False


def _build_peak(
    curve: FcCurve,
    feature: PeakFeature,
    smoothed: np.ndarray,
    filter_valid: np.ndarray,
    noise: float,
    previous: PeakFeature | None,
    following: PeakFeature | None,
    config: FcConfig,
) -> PeakCandidate:
    sign = curve.direction.sign
    left_limit = None if previous is None else sign * previous.right_width_potential_v
    baseline = fit_baselines(curve, feature, left_limit, config)
    model = baseline.selected
    flags = []
    fit = raw_fit = sensitivity = height_sensitivity = position_sensitivity = None
    half_e = half_width = symmetry = current = snr = None
    seed = feature.sample_index
    overlap = _shape_overlap(curve, feature, previous, following, config)
    if overlap:
        flags.append(QCFlag("PEAK_OVERLAP", "Neighboring extrema share the apparent peak interval"))
    if model is None:
        flags.append(QCFlag("BASELINE_FIT_FAILED", "No supportable pre-peak background interval or model"))
    else:
        background = evaluate_baseline(model, curve)
        corrected = curve.current_ma - background
        corrected_smooth = smoothed - background
        seed = _feature_seed(curve, feature, corrected_smooth, previous, following, config)
        fit = _local_fit(curve, corrected, seed, config)
        raw_fit = _local_fit(curve, corrected, seed, config, raw_axis=True)
        center_v = curve.potential_v[seed] if fit is None or fit.potential_v is None else fit.potential_v
        current = float(corrected[seed]) if fit is None or fit.signal_value is None else fit.signal_value
        snr = sign * current / max(noise, model.noise_sigma_ma, config.minimum_noise_sigma_ma)
        if fit is not None and fit.potential_v is not None:
            position_checks = []
            for factor in config.peak_fit_window_factors:
                alternative = _local_fit(curve, corrected, seed, config, factor=factor)
                if alternative is not None and alternative.potential_v is not None:
                    position_checks.append(abs(alternative.potential_v - fit.potential_v))
            sensitivity = max(position_checks, default=None)
            if sensitivity is not None and sensitivity > config.peak_fit_maximum_sensitivity_v:
                flags.append(QCFlag("PEAK_FIT_WINDOW_SENSITIVE", "Peak location changes with the near-top fit width",
                                    value=sensitivity, unit="V"))
        alternative_heights = []
        alternative_positions = []
        for alternative in baseline.models:
            if alternative == model or alternative.rmse_ma > (
                model.rmse_ma * (1 + config.baseline_competing_rmse_fraction) + max(noise, config.minimum_noise_sigma_ma)
            ):
                continue
            alternative_y = curve.current_ma - evaluate_baseline(alternative, curve)
            alternative_heights.append(abs(float(alternative_y[seed] - corrected[seed])))
            alt_fit = _local_fit(curve, alternative_y, seed, config)
            if alt_fit is not None and alt_fit.potential_v is not None:
                alternative_positions.append(abs(alt_fit.potential_v - center_v))
        height_sensitivity = max(alternative_heights, default=None)
        position_sensitivity = max(alternative_positions, default=None)
        if ((height_sensitivity is not None and height_sensitivity > config.baseline_height_sensitivity_fraction * abs(current))
                or (position_sensitivity is not None and position_sensitivity > config.baseline_position_sensitivity_v)):
            flags.append(QCFlag("BASELINE_MODEL_SENSITIVE", "Plausible baselines give materially different peak height or location"))
        if not overlap and not any(flag.code == "BASELINE_MODEL_SENSITIVE" for flag in flags):
            minimum_index = 0 if previous is None else previous.sample_index
            half_e, half_width, symmetry = _half_peak(
                curve.potential_v, sign * corrected_smooth, seed, float(center_v), sign * current, minimum_index,
            )
    if fit is None or fit.potential_v is None:
        flags.append(QCFlag("PEAK_REFINEMENT_FAILED", "Continuous peak position is unsupported; keeping a discrete candidate"))
    if not filter_valid[seed]:
        flags.append(QCFlag("FC_FILTER_INSUFFICIENT_SUPPORT", "Candidate is sampled too sparsely for the configured filter width",
                            Severity.INFO))
    if not np.isfinite(curve.total_current_ma[seed]) or curve.interpolated[seed]:
        flags.append(QCFlag("FC_INTERPOLATED_PEAK_SAMPLE", "The peak anchor lacks independent measurements in its source signals"))
    potential_v = float(curve.potential_v[seed]) if fit is None or fit.potential_v is None else fit.potential_v
    measured_total = None
    if np.isfinite(curve.total_current_ma[seed]) and not curve.interpolated[seed]:
        measured = np.interp(sign * potential_v, sign * curve.potential_v, curve.total_current_ma)
        if np.isfinite(measured):
            measured_total = float(measured)
    if raw_fit is not None and raw_fit.potential_v is not None:
        raw_v = raw_fit.potential_v
    else:
        raw_v = float(np.interp(sign * potential_v, sign * curve.potential_v, curve.potential_raw_v))
        if fit is not None and fit.potential_v is not None and curve.axis_basis == "ir_corrected":
            flags.append(QCFlag("FC_RAW_PEAK_MAPPED", "Raw potential is mapped from the same peak sample neighborhood",
                                Severity.INFO))
    return PeakCandidate(
        f"{curve.curve_id}@{int(curve.source_indices[feature.sample_index])}",
        curve.curve_id, curve.direction, curve.branch_index, int(curve.source_indices[seed]), potential_v, raw_v,
        potential_v if curve.axis_basis == "ir_corrected" else None, measured_total, current,
        feature.prominence, feature.width_v, half_e, half_width, symmetry,
        None if snr is None else float(snr), overlap,
        PeakBaseline(model, tuple(item for item in baseline.models if item != model), height_sensitivity, position_sensitivity),
        fit, raw_fit, sensitivity, (curve.role,), curve.role == "difference", tuple(flags),
    )


def peaks_for_curve(curve: FcCurve, config: FcConfig) -> tuple[PeakCandidate, ...]:
    filtered = smooth_and_differentiate(curve.potential_v, curve.current_ma, config.common.signal)
    valid = np.isfinite(filtered.smooth)
    smoothed = np.where(valid, filtered.smooth, curve.current_ma)
    residual = curve.current_ma - filtered.smooth
    noise = mad_sigma(residual)
    if noise is None:
        second = mad_sigma(np.diff(curve.current_ma, n=2))
        noise = 0.0 if second is None else second / np.sqrt(6)
    prominence = max(config.minimum_peak_prominence_ma, config.minimum_peak_snr * noise)
    native = detect_peaks(
        curve.potential_v, smoothed, sign=curve.direction.sign,
        minimum_prominence=prominence,
        minimum_width_v=config.minimum_peak_width_v,
    )
    features = sorted(
        (*((feature, False) for feature in native),
         *((feature, True) for feature in _detrended_proposals(curve, smoothed, native, prominence, config))),
        key=lambda item: item[0].sample_index,
    )
    peaks = []
    for index, (feature, detrended) in enumerate(features):
        peak = _build_peak(curve, feature, smoothed, valid, noise,
                           None if index == 0 else features[index - 1][0],
                           None if index + 1 == len(features) else features[index + 1][0], config)
        if detrended:
            if (peak.peak_fit is None or peak.peak_fit.potential_v is None
                    or peak.snr is None or peak.snr < config.minimum_peak_snr):
                continue
            peak = replace(peak, proposal="local_detrending")
        peaks.append(peak)
    return tuple(peaks)


def _detrended_proposals(curve: FcCurve, signal: np.ndarray, native: tuple[PeakFeature, ...],
                         prominence: float, config: FcConfig) -> tuple[PeakFeature, ...]:
    """Propose masked peaks from a symmetric local chord, then refit on raw points."""
    sign = curve.direction.sign
    x = sign * curve.potential_v
    radius = config.detrended_peak_window_v / 2
    inside = (x >= x[0] + radius) & (x <= x[-1] - radius)
    indices = np.flatnonzero(inside)
    if indices.size < 3:
        return ()
    coordinate = x[indices]
    chord = (np.interp(coordinate - radius, x, signal) + np.interp(coordinate + radius, x, signal)) / 2
    local = detect_peaks(curve.potential_v[indices], signal[indices] - chord, sign=sign,
                         minimum_prominence=prominence * config.detrended_peak_prominence_multiplier,
                         minimum_width_v=config.minimum_peak_width_v)
    return tuple(
        replace(peak, sample_index=int(indices[peak.sample_index]))
        for peak in local
        if x[indices[peak.sample_index]] - coordinate[0] >= config.minimum_peak_width_v
        and coordinate[-1] - x[indices[peak.sample_index]] >= config.minimum_peak_width_v
        and all(abs(peak.potential_v - existing.potential_v) > config.peak_match_tolerance_v for existing in native)
    )


def detect_candidates(curves: tuple[FcCurve, ...], config: FcConfig) -> tuple[PeakCandidate, ...]:
    return tuple(peak for curve in curves for peak in peaks_for_curve(curve, config))


def exported_axis_candidates(
    curves: tuple[FcCurve, ...], native: tuple[PeakCandidate, ...], config: FcConfig,
) -> tuple[PeakCandidate, ...]:
    """Audit exported-axis detections without pairing peaks across two axes."""
    results = []
    epsilon = config.common.scan.potential_epsilon_v
    for curve in curves:
        if np.array_equal(curve.potential_v, curve.potential_raw_v):
            results.extend(peak for peak in native if peak.curve_id == curve.curve_id)
            continue
        raw = curve.potential_raw_v
        dir_steps = curve.direction.sign * np.diff(raw)
        breaks = np.r_[0, np.flatnonzero(~np.isfinite(dir_steps) | (dir_steps <= epsilon)) + 1, raw.size]
        for start, stop in zip(breaks[:-1], breaks[1:]):
            if stop - start < 3 or not np.all(np.isfinite(raw[start:stop])):
                continue
            interval = slice(start, stop)
            exported = replace(
                curve, curve_id=f"exported/{curve.curve_id}/{start}", axis_basis="exported",
                source_indices=curve.source_indices[interval], interpolated=curve.interpolated[interval],
                potential_v=raw[interval], potential_raw_v=raw[interval], current_ma=curve.current_ma[interval],
                total_current_ma=curve.total_current_ma[interval],
                elapsed_from_switch_s=None if curve.elapsed_from_switch_s is None else curve.elapsed_from_switch_s[interval],
            )
            results.extend(peaks_for_curve(exported, config))
    return tuple(results)


def merge_spike_candidates(
    native: tuple[PeakCandidate, ...], net: tuple[PeakCandidate, ...], blank: tuple[PeakCandidate, ...],
    *, eligible: bool, blank_offset: float, config: FcConfig,
) -> tuple[PeakCandidate, ...]:
    """Unify only cross-method duplicates. Keep distinct native maxima."""
    combined = list(native)
    for differential in net:
        alternatives = [
            (abs(peak.potential_v - differential.potential_v), index, peak)
            for index, peak in enumerate(combined)
            if peak.direction is differential.direction
            and peak.branch_index == differential.branch_index
            and abs(peak.potential_v - differential.potential_v) <= config.peak_merge_tolerance_v
        ]
        if not alternatives:
            combined.append(differential)
            continue
        _, index, spike = min(alternatives, key=lambda item: item[:2])
        near_blank = any(
            peak.direction is differential.direction and abs(peak.potential_v + blank_offset - differential.potential_v)
            <= config.peak_match_tolerance_v for peak in blank
        )
        prefer_diff = (eligible and differential.peak_fit is not None and differential.peak_fit.potential_v is not None
                       and (near_blank or spike.peak_fit is None or spike.peak_fit.potential_v is None))
        chosen = differential if prefer_diff else spike
        combined[index] = replace(chosen, detected_on=tuple(dict.fromkeys((*spike.detected_on, "difference"))),
                                  is_differential_only=spike.is_differential_only)
    return tuple(combined)

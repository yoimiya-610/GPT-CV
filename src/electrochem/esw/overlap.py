"""Test the stability of a threshold onset against possible peak-wall overlap."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from electrochem.core import QCFlag, Severity, detect_peaks

from .events import Observation, reverse_tail
from .models import ESWResult, ESWStatus, OverlapEvidence


def _shoulders(x, y, first, second, onset, threshold, sigma, config) -> tuple[float, ...]:
    width = config.overlap_shoulder_window_v
    eligible = (
        (x >= onset) & (x <= onset + config.overlap_lookahead_v)
        & (y >= threshold) & np.isfinite(second) & np.isfinite(first)
    )
    region = np.flatnonzero(eligible)
    if region.size < 3:
        return ()
    # A dip in the first derivative followed by renewed growth, with current
    # still above threshold, is more specific than a curvature extremum alone.
    prominence = config.overlap_minimum_curvature_snr * max(sigma, threshold * config.peak_prominence_threshold_fraction) / width**2
    centers = []
    for run in np.split(region, np.flatnonzero(np.diff(region) > 1) + 1):
        curvature_peaks = detect_peaks(x[run], second[run], sign=-1, minimum_prominence=prominence,
                                      minimum_width_v=config.peak_minimum_width_v)
        for peak in curvature_peaks:
            center = peak.potential_v
            left = first[(x >= center - width) & (x < center) & np.isfinite(first)]
            dip = first[(x >= center) & (x <= center + width / 2) & np.isfinite(first)]
            right = first[(x > center + width / 2) & (x <= center + width) & np.isfinite(first)]
            if not left.size or not dip.size or not right.size:
                continue
            floor = max(threshold / width * config.derivative_minimum_rise_fraction,
                        float(np.max(left)) * config.overlap_minimum_slope_drop_fraction)
            trough = float(np.min(dip))
            if min(float(np.max(left)), float(np.max(right))) - trough >= floor:
                centers.append(center)
    return tuple(centers)


def check_peak_wall_overlap(result: ESWResult) -> ESWResult:
    region = result.diagnostics.reverse_sustained_region
    if region is None or not region.crossing_observed:
        return result
    cfg = result.analysis_config
    threshold = result.threshold_used_ma_cm2 or result.threshold_used_ma
    sign = result.direction.sign
    origin = result.diagnostics.scan_origin_v
    segment = result.diagnostics.segments[region.segment_index]
    onset = sign * (region.start_v - origin)
    end = sign * (region.end_v - origin)
    x_all, y_all = segment.normalized_potential_v, segment.normalized_corrected_smooth
    last = np.searchsorted(x_all, end + cfg.common.scan.potential_epsilon_v, side="right")
    unsupported = np.flatnonzero(~np.isfinite(y_all[:last]))
    first = int(unsupported[-1]) + 1 if unsupported.size else 0
    span = slice(first, last)
    x, y = x_all[span], y_all[span]
    if x.size < 3 or onset < x[0]:
        return result
    peaks = [
        (sign * (peak.e_peak_v - origin), peak.peak_width_v)
        for event in result.reaction_events if event.segment_index == region.segment_index
        for peak in event.peaks if onset <= sign * (peak.e_peak_v - origin) <= end
    ]
    shoulders = _shoulders(
        x, y, segment.normalized_first_derivative[span], segment.normalized_second_derivative[span],
        onset, threshold, result.diagnostics.selected_baseline.noise_sigma, cfg,
    )
    neighborhoods = [(center, width, True) for center, width in peaks]
    neighborhoods.extend(
        (center, cfg.overlap_shoulder_window_v, False) for center in shoulders
        if all(abs(center - peak_center) > max(width, cfg.peak_minimum_width_v) for peak_center, width in peaks)
    )
    alternatives = []
    limits = [onset]
    severe = False
    risk = 0.0
    for center, width, resolved in neighborhoods:
        radius = max(cfg.overlap_shoulder_window_v, cfg.overlap_peak_width_multiplier * width)
        left = max(0, np.searchsorted(x, center - radius, side="right") - 1)
        right = min(x.size - 1, np.searchsorted(x, center + radius))
        if right - left < 2:
            continue
        near_onset = center - onset <= cfg.overlap_lookahead_v and x[left] <= onset + cfg.overlap_shoulder_window_v
        risk = max(risk, 0.5 if near_onset else 0.25)
        if not near_onset:
            continue
        altered = y.copy()
        bridge = np.interp(x[left:right + 1], x[[left, right]], y[[left, right]])
        # Removal is a sensitivity test. Never increase a measured valley or
        # report the altered current as a separated chemical contribution.
        altered[left:right + 1] = np.minimum(altered[left:right + 1], bridge)
        observation = Observation(
            region.segment_index, x, altered, segment.normalized_corrected_raw[span],
            segment.current_signal[span], segment.source_indices[span], segment.interpolated[span],
        )
        alternate = reverse_tail(observation, threshold, cfg)
        if alternate is not None and alternate.crossing_observed:
            shift = abs(alternate.start_x - onset)
            limits.append(alternate.start_x)
            alternatives.append(origin + sign * alternate.start_x)
            risk = max(risk, min(1.0, shift / cfg.overlap_severe_shift_v))
            severe |= shift >= cfg.overlap_severe_shift_v
        elif resolved and np.any(altered[left:right + 1] < threshold):
            limits.append(float(x[right]))
            risk = 1.0
            severe = True

    if not neighborhoods:
        return result
    limits_v = tuple(sorted(origin + sign * value for value in limits))
    evidence = OverlapEvidence(
        tuple(origin + sign * center for center, _ in peaks),
        tuple(origin + sign * center for center in shoulders), tuple(alternatives),
        (limits_v[0], limits_v[-1]) if len(limits_v) > 1 else None,
        max((abs(value - onset) for value in limits[1:]), default=None),
        float(risk), bool(severe),
    )
    flags = list(result.qc_flags)
    if not any(flag.code == "PEAK_WALL_OVERLAP" for flag in flags):
        flags.append(QCFlag("PEAK_WALL_OVERLAP", "A local peak or derivative shoulder overlaps the terminal reaction"))
    withholding = evidence.severe and result.onset_potential_v is not None
    if evidence.severe:
        flags.append(QCFlag("PEAK_WALL_OVERLAP_SEVERE", "Plausible suppression of the peak changes the sustained boundary",
                            Severity.ERROR, value=evidence.sensitivity_v, unit="V"))
    return replace(
        result, qc_flags=tuple(flags), status=ESWStatus.REVIEW if withholding else result.status,
        onset_potential_v=None if withholding else result.onset_potential_v,
        sustained_reaction_region=None if withholding else result.sustained_reaction_region,
        diagnostics=replace(result.diagnostics, overlap=evidence),
    )

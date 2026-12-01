"""Measured concentration response on common branch grids and candidate peaks."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from electrochem.core import Direction, QCFlag, detect_peaks
from electrochem.core.models import readonly_array

from .config import FcConfig
from .experiments import ExperimentTrace, levels, match_peak, regress, same_level
from .models import ConcentrationBranchFit, ConcentrationEvidence, ConcentrationPoint, ConcentrationProfile, EvidenceState, PeakCandidate
from .peaks import peaks_for_curve


def concentration_groups(pool: tuple[ExperimentTrace, ...], config: FcConfig):
    primary = pool[0]
    eligible = [
        item for item in pool if item.admission.comparable and item.admission.concentration_mm is not None
        and same_level(item.admission.scan_rate_v_s, primary.admission.scan_rate_v_s, config.blank_scan_rate_tolerance)
    ]
    return levels(eligible, lambda item: item.admission.concentration_mm, tolerance=config.level_match_relative_tolerance)


def _candidate_grid(primary, groups, direction: Direction, config: FcConfig):
    sign = direction.sign
    best = None
    for template in primary.prepared.curves:
        if template.direction is not direction:
            continue
        origin_grid = sign * template.potential_v
        lower, upper = origin_grid[0], origin_grid[-1]
        traces = []
        for _, members in groups:
            selected = []
            for item in members:
                offset = item.potential_offset_v
                curve = max(
                    (part for part in item.prepared.curves if part.direction is direction),
                    key=lambda part: min(sign * (part.potential_v[-1] + offset), upper)
                    - max(sign * (part.potential_v[0] + offset), lower),
                    default=None,
                )
                if curve is not None:
                    lower = max(lower, sign * (curve.potential_v[0] + offset))
                    upper = min(upper, sign * (curve.potential_v[-1] + offset))
                    selected.append((curve, offset))
            traces.append(tuple(selected) if len(selected) == len(members) else ())
        use = (origin_grid >= lower) & (origin_grid <= upper) & ~template.interpolated
        n = int(np.count_nonzero(use))
        if (n >= config.blank_minimum_points and upper - lower >= config.blank_minimum_common_width_v
                and all(traces) and (best is None or n > best[0])):
            best = n, template, use, tuple(traces)
    return None if best is None else best[1:]


def _profile(primary: ExperimentTrace, groups, direction: Direction, config: FcConfig):
    common = _candidate_grid(primary, groups, direction, config)
    if common is None:
        return None
    template, use, traces = common
    sign = direction.sign
    grid = sign * template.potential_v[use]
    concentrations = np.array([level for level, _ in groups])
    observed = []
    for curves in traces:
        values = [np.interp(grid, sign * (curve.potential_v + offset), curve.current_ma) for curve, offset in curves]
        observed.append(np.mean(values, axis=0))
    observed = np.asarray(observed)
    centered = concentrations - concentrations.mean()
    mean = observed.mean(axis=0)
    slope = (centered @ (observed - mean)) / (centered @ centered)
    offset = mean - slope * concentrations.mean()
    sse = np.sum((observed - mean - centered[:, None] * slope)**2, axis=0)
    sst = np.sum((observed - mean)**2, axis=0)
    r2 = 1 - np.divide(sse, sst, out=np.full_like(sst, np.nan), where=sst > 0)
    dose = primary.admission.concentration_mm
    amplitude = max(concentrations) if dose is None or dose <= 0 else dose
    measured = template.current_ma[use]
    provenance = replace(
        template, curve_id=f"concentration/{template.curve_id}", role="concentration_response",
        source_indices=readonly_array(template.source_indices[use], np.int64),
        interpolated=readonly_array(template.interpolated[use], np.bool_), potential_v=readonly_array(template.potential_v[use]),
        potential_raw_v=readonly_array(template.potential_raw_v[use]), total_current_ma=readonly_array(template.total_current_ma[use]),
        current_ma=readonly_array(slope * amplitude),
        elapsed_from_switch_s=None if template.elapsed_from_switch_s is None else readonly_array(template.elapsed_from_switch_s[use]),
    )
    # The response curve localizes the process. A separately refitted measured
    # primary residual is required before any new peak enters the candidate list.
    response = peaks_for_curve(provenance, config)
    assisted = peaks_for_curve(replace(provenance, curve_id=f"assisted/{template.curve_id}",
                                      current_ma=readonly_array(measured - offset)), config)
    assisted = tuple(peak for peak in assisted if match_peak(peak, response, config, config.peak_match_tolerance_v) is not None)
    profile = ConcentrationProfile(
        direction, readonly_array(template.potential_v[use]), tuple(float(item) for item in concentrations),
        tuple(tuple(item.trace.trace_id for item in members) for _, members in groups),
        tuple(readonly_array(row) for row in observed), readonly_array(offset), readonly_array(slope),
        readonly_array(np.sqrt(sse / concentrations.size)), readonly_array(r2), response,
    )
    return profile, assisted


def build_profiles(pool: tuple[ExperimentTrace, ...], config: FcConfig):
    groups = concentration_groups(pool, config)
    amounts = [amount for amount, _ in groups]
    if (len(amounts) < config.minimum_concentration_levels
            or sum(amount > 0 for amount in amounts) < config.minimum_nonzero_concentration_levels
            or max(amounts) - min(amounts) < config.minimum_concentration_span_mm):
        return groups, (), ()
    profiles, assisted = [], []
    for direction in Direction:
        fit = _profile(pool[0], groups, direction, config)
        if fit is not None:
            profile, additions = fit
            profiles.append(profile)
            assisted.extend(additions)
    return groups, tuple(profiles), tuple(assisted)


def merge_concentration_peaks(native, assisted, config: FcConfig):
    result = list(native)
    for feature in assisted:
        compatible = [(abs(peak.potential_v - feature.potential_v), i) for i, peak in enumerate(result)
                      if peak.direction is feature.direction and peak.branch_index == feature.branch_index
                      and abs(peak.potential_v - feature.potential_v) <= config.peak_merge_tolerance_v]
        if not compatible:
            result.append(feature)
            continue
        _, index = min(compatible)
        old = result[index]
        if old.overlap or old.peak_fit is None or old.peak_fit.potential_v is None or any(
            item.code == "BASELINE_MODEL_SENSITIVE" for item in old.qc_flags
        ):
            result[index] = replace(feature, detected_on=tuple(dict.fromkeys((*old.detected_on, *feature.detected_on))))
        else:
            result[index] = replace(old, detected_on=tuple(dict.fromkeys((*old.detected_on, *feature.detected_on))))
    return tuple(result)


def _branch_fit(
    target: PeakCandidate, profile: ConcentrationProfile, groups, config: FcConfig,
) -> ConcentrationBranchFit:
    sign = target.direction.sign
    response = match_peak(target, profile.response_peaks, config, config.peak_match_tolerance_v)
    points = []
    raw_peaks = []
    for amount, members in groups:
        peaks = [match_peak(target, item.peaks, config, config.concentration_peak_stability_v) for item in members]
        peaks = [peak for peak in peaks if peak is not None]
        currents = [peak.corrected_current_ma for peak in peaks]
        positions = [peak.potential_v for peak in peaks]
        widths = [peak.half_peak_width_v for peak in peaks if peak.half_peak_width_v is not None]
        points.append(ConcentrationPoint(
            amount, tuple(member.trace.trace_id for member in members), float(np.mean(currents)) if currents else None,
            float(np.mean(positions)) if positions else None, float(np.mean(widths)) if widths else None,
        ))
        if amount > 0:
            raw_peaks.extend(positions)
    measured = [point for point in points if point.peak_current_ma is not None]
    peak_fit = regress([point.concentration_mm for point in measured], [point.peak_current_ma for point in measured])
    spans = max(raw_peaks) - min(raw_peaks) if raw_peaks else None
    shape = [point.half_peak_width_v for point in measured if point.half_peak_width_v is not None and point.concentration_mm > 0]
    shape_change = (max(shape) - min(shape)) / float(np.median(shape)) if len(shape) > 1 and np.median(shape) > 0 else None
    reasons = []
    unavailable = conflict = matrix_interaction = False
    fixed = None
    if response is None:
        reasons.append("No adequately measured signed concentration-response peak at the candidate site")
    location = target.potential_v if response is None else response.potential_v
    axis = sign * profile.potential_v
    position = sign * location
    if not axis[0] < position < axis[-1]:
        reasons.append("The candidate lies outside the measured common concentration interval")
        unavailable = True
    else:
        currents = [float(np.interp(position, axis, current)) for current in profile.current_by_concentration_ma]
        fixed = regress(profile.concentrations_mm, currents)
        span = profile.concentrations_mm[-1] - profile.concentrations_mm[0]
        if fixed is not None:
            conflict = response is None
            gain = sign * fixed.slope * span
            if gain < config.concentration_minimum_response_ma or fixed.r_squared is None or fixed.r_squared < config.concentration_minimum_r_squared:
                reasons.append("The measured current does not give a significant correctly signed concentration trend")
                conflict = True
            if gain > 0 and fixed.rmse > gain * config.concentration_maximum_residual_fraction:
                reasons.append("The concentration residual is large relative to the dose response")
                conflict = True
            if response is not None:
                response_current = profile.slope_ma_per_mm * span
                opposite = detect_peaks(
                    profile.potential_v, response_current, sign=-sign,
                    minimum_prominence=max(config.concentration_minimum_response_ma, gain * config.blank_artifact_balance_fraction),
                    minimum_width_v=config.minimum_peak_width_v,
                )
                if any(abs(peak.potential_v - location) <= config.blank_artifact_match_v for peak in opposite):
                    reasons.append("Opposite-sign concentration lobes suggest peak displacement or matrix interaction")
                    matrix_interaction = True
        else:
            unavailable = True
    if len([point for point in measured if point.concentration_mm > 0]) < config.minimum_nonzero_concentration_levels:
        reasons.append("Active peaks are not resolved at enough nonzero measured doses")
        unavailable = True
    if spans is not None and spans > config.concentration_peak_stability_v:
        reasons.append("Matched peak position depends on concentration")
        matrix_interaction = True
    if shape_change is not None and shape_change > config.concentration_maximum_shape_change_fraction:
        reasons.append("Matched peak shape changes substantially with concentration")
        matrix_interaction = True
    if peak_fit is not None and peak_fit.n_levels >= config.minimum_concentration_levels and (
        sign * peak_fit.slope <= 0 or peak_fit.r_squared is None or peak_fit.r_squared < config.concentration_minimum_r_squared
    ):
        reasons.append("Matched peak-height regression is inconsistent with the branch response")
        conflict = True
    state = (EvidenceState.CONTRADICTED if conflict or matrix_interaction
             else EvidenceState.UNUSABLE if unavailable else EvidenceState.SUPPORTED)
    return ConcentrationBranchFit(
        target.direction, tuple(points), peak_fit, fixed, None if response is None else response.potential_v,
        spans, shape_change, state, matrix_interaction, tuple(reasons),
    )


def evaluate_concentration(a: PeakCandidate, c: PeakCandidate, groups, profiles: tuple[ConcentrationProfile, ...],
                           supplied: bool, config: FcConfig) -> ConcentrationEvidence:
    if not supplied:
        return ConcentrationEvidence(EvidenceState.NOT_PROVIDED, None, None, None, ())
    if len(profiles) != 2:
        return ConcentrationEvidence(EvidenceState.UNUSABLE, None, None, None, (
            QCFlag("INSUFFICIENT_CONCENTRATION_EVIDENCE", "Comparable distinct doses and a shared grid are required on both branches"),
        ))
    by_direction = {profile.direction: profile for profile in profiles}
    anodic, cathodic = (_branch_fit(peak, by_direction[peak.direction], groups, config) for peak in (a, c))
    states = {anodic.state, cathodic.state}
    if states != {EvidenceState.SUPPORTED}:
        flags = []
        if anodic.matrix_interaction or cathodic.matrix_interaction:
            flags.append(QCFlag("FC_MATRIX_INTERACTION_POSSIBLE", "Dose response contains displacement or changing peak shape"))
        if EvidenceState.UNUSABLE in states:
            flags.append(QCFlag("INSUFFICIENT_CONCENTRATION_EVIDENCE", "Matched measured branch evidence lacks coverage"))
        contradicted = EvidenceState.CONTRADICTED in states
        return ConcentrationEvidence(
            EvidenceState.CONTRADICTED if contradicted else EvidenceState.UNUSABLE, 0.0 if contradicted else None,
            anodic, cathodic, tuple(flags),
        )
    score = min(anodic.fixed_potential_fit.r_squared, cathodic.fixed_potential_fit.r_squared)
    return ConcentrationEvidence(EvidenceState.SUPPORTED, score, anodic, cathodic, ())

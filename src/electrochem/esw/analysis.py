"""Single-sweep assessment for operational apparent ESW boundaries."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np

from electrochem.core import (
    LSVInput,
    QCFlag,
    Severity,
    continuous_segments,
    detect_peaks,
    prepare_trace,
    smooth_and_differentiate,
    validate_trace,
)
from electrochem.core.models import readonly_array
from electrochem.core.scans import PreparedBranch, SignalSegment

from .background import select_background
from .charge import add_event_charges
from .comparison import combine_window, compare_cycles
from .config import ESWConfig
from .events import (
    EventCandidate, Observation, TailCandidate, forward_event_evidence, forward_events, quiet_width, recurring_peaks,
    reverse_tail,
)
from .methods import add_auxiliary_estimates
from .models import (
    BaselineCandidate,
    BoundaryVariant,
    CurrentMode,
    ESWDiagnostics,
    ESWResult,
    ESWSegment,
    ESWStatus,
    ESWWindowResult,
    ReactionClass,
    ReactionEvent,
    ReactionPeak,
    SustainedReactionRegion,
    ThresholdResult,
)
from .overlap import check_peak_wall_overlap
from .quality import add_uncertainty, grade_result

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Assessment:
    status: ESWStatus
    first: float | None
    onset: float | None
    candidate_first: float | None
    forward_tail: float | None
    tail: SustainedReactionRegion | None
    events: tuple[ReactionEvent, ...]
    flags: tuple[QCFlag, ...]


def _scan_segments(
    branches: tuple[PreparedBranch, ...], config: ESWConfig,
) -> tuple[list[tuple[PreparedBranch, SignalSegment]], CurrentMode | None, tuple[QCFlag, ...]]:
    for mode, field in ((CurrentMode.DENSITY, "current_density_ma_cm2"), (CurrentMode.TOTAL, "current_a")):
        pieces = []
        flags = []
        for branch in branches:
            if getattr(branch, field) is None:
                continue
            result = continuous_segments(branch, field, config.common.scan)
            pieces.extend((branch, segment) for segment in result.segments)
            flags.extend(result.qc_flags)
        if pieces:
            return pieces, mode, tuple(flags)
    return [], None, (QCFlag("ESW_NO_SIGNAL", "Neither current channel has a usable continuous interval", Severity.ERROR),)


def _build_segments(
    pieces: list[tuple[PreparedBranch, SignalSegment]], origin: float, sign: int, mode: CurrentMode, config: ESWConfig,
) -> tuple[ESWSegment, ...]:
    scale = 1000 if mode is CurrentMode.TOTAL else 1
    segments = []
    for branch, piece in pieces:
        current = readonly_array(piece.values * scale)
        x = readonly_array(sign * (piece.potential_v - origin))
        filtered = smooth_and_differentiate(piece.potential_v, current, config.common.signal)
        segments.append(ESWSegment(
            branch.index, piece.potential_v, x, piece.source_indices, piece.interpolated, current, filtered,
        ))
    return tuple(segments)


def _subtract_background(
    segments: tuple[ESWSegment, ...], baseline: BaselineCandidate, sign: int,
) -> tuple[ESWSegment, ...]:
    result = []
    for segment in segments:
        background = baseline.slope_per_v * segment.normalized_potential_v + baseline.intercept_at_scan_origin
        # The shared filter differentiates with respect to the actual E. Under
        # x=s(E-E0) and y=s(I-Ibg), dy/dx=dI/dE-dIbg/dE.
        result.append(replace(
            segment,
            baseline=readonly_array(background),
            normalized_corrected_raw=readonly_array(sign * (segment.current_signal - background)),
            normalized_corrected_smooth=readonly_array(sign * (segment.filtered.smooth - background)),
            normalized_first_derivative=readonly_array(segment.filtered.first_derivative - sign * baseline.slope_per_v),
            normalized_second_derivative=readonly_array(sign * segment.filtered.second_derivative),
        ))
    return tuple(result)


def _observations(segments: tuple[ESWSegment, ...], sign: int, *, uncorrected: bool = False) -> tuple[Observation, ...]:
    observations = []
    for index, segment in enumerate(segments):
        raw = sign * segment.current_signal if uncorrected else segment.normalized_corrected_raw
        smooth = raw if uncorrected else segment.normalized_corrected_smooth
        if smooth is None or raw is None:
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(smooth), False]))
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start > 1:
                part = slice(start, end)
                observations.append(Observation(
                    index, segment.normalized_potential_v[part], smooth[part], raw[part],
                    segment.current_signal[part], segment.source_indices[part], segment.interpolated[part],
                ))
    return tuple(observations)


def _region(tail: TailCandidate, observation: Observation, origin: float, sign: int,
            config: ESWConfig) -> SustainedReactionRegion:
    width = tail.end_x - tail.start_x
    return SustainedReactionRegion(
        observation.segment_index, origin + sign * tail.start_x, origin + sign * tail.end_x,
        tail.crossing_observed, width, tail.above_fraction,
        tuple((origin + sign * gap.start, origin + sign * gap.end) for gap in tail.gaps),
        max((gap.width for gap in tail.gaps), default=0.0), tail.measured_support, tail.positive_slope_fraction,
        tail.positive_slope_fraction >= config.positive_slope_reference_fraction,
        width >= config.preferred_tail_width_v,
    )


def _event_results(
    observation: Observation,
    candidates: tuple[EventCandidate, ...],
    tail: TailCandidate | None,
    *,
    origin: float,
    sign: int,
    mode: CurrentMode,
    threshold: float,
    sigma: float,
    config: ESWConfig,
) -> tuple[ReactionEvent, ...]:
    if not candidates:
        return ()
    prominence = max(threshold * config.peak_prominence_threshold_fraction,
                     sigma * config.peak_prominence_noise_multiplier)
    features = detect_peaks(
        observation.x, observation.y, minimum_prominence=prominence,
        minimum_width_v=config.peak_minimum_width_v,
    )
    tolerance = min(config.hysteresis_fraction * threshold,
                    max(threshold * config.peak_recovery_current_fraction, sigma * config.peak_recovery_noise_multiplier))
    events = []
    feature_index = 0
    x, y = observation.x, observation.y
    for index, candidate in enumerate(candidates):
        stop = candidates[index + 1].start_x if index + 1 < len(candidates) else float(x[-1])
        quiet = quiet_width(observation, candidate.end_x, stop, tolerance)
        post_width = stop - candidate.end_x
        enough_post = post_width >= config.peak_recovery_observation_v
        recovered = (
            candidate.closes and enough_post
            and quiet >= config.peak_recovery_minimum_fraction * config.peak_recovery_observation_v
        )
        peaks = []
        while feature_index < len(features) and features[feature_index].potential_v <= candidate.end_x:
            feature = features[feature_index]
            if feature.potential_v >= candidate.start_x and feature.signal_value >= threshold:
                peaks.append(feature)
            feature_index += 1
        left = int(np.searchsorted(x, candidate.start_x))
        right = int(np.searchsorted(x, candidate.end_x, side="right"))
        peak_index = left + int(np.argmax(y[left:right]))
        max_y = float(y[peak_index])
        late_start = max(peak_index, int(np.searchsorted(x, stop - config.peak_recovery_observation_v)))
        late_end = int(np.searchsorted(x, stop, side="right"))
        late_value = float(np.median(y[late_start:late_end])) if late_end > late_start else float(np.interp(stop, x, y))
        if recovered:
            quiet_start = np.searchsorted(x, candidate.end_x)
            quiet_values = np.abs(y[quiet_start:late_end])
            quiet_values = quiet_values[quiet_values < tolerance]
            if quiet_values.size:
                late_value = float(np.median(quiet_values))
        recovery = float(np.clip(1 - max(0.0, late_value) / max_y, 0, 1)) if max_y > 0 else None
        in_tail = tail is not None and candidate.end_x >= tail.start_x
        if in_tail:
            # A notch can give a neighboring plateau an artificial SciPy
            # prominence. Confirm a localized excess over both shoulders.
            radius = config.peak_recovery_observation_v
            peaks = [
                peak for peak in peaks
                if peak.signal_value - max(np.interp(peak.potential_v - radius, x, y),
                                           np.interp(peak.potential_v + radius, x, y)) >= prominence
            ]
            ripple = recurring_peaks(tuple(peaks), config.overlap_lookahead_v / 2)
            peaks = [peak for peak in peaks if peak.potential_v not in ripple]
        truncated = False
        terminal_peak = bool(in_tail and not candidate.closes and any(
            peak.potential_v >= tail.start_x
            and x[-1] - peak.potential_v < config.peak_recovery_observation_v
            and peak.signal_value - y[-1] >= config.terminal_peak_minimum_drop_fraction * peak.signal_value
            and y[-1] < np.interp((peak.potential_v + x[-1]) / 2, x, y)
            for peak in peaks
        ))
        if terminal_peak:
            reaction = ReactionClass.TRUNCATED_EVENT
            truncated = True
        elif in_tail:
            reaction = (
                ReactionClass.OVERLAPPED if any(peak.potential_v >= tail.start_x for peak in peaks)
                else ReactionClass.SUSTAINED_REACTION
            )
        elif recovered and peaks:
            reaction = ReactionClass.LOCAL_PEAK
        elif (candidate.significant and recovery is not None and recovery >= config.passivation_minimum_decay_fraction
              and stop - x[peak_index] >= config.peak_recovery_observation_v and not recovered):
            reaction = ReactionClass.PASSIVATION_LIKE
        elif index + 1 == len(candidates) and not enough_post:
            reaction = ReactionClass.TRUNCATED_EVENT
            truncated = True
        else:
            reaction = ReactionClass.AMBIGUOUS

        start_e = origin + sign * candidate.start_x
        end_e = origin + sign * candidate.end_x
        onset = start_e if candidate.crossing_observed and candidate.significant else None
        end = end_e if candidate.closes else None
        localized = []
        for peak in peaks:
            measured = None if observation.interpolated[peak.sample_index] else float(observation.current[peak.sample_index])
            corrected = sign * peak.signal_value
            flags = () if measured is not None else (
                QCFlag("PEAK_SAMPLE_INTERPOLATED", "No original current at the discrete peak sample"),
            )
            localized.append(ReactionPeak(
                onset, origin + sign * peak.potential_v, end,
                measured if mode is CurrentMode.DENSITY else None,
                corrected if mode is CurrentMode.DENSITY else None,
                measured if mode is CurrentMode.TOTAL else None,
                corrected if mode is CurrentMode.TOTAL else None,
                peak.prominence, peak.width_v, None, recovery, None, reaction, flags,
            ))
        events.append(ReactionEvent(
            observation.segment_index, start_e, onset, end, end_e, candidate.above_width,
            candidate.measured_support, reaction, quiet, recovery, truncated, tuple(localized),
        ))
    return tuple(events)


def _assess(
    observations: tuple[Observation, ...],
    *,
    origin: float,
    sign: int,
    mode: CurrentMode,
    threshold: float,
    sigma: float,
    terminal_index: int,
    trusted: bool,
    config: ESWConfig,
) -> _Assessment:
    if not observations:
        return _Assessment(ESWStatus.INVALID_DATA, None, None, None, None, None, (), ())
    prefix_observed = observations[0].source_indices[0] == 0
    terminal_observed = observations[-1].source_indices[-1] == terminal_index
    complete = prefix_observed and terminal_observed and len(observations) == 1
    last = observations[-1]
    tail = reverse_tail(last, threshold, config) if terminal_observed else None
    region = _region(tail, last, origin, sign, config) if tail is not None else None
    first_candidate = None
    first_in_prefix = False
    starts_reactive = False
    forward_tail = None
    events = []
    flags = []
    earliest_unsupported = None
    filter_overshoot = False
    for index, observation in enumerate(observations):
        candidates, unsupported, overshoot = forward_event_evidence(observation, threshold, config)
        filter_overshoot |= overshoot
        if unsupported and earliest_unsupported is None:
            earliest_unsupported = unsupported[0]
        if candidates and index == 0 and prefix_observed:
            starts_reactive = candidates[0].significant and not candidates[0].crossing_observed
        if first_candidate is None:
            crossing = next((candidate for candidate in candidates if candidate.significant and candidate.crossing_observed), None)
            if crossing is not None:
                first_candidate = origin + sign * crossing.start_x
                first_in_prefix = index == 0 and prefix_observed

        at_terminal = terminal_observed and index == len(observations) - 1
        if at_terminal and candidates:
            candidate = candidates[-1]
            if (not candidate.closes and candidate.crossing_observed
                    and candidate.above_width >= config.minimum_sustained_width_v):
                forward_tail = origin + sign * candidate.start_x
        events.extend(_event_results(
            observation, candidates, tail if at_terminal else None, origin=origin, sign=sign,
            mode=mode, threshold=threshold, sigma=sigma, config=config,
        ))

    if filter_overshoot:
        flags.append(QCFlag(
            "FILTER_ONLY_THRESHOLD_EXCURSION", "A smoothed threshold excursion has no corresponding raw rise",
            Severity.INFO,
        ))
    if earliest_unsupported is not None:
        flags.append(QCFlag("UNSUPPORTED_THRESHOLD_EXCURSION", "Threshold excursion lacks independent measured support",
                            value=origin + sign * earliest_unsupported, unit="V"))
    prior_excursion = (earliest_unsupported is not None and first_candidate is not None
                       and earliest_unsupported < sign * (first_candidate - origin))
    unsupported_at_terminal = False
    if earliest_unsupported is not None:
        terminal_observation = observations[-1]
        peak_index = int(np.argmax(terminal_observation.y))
        unsupported_at_terminal = (
            peak_index == terminal_observation.y.size - 1
            and earliest_unsupported >= float(terminal_observation.x[-1])
            - config.common.scan.maximum_interpolation_gap_v
        )
    unresolved_unsupported = earliest_unsupported is not None and not unsupported_at_terminal
    first = first_candidate if trusted and first_in_prefix and not starts_reactive and not prior_excursion else None
    onset = None
    disagreement = (
        region is not None and region.crossing_observed and forward_tail is not None
        and abs(region.start_v - forward_tail) > config.method_disagreement_v
    )
    split_by_tolerated_gap = disagreement and sign * (forward_tail - region.start_v) > 0 and any(
        abs(forward_tail - end) <= config.common.scan.potential_epsilon_v
        for _, end in region.subthreshold_intervals_v
    )
    if disagreement:
        flags.append(QCFlag("FORWARD_REVERSE_DISAGREEMENT", "Terminal forward and reverse candidates disagree",
                            value=abs(region.start_v - forward_tail), unit="V"))
    if split_by_tolerated_gap:
        flags.append(QCFlag("FORWARD_SPLIT_BY_TOLERATED_GAP", "The forward event restarts at a supported reverse-gap exit",
                            Severity.INFO))
    if starts_reactive or (region is not None and not region.crossing_observed and complete):
        flags.append(QCFlag("START_ABOVE_THRESHOLD", "The reaction is already above threshold at the first observation"))
    if any(event.reaction_class is ReactionClass.PASSIVATION_LIKE for event in events):
        flags.append(QCFlag("PASSIVATION_LIKE_RESPONSE", "A significant reaction is followed by sustained current decay"))
    if any(event.reaction_class is ReactionClass.OVERLAPPED for event in events):
        flags.append(QCFlag("PEAK_WALL_OVERLAP", "A resolved local maximum occurs inside the terminal reaction region"))
    if not trusted or not complete or (disagreement and not split_by_tolerated_gap):
        status = ESWStatus.REVIEW
    elif events and events[-1].reaction_class is ReactionClass.TRUNCATED_EVENT:
        status = ESWStatus.INSUFFICIENT_TAIL
        flags.append(QCFlag("INSUFFICIENT_TAIL", "The last event lacks sufficient tail or peak recovery observation"))
        flags.append(QCFlag("TRUNCATED_EVENT", "The scan ends before the last event is resolved"))
    elif region is not None and region.crossing_observed:
        onset = region.start_v
        status = ESWStatus.BOUNDARY_OBSERVED
        if not region.preferred_observation_met:
            flags.append(QCFlag("SHORT_SUSTAINED_OBSERVATION", "Sustained interval passes the minimum with limited tail reserve",
                                Severity.INFO, value=region.width_v, unit="V"))
        if region.subthreshold_intervals_v:
            flags.append(QCFlag("SUSTAINED_SHORT_GAP", "The terminal reaction remains connected across short subthreshold intervals",
                                Severity.INFO, value=region.max_subthreshold_gap_v, unit="V"))
    elif starts_reactive or region is not None:
        status = ESWStatus.ALREADY_REACTIVE
    elif any(event.reaction_class is ReactionClass.PASSIVATION_LIKE for event in events):
        status = ESWStatus.PASSIVATION_LIKE
    elif not unresolved_unsupported and all(event.reaction_class is ReactionClass.LOCAL_PEAK for event in events):
        status = ESWStatus.CENSORED
        flags.append(QCFlag("CENSORED_NO_SUSTAINED_ONSET", "No terminal sustained onset is observed in the measured interval",
                            Severity.INFO))
    else:
        status = ESWStatus.REVIEW
        if not unresolved_unsupported:
            flags.append(QCFlag("ESW_AMBIGUOUS_EVENT", "A prior event cannot be classified as recovered or terminal"))
    return _Assessment(status, first, onset, first_candidate, forward_tail, region, tuple(events), tuple(flags))


def _analyze_threshold(lsv_input: LSVInput, config: ESWConfig) -> ESWResult:
    sign = lsv_input.direction.sign
    trace = lsv_input.trace
    prepared = prepare_trace(trace, config.common, direction=lsv_input.direction)
    flags = list(prepared.qc_flags)
    branches = prepared.branches
    bases = {branch.axis_basis for branch in branches}
    if len(bases) > 1:
        flags.append(QCFlag("ESW_MIXED_POTENTIAL_AXES", "Mixed branch axes require using the exported axis for review",
                            Severity.ERROR))
        branches = tuple(replace(branch, potential_v=branch.potential_raw_v, axis_basis="exported") for branch in branches)
    pieces, mode, segment_flags = _scan_segments(branches, config)
    flags.extend(segment_flags)
    if mode is CurrentMode.TOTAL:
        flags.append(QCFlag("ESW_TOTAL_CURRENT_MODE", "The configured mA threshold is applied to total current",
                            Severity.INFO))

    origin = float(pieces[0][1].potential_v[0]) if pieces else None
    segments = ()
    baseline = None
    baseline_candidates = ()
    sensitivity = ()
    raw_result = None
    complete = False
    threshold = sigma = None
    assessment = _Assessment(ESWStatus.INVALID_DATA, None, None, None, None, None, (), ())
    terminal_index = trace.potential_v.size - 1
    if any(flag.code == "DUPLICATE_SAMPLE" for flag in flags):
        terminal_index = int(validate_trace(trace, config.common.scan).acquisition_indices[-1])

    if pieces:
        segments = _build_segments(pieces, origin, sign, mode, config)
        for segment in segments:
            flags.extend(segment.filtered.qc_flags)
        absolute = config.absolute_threshold_ma_cm2 if mode is CurrentMode.DENSITY else config.absolute_threshold_ma
        span = max(float(segment.normalized_potential_v[-1]) for segment in segments)
        ocp_x = None if lsv_input.ocp_v is None else sign * (lsv_input.ocp_v - origin)
        baseline, baseline_candidates = select_background(segments, span, ocp_x, absolute, config)
        if baseline is None or not baseline.accepted:
            flags.append(QCFlag("BASELINE_UNRELIABLE", "No supported quiet linear background was found"))
        if baseline is not None:
            segments = _subtract_background(segments, baseline, sign)
            sigma = baseline.noise_sigma
            threshold = max(absolute, config.noise_multiplier * sigma)
        observations = _observations(segments, sign)
        complete = (len(observations) == 1 and observations[0].source_indices[0] == 0
                    and observations[0].source_indices[-1] == terminal_index)
        if observations and not complete:
            flags.append(QCFlag("ESW_OBSERVATION_INCOMPLETE", "One continuous filtered interval does not span the acquisition"))
        if observations and span < config.minimum_sustained_width_v:
            flags.append(QCFlag("ESW_SCAN_TOO_SHORT", "Sweep is shorter than the minimum sustained region", Severity.ERROR,
                                value=span, unit="V"))
        severe = any(flag.severity is Severity.ERROR for flag in flags)
        shared = dict(origin=origin, sign=sign, mode=mode, terminal_index=terminal_index, config=config)
        if baseline is not None:
            trusted = baseline.accepted and not severe
            assessment = _assess(observations, threshold=threshold, sigma=sigma, trusted=trusted, **shared)
            levels = config.sensitivity_thresholds_ma_cm2 if mode is CurrentMode.DENSITY else config.sensitivity_thresholds_ma
            by_effective_threshold = {threshold: assessment}
            sensitivity_results = []
            for level in levels:
                effective = max(level, config.noise_multiplier * sigma)
                if effective not in by_effective_threshold:
                    by_effective_threshold[effective] = _assess(observations, threshold=effective, sigma=sigma,
                                                                  trusted=trusted, **shared)
                other = by_effective_threshold[effective]
                sensitivity_results.append(ThresholdResult(
                    level, effective, mode, "background_corrected", other.first, other.onset, other.status,
                ))
            sensitivity = tuple(sensitivity_results)
        elif any(np.count_nonzero(np.isfinite(segment.filtered.smooth)) > 1 for segment in segments):
            assessment = replace(assessment, status=ESWStatus.REVIEW)
        raw_level = config.raw_threshold_ma_cm2 if mode is CurrentMode.DENSITY else config.raw_threshold_ma
        if raw_level is not None:
            raw = _assess(_observations(segments, sign, uncorrected=True), threshold=raw_level, sigma=0.0,
                          trusted=not severe, **shared)
            raw_result = ThresholdResult(raw_level, raw_level, mode, "uncorrected_current", raw.first, raw.onset, raw.status)

    flags.extend(assessment.flags)
    censored = assessment.status is ESWStatus.CENSORED
    limit = float(segments[-1].potential_v[-1]) if censored else None
    diagnostics = ESWDiagnostics(
        prepared, segments, baseline_candidates, baseline, origin, branches[0].axis_basis if branches else None,
        complete, assessment.candidate_first, assessment.forward_tail, assessment.tail, sensitivity, raw_result,
    )
    logger.debug("ESW %s: %s on %d segment(s)", lsv_input.sample_id, assessment.status.value, len(segments))
    return ESWResult(
        sample_id=lsv_input.sample_id, formulation_id=lsv_input.formulation_id, direction=lsv_input.direction,
        first_onset_potential_v=assessment.first, onset_potential_v=assessment.onset, current_mode=mode,
        threshold_used_ma_cm2=threshold if mode is CurrentMode.DENSITY else None,
        noise_sigma_ma_cm2=sigma if mode is CurrentMode.DENSITY else None,
        threshold_used_ma=threshold if mode is CurrentMode.TOTAL else None,
        noise_sigma_ma=sigma if mode is CurrentMode.TOTAL else None,
        reaction_events=assessment.events,
        localized_reaction_peaks=tuple(peak for event in assessment.events for peak in event.peaks),
        sustained_reaction_region=assessment.tail if assessment.onset is not None else None,
        censored_limit_v=limit, censoring_direction="right" if censored else None,
        censoring_relation=(">" if sign > 0 else "<") if censored else None,
        qc_flags=tuple(flags), status=assessment.status, diagnostics=diagnostics, analysis_config=config,
        first_reaction_censored=censored and not assessment.events,
    )


def _preprocessing_variants(result: ESWResult) -> tuple[BoundaryVariant, ...]:
    diagnostics = result.diagnostics
    selected = diagnostics.selected_baseline
    if not diagnostics.complete_observation or selected is None or not selected.accepted or any(
        flag.severity is Severity.ERROR for flag in result.qc_flags
    ):
        return ()
    config = result.analysis_config
    segments = diagnostics.segments
    sign = result.direction.sign
    absolute = config.absolute_threshold_ma_cm2 if result.current_mode is CurrentMode.DENSITY else config.absolute_threshold_ma
    shared = dict(origin=diagnostics.scan_origin_v, sign=sign, mode=result.current_mode,
                  terminal_index=int(segments[-1].source_indices[-1]), trusted=True, config=config)
    variants = []
    for candidate in diagnostics.baseline_candidates:
        if not candidate.accepted or candidate == selected:
            continue
        observations = _observations(_subtract_background(segments, candidate, sign), sign)
        assessed = _assess(
            observations, threshold=max(absolute, config.noise_multiplier * candidate.noise_sigma),
            sigma=candidate.noise_sigma, **shared,
        )
        lo, hi = candidate.potential_range_v
        variants.append(BoundaryVariant("baseline", f"{candidate.basis} {lo:.8g}–{hi:.8g} V", assessed.onset, assessed.status))
    for factor in config.uncertainty_filter_factors:
        if factor == 1:
            continue
        window = factor * config.common.signal.sg_window_v
        options = replace(config.common.signal, sg_window_v=window)
        transformed = tuple(replace(
            segment, filtered=smooth_and_differentiate(segment.potential_v, segment.current_signal, options),
        ) for segment in segments)
        observations = _observations(_subtract_background(transformed, selected, sign), sign)
        assessed = _assess(
            observations, threshold=max(absolute, config.noise_multiplier * selected.noise_sigma),
            sigma=selected.noise_sigma, **shared,
        )
        variants.append(BoundaryVariant("filter", window, assessed.onset, assessed.status))
    return tuple(variants)


def _analyze_single(lsv_input: LSVInput, config: ESWConfig) -> ESWResult:
    result = _analyze_threshold(lsv_input, config)
    variants = _preprocessing_variants(result)
    result = add_event_charges(result)
    result = add_auxiliary_estimates(result)
    result = check_peak_wall_overlap(result)
    return grade_result(add_uncertainty(result, variants))


def analyze_esw(lsv_input: LSVInput, config: ESWConfig | None = None) -> ESWResult:
    """Analyze one directional scan and use a comparable second cycle when supplied."""
    config = ESWConfig() if config is None else config
    result = _analyze_single(lsv_input, config)
    if lsv_input.cycle2_data is not None:
        # OCP is cycle-specific, and the second trace does not supply one.
        cycle2 = replace(lsv_input, trace=lsv_input.cycle2_data, ocp_v=None, cycle2_data=None)
        result = compare_cycles(result, _analyze_single(cycle2, config))
        shift = result.cycle_comparison.sustained_boundary_shift_v
        if shift is not None and abs(shift) > config.method_disagreement_v:
            flag = QCFlag("CYCLE_BOUNDARY_SHIFT", "Comparable cycles show a substantial sustained-boundary change",
                          value=shift, unit="V")
            comparison = replace(result.cycle_comparison, qc_flags=(*result.cycle_comparison.qc_flags, flag))
            result = grade_result(replace(result, cycle_comparison=comparison, qc_flags=(*result.qc_flags, flag)))
    return result


def analyze_esw_window(
    anodic_input: LSVInput, cathodic_input: LSVInput, config: ESWConfig | None = None,
) -> ESWWindowResult:
    """Combine operational limits when both directional scans are comparable."""
    if anodic_input.direction.sign != 1 or cathodic_input.direction.sign != -1:
        raise ValueError("Window inputs must be an anodic sweep followed by a cathodic sweep")
    config = ESWConfig() if config is None else config
    return combine_window(analyze_esw(anodic_input, config), analyze_esw(cathodic_input, config))

"""Enumerate chemically plausible peak pairs and evaluate independent evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp

from scipy.constants import R, physical_constants

from electrochem.core import CVInput, CVTrace, Direction, QCFlag, Severity

from .concentration import evaluate_concentration
from .config import FcConfig
from .cycles import PreparedCV
from .experiments import ExperimentTrace
from .kinetics import evaluate_replicates, evaluate_scan_rates
from .models import (
    BlankComparison, BlankPeakEvidence, ConcentrationProfile, CrossValidation, CyclePeakEvidence, DifferentialCurve,
    EvidenceScore, EvidenceState, FcScoreBreakdown, PeakCandidate, PeakPairCandidate, ScoreItem, SWVDiagnostics,
)
from .swv import evaluate_swv

FARADAY_C_PER_MOL = physical_constants["Faraday constant"][0]


@dataclass(frozen=True, slots=True)
class PairContext:
    sample: CVInput
    spike: CVTrace
    prepared: PreparedCV
    blank: BlankComparison
    blank_peaks: tuple[PeakCandidate, ...]
    differential_peaks: tuple[PeakCandidate, ...]
    differential_curves: tuple[DifferentialCurve, ...]
    neighboring_peaks: dict[int, tuple[PeakCandidate, ...]]
    temperature_k: float
    config: FcConfig
    experiments: tuple[ExperimentTrace, ...]
    concentration_groups: tuple[tuple[float, tuple[ExperimentTrace, ...]], ...]
    concentration_profiles: tuple[ConcentrationProfile, ...]
    concentration_supplied: bool
    swv: SWVDiagnostics


def _clip(value: float) -> float:
    return min(1.0, max(0.0, value))


def _score_band(value: float, low: float, preferred_low: float, preferred_high: float, high: float) -> float:
    if value < preferred_low:
        return _clip((value - low) / (preferred_low - low))
    if value > preferred_high:
        return _clip((high - value) / (high - preferred_high))
    return 1.0


def _nearest(peak: PeakCandidate, others: tuple[PeakCandidate, ...], tolerance: float) -> PeakCandidate | None:
    return min((other for other in others if other.direction is peak.direction
                and abs(other.potential_v - peak.potential_v) <= tolerance),
               key=lambda other: (abs(other.potential_v - peak.potential_v), other.source_index), default=None)


def _midpoint(anodic: PeakCandidate, cathodic: PeakCandidate) -> float:
    return (anodic.potential_v + cathodic.potential_v) / 2


def cycle_evidence(a: PeakCandidate, c: PeakCandidate, context: PairContext) -> CyclePeakEvidence:
    cfg = context.config
    shift, current, background, mids, cycles = [], [], [], [_midpoint(a, c)], []
    all_fits_usable = True
    for cycle, peaks in context.neighboring_peaks.items():
        match_a = _nearest(a, peaks, cfg.cycle_peak_match_tolerance_v)
        match_c = _nearest(c, peaks, cfg.cycle_peak_match_tolerance_v)
        if match_a is None or match_c is None:
            continue
        if any(peak.peak_fit is None or peak.peak_fit.potential_v is None for peak in (a, c, match_a, match_c)):
            continue
        if any(peak.potential_corr_v is None for peak in (a, c, match_a, match_c)):
            continue
        mids.append(_midpoint(match_a, match_c))
        cycles.append(cycle)
        for original, matched in ((a, match_a), (c, match_c)):
            shift.append(abs(original.potential_v - matched.potential_v))
            if (original.corrected_current_ma is None or matched.corrected_current_ma is None
                    or original.measured_current_ma is None or matched.measured_current_ma is None
                    or abs(original.corrected_current_ma) < cfg.minimum_noise_sigma_ma
                    or original.is_differential_only or original.curve_id.startswith("difference/")):
                all_fits_usable = False
                continue
            current.append(abs(1 - matched.corrected_current_ma / original.corrected_current_ma))
            original_background = original.measured_current_ma - original.corrected_current_ma
            matched_background = matched.measured_current_ma - matched.corrected_current_ma
            background.append(abs(original_background - matched_background))
    span = max(mids) - min(mids) if cycles else None
    stable = None
    if cycles and all_fits_usable and current and background:
        stable = (span <= cfg.midpoint_stability_target_v and max(shift) <= cfg.cycle_peak_match_tolerance_v
                  and max(current) <= cfg.cycle_current_change_fraction and max(background) <= cfg.cycle_background_change_ma)
    return CyclePeakEvidence(tuple(cycles), span, max(shift, default=None), max(current, default=None),
                             max(background, default=None), stable)


def _blank_pair(
    a: PeakCandidate, c: PeakCandidate, context: PairContext,
) -> tuple[BlankPeakEvidence, tuple[QCFlag, ...]]:
    cfg = context.config
    first = _nearest(a, context.differential_peaks, cfg.peak_match_tolerance_v)
    second = _nearest(c, context.differential_peaks, cfg.peak_match_tolerance_v)
    flags = []
    if not context.blank.measurements_present:
        state, reason = EvidenceState.NOT_PROVIDED, "No blank was supplied"
    elif not context.blank.eligible:
        state, reason = EvidenceState.UNUSABLE, "Blank comparability or differential artifact checks did not pass"
    elif first is None or second is None:
        lacking_coverage = any(
            match is None and not _covered_by_difference(candidate, context)
            for candidate, match in ((a, first), (c, second))
        )
        if lacking_coverage:
            state, reason = EvidenceState.UNUSABLE, "The candidate is not fully supported by a common blank interval"
        else:
            state, reason = EvidenceState.CONTRADICTED, "An eligible blank shows no matched difference peak on both branches"
    elif any(peak.snr is None or peak.snr < cfg.minimum_peak_snr or peak.overlap
             or peak.peak_fit is None or peak.peak_fit.potential_v is None for peak in (first, second)):
        state, reason = EvidenceState.UNUSABLE, "Matched difference peaks lack independent signal support"
    else:
        offset = context.blank.reference_alignment
        aligned = offset.offset_blank_to_sample_v if offset is not None else 0.0
        collides = [
            any(old.direction is current.direction
                and abs(old.potential_v + aligned - current.potential_v) <= cfg.peak_merge_tolerance_v
                and old.prominence_ma >= cfg.blank_matched_peak_relative_prominence * current.prominence_ma
                for old in context.blank_peaks)
            for current in (first, second)
        ]
        outstanding = [
            tuple(other for other in context.differential_peaks
                  if other.direction is current.direction and abs(other.potential_v - current.potential_v) > cfg.peak_match_tolerance_v
                  and other.prominence_ma >= cfg.blank_other_peak_relative_prominence * current.prominence_ma)
            for current in (first, second)
        ]
        extra_pair = any(0 < left.potential_v - right.potential_v <= cfg.maximum_pair_separation_v
                         for left in outstanding[0] for right in outstanding[1])
        if all(collides):
            flags.append(QCFlag("PEAK_OVERLAP", "Both net peaks coincide with strong pre-existing blank peaks"))
            flags.append(QCFlag("FC_MATRIX_INTERACTION_POSSIBLE", "One addition cannot separate enhancement of existing peaks from Fc"))
            state, reason = EvidenceState.UNUSABLE, "Both positions already carry substantial blank peaks"
        elif any(outstanding) and not extra_pair:
            flags.append(QCFlag("FC_MATRIX_INTERACTION_POSSIBLE", "A substantial unmatched response remains away from the candidate pair"))
            state, reason = EvidenceState.UNUSABLE, "A separate differential response is unresolved"
        else:
            state, reason = EvidenceState.SUPPORTED, "Comparable blank supports two signed, localized differential peaks"
    return BlankPeakEvidence(
        state, None if first is None else first.peak_id, None if second is None else second.peak_id,
        None if first is None else first.snr, None if second is None else second.snr, reason,
    ), tuple(flags)


def _covered_by_difference(peak: PeakCandidate, context: PairContext) -> bool:
    margin = context.config.minimum_peak_width_v
    return any(
        item.curve.direction is peak.direction
        and min(item.curve.potential_v[0], item.curve.potential_v[-1]) <= peak.potential_v - margin
        and max(item.curve.potential_v[0], item.curve.potential_v[-1]) >= peak.potential_v + margin
        for item in context.differential_curves
    )


def _item(name: str, weight: float, value: float | None, reason: str, *, unusable: bool = False) -> ScoreItem:
    state = (
        EvidenceState.UNUSABLE if value is None and unusable
        else EvidenceState.NOT_PROVIDED if value is None
        else EvidenceState.SUPPORTED if value > 0
        else EvidenceState.CONTRADICTED
    )
    return ScoreItem(name, weight, state, None if value is None else _clip(value), reason)


def _score(items: tuple[ScoreItem, ...], cap: float, reasons: tuple[str, ...] = ()) -> EvidenceScore:
    evaluated = [item for item in items if item.score is not None]
    coverage = sum(item.weight for item in evaluated)
    conditional = None if not coverage else sum(item.weight * item.score for item in evaluated) / coverage
    return EvidenceScore(conditional, coverage, cap, None if conditional is None else min(cap, (.8 + .2 * coverage) * conditional),
                         items, reasons)


def _identity(delta: float, midpoint: float, support: BlankPeakEvidence, cycles: CyclePeakEvidence,
              cross: CrossValidation, level: int, context: PairContext) -> EvidenceScore:
    cfg = context.config
    w = cfg.identity_weights
    score_blank = None
    if support.state is EvidenceState.SUPPORTED:
        score_blank = min(1.0, min(support.anodic_snr, support.cathodic_snr) / cfg.preferred_peak_snr)
    elif support.state is EvidenceState.CONTRADICTED:
        score_blank = 0.0
    prior = None
    if context.sample.prior_window_v is not None:
        low, high = context.sample.prior_window_v
        distance = max(low - midpoint, midpoint - high, 0.0)
        prior = exp(-.5 * (distance / cfg.prior_sigma_v) ** 2)
    repeatability = None
    if cycles.maximum_peak_shift_v is not None:
        # Reappearance of the same process can support attribution even when
        # a common absolute midpoint drift disqualifies reference use.
        repeatability = exp(-.5 * (cycles.maximum_peak_shift_v / cfg.cycle_peak_match_tolerance_v) ** 2)
        if cycles.maximum_relative_current_change is not None and cycles.maximum_background_change_ma is not None:
            repeatability *= _clip(2 - cycles.maximum_relative_current_change / cfg.cycle_current_change_fraction)
            repeatability *= _clip(2 - cycles.maximum_background_change_ma / cfg.cycle_background_change_ma)
    repeats = cross.independent_repeats
    if repeats.midpoint_span_v is not None and repeats.maximum_relative_peak_current_change is not None:
        repeatability = exp(-.5 * (repeats.midpoint_span_v / cfg.cycle_peak_match_tolerance_v) ** 2)
        repeatability *= _clip(2 - repeats.maximum_relative_peak_current_change / cfg.cycle_current_change_fraction)
    swv = cross.swv
    swv_score = (1 - .5 * abs(swv.delta_from_cv_midpoint_v) / cfg.swv_peak_match_tolerance_v
                 if swv.state is EvidenceState.SUPPORTED else 0.0 if swv.state is EvidenceState.CONTRADICTED else None)
    concentration = cross.concentration
    items = (
        ScoreItem("concentration", w[0], concentration.state, concentration.score,
                  "Matched two-branch peak and common-grid concentration response"),
        ScoreItem("blank_difference", w[1], support.state, score_blank, support.reason),
        _item("peak_pair", w[2], 1.0 if delta > 0 else 0.0, "Compatible scan order and signed peak separation"),
        _item("cycle_repeatability", w[3], repeatability,
              "Matched independent repeats when available, otherwise adjacent-cycle evidence",
              unusable=bool(context.neighboring_peaks) or repeats.state is EvidenceState.UNUSABLE),
        _item("potential_prior", w[4], prior, "Optional interval-distance prior"),
        ScoreItem("swv", w[5], swv.state, None if swv_score is None else _clip(swv_score), swv.reason),
    )
    reasons = []
    if level == 0:
        reasons.append("A qualified two-sided blank or concentration response is required")
    if concentration.state is EvidenceState.CONTRADICTED:
        reasons.append("Measured concentration response conflicts with attribution")
    cap = (cfg.identity_level0_cap, cfg.identity_level1_cap, cfg.identity_level2_cap, cfg.identity_level3_cap)[level]
    return _score(items, cap, tuple(reasons))


def _reference_drift_bound(context: PairContext) -> float | None:
    observations = [context.spike.reference_drift_bound_v]
    if context.blank.eligible and context.sample.blank_cv is not None:
        observations.append(context.sample.blank_cv.reference_drift_bound_v)
    alignment = context.blank.reference_alignment
    if alignment is not None and context.blank.eligible:
        observations.append(alignment.uncertainty_v)
    return max((value for value in observations if value is not None), default=None)


def stability_evidence(cycles: CyclePeakEvidence, context: PairContext, cross: CrossValidation) -> tuple[float | None, bool]:
    drift = _reference_drift_bound(context)
    independent_span = cross.independent_repeats.midpoint_span_v
    scan_span = cross.scan_rate.midpoint_span_v
    evidence = max((number for number in (drift, cycles.midpoint_span_v, independent_span, scan_span)
                    if number is not None), default=None)
    stable = evidence is not None and evidence <= context.config.midpoint_stability_target_v and (
        cycles.stable is True or context.spike.reference_drift_bound_v is not None
        or cross.independent_repeats.state is EvidenceState.SUPPORTED
        or cross.scan_rate.state is EvidenceState.SUPPORTED
    )
    if cycles.stable is False or cross.independent_repeats.state is EvidenceState.CONTRADICTED:
        stable = False
    return evidence, stable


def _quality(a: PeakCandidate, c: PeakCandidate, delta: float | None, ratio: float | None, theoretical_half: float,
             cycles: CyclePeakEvidence, cross: CrossValidation, context: PairContext) -> EvidenceScore:
    cfg = context.config
    w = cfg.reference_quality_weights
    temperature_scale = context.temperature_k / cfg.default_temperature_k
    spacing = None if delta is None else _score_band(delta, *(temperature_scale * number for number in (
        cfg.delta_ep_warning_low_v, cfg.delta_ep_preferred_low_v, cfg.delta_ep_preferred_high_v, cfg.delta_ep_warning_high_v,
    )))
    symmetry = None if ratio is None else _score_band(ratio, cfg.instability_ratio_threshold, cfg.current_ratio_preferred_low,
                                                     cfg.current_ratio_preferred_high, cfg.maximum_reference_current_ratio)
    stability, verified = stability_evidence(cycles, context, cross)
    stability_score = None if stability is None else _clip(2 - stability / cfg.midpoint_stability_target_v)
    fit_values = []
    for peak in (a, c):
        if peak.peak_fit is None or peak.peak_fit.potential_v is None or peak.snr is None:
            continue
        sensitivity = peak.peak_window_sensitivity_v
        stability_factor = 1.0 if sensitivity is None else _clip(2 - sensitivity / cfg.peak_fit_maximum_sensitivity_v)
        fit_values.append(min(stability_factor, _clip(peak.snr / cfg.preferred_peak_snr)))
    half_scores = [
        _clip(1 - abs(peak.half_peak_width_v / theoretical_half - 1) / cfg.half_peak_width_relative_tolerance)
        for peak in (a, c) if peak.half_peak_width_v is not None
    ]
    items = (
        _item("peak_separation", w[0], spacing, "Signed iR-corrected spacing on temperature-scaled empirical bands",
              unusable=delta is None),
        _item("current_symmetry", w[1], symmetry, "Background-corrected cathodic/anodic peak current ratio", unusable=ratio is None),
        _item("midpoint_stability", w[2], stability_score, "Measured adjacent-cycle midpoint or independent reference drift"),
        _item("peak_fit_and_snr", w[3], min(fit_values) if len(fit_values) == 2 else None,
              "Measured support for continuous positions of both peaks", unusable=True),
        ScoreItem("scan_rate_dependence", w[4], cross.scan_rate.state,
                  1.0 if cross.scan_rate.state is EvidenceState.SUPPORTED
                  else 0.0 if cross.scan_rate.state is EvidenceState.CONTRADICTED else None,
                  "Two-branch diffusion versus surface model comparison"),
        _item("half_peak_width", w[5], min(half_scores) if len(half_scores) == 2 else None,
              "Rising-side half-width relative to a reversible one-electron reference", unusable=True),
    )
    reasons = () if verified else ("Measured midpoint or reference stability is incomplete",)
    return _score(items, 1.0 if verified else cfg.quality_unmeasured_stability_cap, reasons)


def _nicholson(a: PeakCandidate, c: PeakCandidate, delta: float, context: PairContext, isolated: bool) -> float | None:
    cfg = context.config
    vertex = context.prepared.selection
    baseline = a.baseline.selected
    window = context.prepared.selected
    if (window is None or window.first.direction is not Direction.ANODIC
            or not isolated or delta <= 0 or delta > cfg.delta_ep_preferred_high_v or baseline is None or baseline.method != "linear"
            or vertex.switch_analysis_v is None or vertex.switch_current_ma is None
            or vertex.switch_analysis_v - a.potential_v < cfg.nicholson_minimum_vertex_overrun_v
            or a.curve_id.startswith("difference/") or c.curve_id.startswith("difference/")
            or a.corrected_current_ma is None or a.corrected_current_ma <= 0 or c.measured_current_ma is None):
        return None
    if any(peak.overlap or any(flag.code == "BASELINE_MODEL_SENSITIVE" for flag in peak.qc_flags) for peak in (a, c)):
        return None
    # Forward, reverse, and switching currents use the same forward baseline.
    switch_i = vertex.switch_current_ma - baseline.intercept_ma - baseline.coefficient * vertex.switch_analysis_v
    reverse_i = baseline.intercept_ma + baseline.coefficient * c.potential_v - c.measured_current_ma
    ratio = switch_i / a.corrected_current_ma
    if reverse_i <= 0 or not cfg.nicholson_minimum_switch_current_ratio <= ratio <= 1:
        return None
    return reverse_i / a.corrected_current_ma + .485 * ratio + .086


def make_pairs(peaks: tuple[PeakCandidate, ...], context: PairContext) -> tuple[PeakPairCandidate, ...]:
    cfg = context.config
    window = context.prepared.selected
    if window is None:
        return ()
    pairs = []
    anodic = [peak for peak in peaks if peak.direction is Direction.ANODIC]
    cathodic = [peak for peak in peaks if peak.direction is Direction.CATHODIC]
    isolated = len(anodic) == len(cathodic) == 1
    high_ir = any(flag.code == "HIGH_IR_DROP" for flag in context.prepared.qc_flags)
    theoretical_unit = R * context.temperature_k / FARADAY_C_PER_MOL
    for a in anodic:
        for c in cathodic:
            first, second = (a, c) if window.first.direction is Direction.ANODIC else (c, a)
            if (first.source_index >= second.source_index or first.branch_index != window.first.index
                    or second.branch_index != window.second.index):
                continue
            raw_delta = a.potential_raw_v - c.potential_raw_v
            both_corrected = a.potential_corr_v is not None and c.potential_corr_v is not None
            corr_delta = a.potential_corr_v - c.potential_corr_v if both_corrected else None
            delta = raw_delta if corr_delta is None else corr_delta
            bound = cfg.maximum_ir_extended_pair_separation_v if high_ir else cfg.maximum_pair_separation_v
            if delta > bound or delta < -cfg.delta_ep_warning_low_v and not (0 < raw_delta <= bound):
                continue
            if delta < -bound:
                continue
            flags = list(dict.fromkeys((*a.qc_flags, *c.qc_flags)))
            if delta <= 0:
                flags.append(QCFlag("FC_NONPOSITIVE_PEAK_SEPARATION", "The pair has nonpositive signed peak separation",
                                    Severity.ERROR, value=delta, unit="V"))
                if corr_delta is not None and raw_delta > 0:
                    flags.append(QCFlag("OVERCOMPENSATION_POSSIBLE", "Correction reverses the pair's measured peak order",
                                        Severity.ERROR))
            if high_ir and max(abs(raw_delta), abs(delta)) > cfg.maximum_pair_separation_v:
                flags.append(QCFlag("FC_PAIR_SEARCH_EXTENDED_FOR_IR", "An iR-broadened pair lies beyond the normal search band",
                                    Severity.INFO))
            raw_midpoint = (a.potential_raw_v + c.potential_raw_v) / 2
            midpoint = _midpoint(a, c)
            corrected_midpoint = midpoint if both_corrected else None
            ir_shift = None if not both_corrected else midpoint - raw_midpoint
            if ir_shift is not None and abs(ir_shift) > cfg.maximum_midpoint_ir_shift_v:
                flags.append(QCFlag("FC_MIDPOINT_IR_SENSITIVE", "iR correction materially changes the experimental midpoint",
                                    value=ir_shift, unit="V"))
            ratio = None
            if a.corrected_current_ma is not None and c.corrected_current_ma is not None:
                if a.corrected_current_ma > 0 and c.corrected_current_ma < 0:
                    ratio = abs(c.corrected_current_ma / a.corrected_current_ma)
                else:
                    flags.append(QCFlag("FC_PEAK_POLARITY_INCONSISTENT", "Selected peak currents have incompatible corrected signs",
                                        Severity.ERROR))
            if ratio is not None and ratio < cfg.instability_ratio_threshold:
                flags.append(QCFlag("FC_INSTABILITY_POSSIBLE", "The return peak is weak relative to the oxidation peak", value=ratio))
            blank, blank_flags = _blank_pair(a, c, context)
            cycles = cycle_evidence(a, c, context)
            if cycles.midpoint_span_v is not None and cycles.midpoint_span_v > cfg.midpoint_stability_target_v:
                flags.append(QCFlag("FC_CYCLE_MIDPOINT_DRIFT", "The paired midpoint shifts between adjacent cycles",
                                    value=cycles.midpoint_span_v, unit="V"))
            cross = CrossValidation(
                evaluate_concentration(a, c, context.concentration_groups, context.concentration_profiles,
                                       context.concentration_supplied, cfg),
                evaluate_scan_rates(a, c, context.experiments, cfg),
                evaluate_replicates(a, c, context.experiments, cfg),
                evaluate_swv(midpoint, context.swv, cfg),
            )
            level = int(blank.state is EvidenceState.SUPPORTED)
            if cross.concentration.state is EvidenceState.SUPPORTED:
                level = 2
                if (cross.scan_rate.state is EvidenceState.SUPPORTED
                        and cross.independent_repeats.state is EvidenceState.SUPPORTED):
                    level = 3
            identity = _identity(delta, midpoint, blank, cycles, cross, level, context)
            quality = _quality(a, c, corr_delta, ratio, 2.20 * theoretical_unit, cycles, cross, context)
            flags.extend((*cross.concentration.qc_flags, *cross.scan_rate.qc_flags))
            if cross.independent_repeats.state is EvidenceState.CONTRADICTED:
                flags.append(QCFlag("FC_REPLICATE_DISAGREEMENT", "Independent replicates differ in midpoint or peak current"))
            if cross.swv.state is EvidenceState.CONTRADICTED:
                flags.append(QCFlag("SWV_PEAK_MISMATCH", cross.swv.reason))
            pairs.append(PeakPairCandidate(
                f"{a.peak_id}|{c.peak_id}", a, c, raw_midpoint, corrected_midpoint, midpoint, raw_delta, corr_delta,
                ir_shift, ratio, _nicholson(a, c, delta, context, isolated), 2.22 * theoretical_unit, 2.20 * theoretical_unit,
                blank, cycles, identity.score, quality.score, FcScoreBreakdown(identity, quality),
                tuple(dict.fromkeys((*flags, *blank_flags))),
                evidence_level=level, cross_validation=cross,
            ))
    return tuple(sorted(pairs, key=_rank))


def _rank(candidate: PeakPairCandidate) -> tuple[float, ...]:
    # Ranking slots are distinct: chemical evidence dominates physical quality,
    # and neither slot uses the largest measured current.
    return (
        -(candidate.identity_score or 0.0), -(candidate.reference_quality_score or 0.0),
        len([flag for flag in candidate.qc_flags if flag.severity is Severity.ERROR]),
        abs((candidate.delta_ep_corr_v if candidate.delta_ep_corr_v is not None
             else candidate.delta_ep_raw_v) - candidate.theoretical_delta_ep_v),
        candidate.anodic.source_index, candidate.cathodic.source_index,
    )

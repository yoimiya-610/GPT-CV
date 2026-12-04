"""Explainable ESW evidence, quality grades, and numerical sensitivity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from electrochem.core import IRStatus, QCFlag, Severity
from electrochem.core.validation import measured_total_current_a

from .models import BoundaryVariant, ESWResult, ESWScoreBreakdown, ESWStatus, ESWUncertainty, QualityComponent, QualityGrade


def _unit_interval(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _range(values: list[float]) -> tuple[float, float] | None:
    return (min(values), max(values)) if values else None


def _resistance_component(result: ESWResult, index: int, potential_v: float) -> float | None:
    trace = result.diagnostics.prepared.trace
    metadata = trace.metadata
    uncertainty = metadata.r_u_uncertainty_ohm
    if uncertainty is None or result.diagnostics.axis_basis != "ir_corrected":
        return None
    if metadata.ir_compensation_status is IRStatus.FULL and metadata.instrument_compensation_ohm is None:
        return None
    current = measured_total_current_a(trace)
    if current is None:
        return None
    sign = result.direction.sign
    segment = result.diagnostics.segments[index]
    value = np.interp(sign * potential_v, sign * segment.potential_v, current[segment.source_indices])
    if not np.isfinite(value):
        return None
    factor = 1.0
    if metadata.ir_compensation_status is IRStatus.PARTIAL and metadata.instrument_compensation_ohm is None:
        factor = 1 - metadata.ir_compensation_fraction
    return abs(float(value)) * uncertainty * factor


def add_uncertainty(result: ESWResult, variants: tuple[BoundaryVariant, ...]) -> ESWResult:
    region = result.diagnostics.reverse_sustained_region
    numeric = sample = resistance = spread = None
    definitions = [item.onset_potential_v for item in result.diagnostics.sensitivity if item.onset_potential_v is not None]
    unresolved = ["independent_repeatability", "reference_drift"]
    if region is not None and region.crossing_observed:
        segment = result.diagnostics.segments[region.segment_index]
        sign = result.direction.sign
        axis = sign * segment.potential_v
        right = int(np.searchsorted(axis, sign * region.start_v))
        if 0 < right < axis.size:
            sample = tuple(sorted((float(segment.potential_v[right - 1]), float(segment.potential_v[right]))))
        plausible = [region.start_v, *(variant.onset_v for variant in variants if variant.onset_v is not None)]
        if sample is not None:
            plausible.extend(sample)
        numeric = _range(plausible)
        spread = max(region.start_v - numeric[0], numeric[1] - region.start_v)
        resistance = _resistance_component(result, region.segment_index, region.start_v)
        if any(variant.onset_v is None for variant in variants):
            unresolved.append("preprocessing_variant_loses_boundary")
    if resistance is None:
        unresolved.append("remaining_ir_uncertainty")
    if result.diagnostics.overlap is not None and result.diagnostics.overlap.severe:
        unresolved.append("peak_wall_separation")
    flags = result.qc_flags
    if spread is not None and spread > result.analysis_config.uncertainty_warning_v:
        flags += (QCFlag("UNCERTAINTY_HIGH", "Boundary shifts across plausible preprocessing choices",
                         value=spread, unit="V"),)
    analysis = ESWUncertainty(sample, variants, numeric, _range(definitions), resistance, tuple(unresolved))
    return replace(result, uncertainty_v=spread, qc_flags=flags,
                   diagnostics=replace(result.diagnostics, uncertainty=analysis))


def _data_coverage(result: ESWResult) -> float:
    segments = result.diagnostics.segments
    if not segments:
        return 0.0
    first = min(segment.normalized_potential_v[0] for segment in segments)
    last = max(segment.normalized_potential_v[-1] for segment in segments)
    if first == last:
        return 0.0
    total = 0.0
    for segment in segments:
        measured = np.isfinite(segment.filtered.smooth) & ~segment.interpolated
        supported = measured[:-1] & measured[1:]
        total += float(np.sum(np.diff(segment.normalized_potential_v)[supported]))
    return _unit_interval(total / (last - first))


def _baseline_score(result: ESWResult, threshold: float | None) -> tuple[float, str]:
    baseline = result.diagnostics.selected_baseline
    if baseline is None or not baseline.accepted or threshold is None:
        return 0.0, "No accepted quiet background"
    config = result.analysis_config
    sample_support = _unit_interval(baseline.n_measured / config.baseline_minimum_points)
    residual = (baseline.structured_deviation or 0.0) / threshold
    evidence = result.diagnostics.uncertainty
    region = result.diagnostics.reverse_sustained_region
    if evidence is not None and region is not None:
        alternatives = [item for item in evidence.variants if item.method == "baseline"]
        changes = [
            1.0 if item.onset_v is None else abs(item.onset_v - region.start_v) / config.method_disagreement_v
            for item in alternatives
        ]
        residual = max(residual, float(np.median(changes)) if changes else 0.0)
    return sample_support * (1.0 - _unit_interval(residual)), "Measured quiet support and stability of accepted backgrounds"


def _auxiliary_support(result: ESWResult, potential: float) -> float:
    tolerance = result.analysis_config.method_disagreement_v
    supports = (
        0.0 if value is None else 1.0 - _unit_interval(abs(value - potential) / tolerance)
        for value in (result.tangent_onset_v, result.derivative_onset_v)
    )
    return sum(supports) / 2


def _boundary_components(
    result: ESWResult, coverage: float, baseline: tuple[float, str], threshold: float | None,
) -> tuple[QualityComponent, ...]:
    cfg = result.analysis_config
    region = result.diagnostics.reverse_sustained_region
    noise = result.noise_sigma_ma_cm2 if result.threshold_used_ma_cm2 is not None else result.noise_sigma_ma
    snr = 0.0 if threshold is None or noise is None else (
        1.0 if noise <= 0 else _unit_interval(threshold / noise / cfg.quality_signal_to_noise_target)
    )
    sustained = consistency = auxiliary = 0.0
    explanation = "No independent forward and reverse sustained candidates"
    if region is not None:
        sustained = 0.6 * region.above_threshold_fraction + 0.4 * _unit_interval(region.width_v / cfg.preferred_tail_width_v)
        forward = result.diagnostics.forward_sustained_onset_v
        if forward is None:
            consistency = cfg.quality_partial_support_score
        elif any(flag.code == "FORWARD_SPLIT_BY_TOLERATED_GAP" for flag in result.qc_flags):
            consistency = 1.0
            explanation = "Forward restart matches a quantified reverse-gap exit"
        else:
            consistency = 1.0 - _unit_interval(abs(forward - region.start_v) / cfg.method_disagreement_v)
            explanation = "Agreement of independently located threshold crossings"
        auxiliary = _auxiliary_support(result, region.start_v)
    overlap = result.diagnostics.overlap
    separation = 0.0 if region is None else 1.0 - (overlap.risk if overlap is not None else 0.0)
    items = (
        ("data_and_snr", coverage * snr, "Observed potential coverage and effective threshold relative to raw MAD"),
        ("baseline", *baseline),
        ("sustained", sustained, "Potential fraction above threshold and observation width"),
        ("forward_reverse", consistency, explanation),
        ("peak_wall_separation", separation, "Boundary stability after testing suspected peak and shoulder contributions"),
        ("auxiliary_methods", auxiliary, "Usable tangent and derivative estimates within the method tolerance"),
        ("exponential_growth", result.exponential_growth_score or 0.0, "Positive log-current growth over a fitted interval"),
    )
    return tuple(QualityComponent(name, weight, _unit_interval(score), reason)
                 for (name, score, reason), weight in zip(items, cfg.boundary_score_weights))


def _censor_components(result: ESWResult, coverage: float, baseline: tuple[float, str]) -> tuple[QualityComponent, ...]:
    cfg = result.analysis_config
    if result.reaction_events:
        terminal = _unit_interval(result.reaction_events[-1].quiet_recovery_v / cfg.peak_recovery_observation_v)
    else:
        terminal = _unit_interval(sum(abs(segment.potential_v[-1] - segment.potential_v[0])
                                      for segment in result.diagnostics.segments) / cfg.preferred_tail_width_v)
    threshold_results = {item.effective_threshold: item.status for item in result.diagnostics.sensitivity}
    if threshold_results:
        agreement = sum(status is ESWStatus.CENSORED for status in threshold_results.values()) / len(threshold_results)
    else:
        agreement = cfg.quality_partial_support_score
    variants = result.diagnostics.uncertainty.variants if result.diagnostics.uncertainty else ()
    if variants:
        agreement = min(agreement, sum(item.status is ESWStatus.CENSORED for item in variants) / len(variants))
    items = (
        ("coverage", coverage, "Full-scan measured coverage"),
        ("baseline", *baseline),
        ("quiet_tail", terminal, "Quiet recovery after the last event or observed quiet sweep width"),
        ("sensitivity_agreement", agreement, "Censoring agrees across available threshold and preprocessing variants"),
    )
    return tuple(QualityComponent(name, weight, _unit_interval(score), reason)
                 for (name, score, reason), weight in zip(items, cfg.censor_score_weights))


def grade_result(result: ESWResult) -> ESWResult:
    cfg = result.analysis_config
    flags = result.qc_flags
    if result.diagnostics.prepared.trace.metadata.reference_electrode is None and not any(
        flag.code == "REFERENCE_ELECTRODE_UNDECLARED" for flag in flags
    ):
        flags += (QCFlag("REFERENCE_ELECTRODE_UNDECLARED", "Exported potential reference is missing"),)
    threshold = result.threshold_used_ma_cm2 or result.threshold_used_ma
    baseline = _baseline_score(result, threshold)
    coverage = _data_coverage(result)
    censored = result.status is ESWStatus.CENSORED
    components = (_censor_components(result, coverage, baseline) if censored
                  else _boundary_components(result, coverage, baseline, threshold))
    raw_score = _unit_interval(sum(item.weight * item.score for item in components))
    severe = tuple(dict.fromkeys(flag.code for flag in flags if flag.severity is Severity.ERROR))
    needs_review = {
        "BASELINE_UNRELIABLE", "HIGH_IR_DROP", "IR_COMPENSATION_UNKNOWN", "IR_RESISTANCE_MISSING",
        "IR_FRACTION_MISSING", "IR_TOTAL_CURRENT_UNAVAILABLE", "IR_COMPENSATION_AMOUNT_DISAGREEMENT",
        "REFERENCE_ELECTRODE_UNDECLARED", "CURRENT_CHANNEL_DISAGREEMENT", "UNCERTAINTY_HIGH", "CYCLE_BOUNDARY_SHIFT",
        "PEAK_WALL_SHOULDER", "UNSUPPORTED_THRESHOLD_EXCURSION",
    }
    review_reasons = tuple(dict.fromkeys(flag.code for flag in flags if flag.code in needs_review))
    if result.status not in (ESWStatus.CENSORED, ESWStatus.BOUNDARY_OBSERVED):
        review_reasons += (result.status.value,)
    cap = cfg.quality_severe_cap if severe else cfg.quality_review_cap if review_reasons else 1.0
    score = min(raw_score, cap)
    grade = QualityGrade.PASS if score >= cfg.pass_score else QualityGrade.REVIEW if score >= cfg.review_score else QualityGrade.FAIL
    breakdown = ESWScoreBreakdown("censoring" if censored else "boundary", components, raw_score, cap,
                                  tuple(dict.fromkeys((*severe, *review_reasons))), grade)
    withholding = grade is QualityGrade.FAIL and result.onset_potential_v is not None
    if withholding:
        flags += (QCFlag("LOW_BOUNDARY_QUALITY", "The sustained boundary does not meet the quality floor"),)
    return replace(
        result, quality_grade=grade, confidence_score=score, score_breakdown=breakdown, qc_flags=flags,
        onset_potential_v=None if withholding else result.onset_potential_v,
        sustained_reaction_region=None if withholding else result.sustained_reaction_region,
        status=ESWStatus.REVIEW if withholding else result.status,
    )

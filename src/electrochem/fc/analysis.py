"""Basic Fc workflow with separate attribution and reference-quality gates."""

from __future__ import annotations

import logging
from dataclasses import replace
from math import isclose

from electrochem.core import CVInput, IRStatus, QCFlag, Severity

from .blank import check_difference_artifacts, compare_blank, differences
from .concentration import build_profiles, merge_concentration_peaks
from .config import FcConfig
from .cycles import PreparedCV, prepare_cv, primary_trace, window_curves
from .experiments import match_peak, prepare_experiments, same_level
from .models import (
    BlankComparison, CrossExperimentDiagnostics, EvidenceCoverage, EvidenceState, FcDiagnostics, FcResult, FcStatus,
    FcUncertainty, PeakPairCandidate,
)
from .pairs import PairContext, make_pairs, stability_evidence
from .peaks import detect_candidates, exported_axis_candidates, merge_spike_candidates, peaks_for_curve
from .reference import lithium_reference_midpoint
from .swv import prepare_swv

logger = logging.getLogger(__name__)


def _neighboring_peaks(cv: PreparedCV, trace_id: str, config: FcConfig):
    if cv.selected is None:
        return {}
    results = {}
    for window in cv.windows:
        if (not window.complete or abs(window.cycle_index - cv.selected.cycle_index) != 1
                or cv.selected.first.acquisition_run != window.first.acquisition_run
                or cv.selected.first.direction is not window.first.direction):
            continue
        curves, flags = window_curves(cv.prepared, window, "spiked", trace_id, config)
        if not any(flag.severity is Severity.ERROR for flag in (*flags, *window.first.qc_flags, *window.second.qc_flags)):
            results[window.cycle_index] = detect_candidates(curves, config)
    return results


def _filter_variation(candidate: PeakPairCandidate, diagnostics: FcDiagnostics, config: FcConfig) -> float | None:
    curves = {item.curve_id: item for item in diagnostics.spiked_curves}
    curves.update({item.curve.curve_id: item.curve for item in diagnostics.differential_curves})
    selected = (candidate.anodic, candidate.cathodic)
    if any(peak.curve_id not in curves for peak in selected):
        return None
    variations = []
    for factor in config.uncertainty_filter_factors:
        if factor == 1:
            continue
        options = replace(config.common.signal, sg_window_v=config.common.signal.sg_window_v * factor)
        variant = replace(config, common=replace(config.common, signal=options))
        matches = [match_peak(peak, peaks_for_curve(curves[peak.curve_id], variant), variant, config.peak_match_tolerance_v,
                              corrected_only=False) for peak in selected]
        if all(match is not None for match in matches):
            midpoint = (matches[0].potential_v + matches[1].potential_v) / 2
            variations.append(abs(midpoint - candidate.e_mid_candidate_v))
    return max(variations, default=None)


def _shared_ru(candidate: PeakPairCandidate, context: PairContext) -> float | None:
    metadata = context.spike.trace.metadata
    resistance_uncertainty = metadata.r_u_uncertainty_ohm
    currents = (candidate.anodic.measured_current_ma, candidate.cathodic.measured_current_ma)
    if (resistance_uncertainty is None or candidate.e_mid_corr_v is None or any(item is None for item in currents)
            or metadata.ir_compensation_status is IRStatus.FULL and metadata.instrument_compensation_ohm is None):
        return None
    scale = 1.0
    if metadata.ir_compensation_status is IRStatus.PARTIAL and metadata.instrument_compensation_ohm is None:
        scale = 1 - metadata.ir_compensation_fraction
    # The same R_u term perturbs both measurements. Its signed contributions
    # are propagated together, with the underlying peak rows held fixed.
    return abs(sum(currents) / 2000) * resistance_uncertainty * scale


def _uncertainty(candidate: PeakPairCandidate, context: PairContext, diagnostics: FcDiagnostics) -> FcUncertainty:
    peaks = (candidate.anodic, candidate.cathodic)
    local = [value for peak in peaks for value in (
        peak.peak_window_sensitivity_v, None if peak.peak_fit is None else peak.peak_fit.numerical_standard_error_v,
    ) if value is not None]
    model = [peak.baseline.peak_position_sensitivity_v for peak in peaks if peak.baseline.peak_position_sensitivity_v is not None]
    resolution = [peak.peak_fit.resolution_v for peak in peaks if peak.peak_fit is not None and peak.peak_fit.resolution_v is not None]
    cross = candidate.cross_validation
    filter_variation = _filter_variation(candidate, diagnostics, context.config)
    ru = _shared_ru(candidate, context)
    replicate_span = cross.independent_repeats.midpoint_span_v
    model_errors = [branch.fixed_potential_fit.rmse for branch in (cross.concentration.anodic, cross.concentration.cathodic)
                    if branch is not None and branch.fixed_potential_fit is not None]
    unresolved = ["anodic_cathodic_error_covariance"]
    if replicate_span is None:
        unresolved.append("experimental_repeatability")
    if ru is None:
        unresolved.append("ru_uncertainty_propagation")
    if filter_variation is None:
        unresolved.append("filter_window_variation")
    if not model:
        unresolved.append("baseline_model_variation")
    if context.spike.reference_drift_bound_v is None:
        unresolved.append("independent_reference_drift")
    return FcUncertainty(
        max(local, default=None), max(model, default=None), max(resolution, default=None),
        candidate.cycle_evidence.midpoint_span_v, context.spike.reference_drift_bound_v, tuple(unresolved),
        filter_variation, replicate_span, cross.scan_rate.midpoint_span_v, ru, max(model_errors, default=None),
    )


def _is_ambiguous(pairs: tuple[PeakPairCandidate, ...], config: FcConfig) -> bool:
    if len(pairs) < 2:
        return False
    leading = pairs[0]
    for contender in pairs[1:]:
        if leading.identity_score is None or contender.identity_score is None:
            continue
        if any(flag.severity is Severity.ERROR for flag in contender.qc_flags):
            continue
        lead_concentration = leading.cross_validation.concentration.state
        competing_concentration = contender.cross_validation.concentration.state
        if (lead_concentration is EvidenceState.SUPPORTED and competing_concentration is EvidenceState.CONTRADICTED
                and contender.blank_evidence.state is not EvidenceState.SUPPORTED):
            continue
        if (leading.blank_evidence.state is EvidenceState.SUPPORTED
                and contender.blank_evidence.state is EvidenceState.UNUSABLE
                and contender.reference_quality_score is not None
                and contender.reference_quality_score >= config.reference_quality_pass_score):
            return True
        gap = leading.identity_score - contender.identity_score
        if gap >= config.peak_pair_ambiguity_margin:
            continue
        # A structurally compatible but blank-contradicted pairing is resolved
        # against an independently supported pair. Missing blank coverage can
        # leave ambiguity, rather than manufacturing a negative experiment.
        if (leading.blank_evidence.state is EvidenceState.SUPPORTED
                and contender.blank_evidence.state is EvidenceState.CONTRADICTED):
            continue
        if (leading.blank_evidence.state is EvidenceState.SUPPORTED
                and contender.blank_evidence.state is not EvidenceState.SUPPORTED
                and contender.blank_evidence.anodic_match_id is None
                and contender.blank_evidence.cathodic_match_id is None
                and min(abs(leading.anodic.potential_v - contender.anodic.potential_v),
                        abs(leading.cathodic.potential_v - contender.cathodic.potential_v))
                > config.peak_match_tolerance_v):
            continue
        return True
    return False


def _identity_gates(candidate: PeakPairCandidate, config: FcConfig) -> tuple[str, ...]:
    reasons = list(candidate.scores.identity.gate_reasons)
    identity = candidate.identity_score
    if identity is None or identity < config.identity_pass_score:
        reasons.append("Identity score is below the configured pass threshold")
    minimum = config.minimum_concentration_coverage if candidate.evidence_level >= 2 else config.minimum_identity_coverage
    if candidate.scores.identity.coverage < minimum and not isclose(candidate.scores.identity.coverage, minimum, abs_tol=1e-12):
        reasons.append("Measured identity coverage is insufficient")
    return tuple(reasons)


def _reference_gates(
    candidate: PeakPairCandidate, context: PairContext, flags: tuple[QCFlag, ...],
) -> tuple[str, ...]:
    cfg = context.config
    reasons = list(candidate.scores.reference_quality.gate_reasons)
    quality = candidate.reference_quality_score
    if quality is None or quality < cfg.reference_quality_pass_score:
        reasons.append("Reference quality score is below the configured pass threshold")
    coverage = candidate.scores.reference_quality.coverage
    if (coverage < cfg.minimum_reference_quality_coverage
            and not isclose(coverage, cfg.minimum_reference_quality_coverage, abs_tol=1e-12)):
        reasons.append("Measured reference-quality coverage is insufficient")
    if not context.prepared.selection.complete:
        reasons.append("The selected cycle is incomplete")
    delta = candidate.delta_ep_corr_v
    scale = context.temperature_k / cfg.default_temperature_k
    if delta is None or not cfg.delta_ep_warning_low_v * scale <= delta <= cfg.delta_ep_warning_high_v * scale:
        reasons.append("Reliable corrected peak separation is outside the reference range")
    ratio = candidate.ipc_ipa_ratio
    if ratio is None or not cfg.instability_ratio_threshold <= ratio <= cfg.maximum_reference_current_ratio:
        reasons.append("Corrected peak-current symmetry is outside the reference range")
    if context.spike.trace.metadata.reference_electrode is None:
        reasons.append("The sampled potential reference is unknown")
    if any(peak.peak_fit is None or peak.peak_fit.potential_v is None or peak.snr is None or peak.snr < cfg.minimum_peak_snr
           for peak in (candidate.anodic, candidate.cathodic)):
        reasons.append("Continuous peak refinement or minimum signal support is missing")
    blocked = {
        "BASELINE_FIT_FAILED", "BASELINE_MODEL_SENSITIVE", "PEAK_FIT_WINDOW_SENSITIVE", "PEAK_OVERLAP",
        "FC_INTERPOLATED_PEAK_SAMPLE", "HIGH_IR_DROP", "FC_MIDPOINT_IR_SENSITIVE", "FC_NONPOSITIVE_PEAK_SEPARATION",
        "OVERCOMPENSATION_POSSIBLE", "REFERENCE_DRIFT", "DIFFERENTIAL_ARTIFACT", "FC_MATRIX_INTERACTION_POSSIBLE",
        "FC_SURFACE_CONTROL_POSSIBLE", "FC_SCAN_RATE_MIDPOINT_DRIFT", "FC_REPLICATE_DISAGREEMENT",
    }
    reasons.extend(flag.code for flag in flags if flag.severity is Severity.ERROR or flag.code in blocked)
    return tuple(dict.fromkeys(reasons))


def _pack_candidate(
    result: FcResult, candidate: PeakPairCandidate, context: PairContext, *,
    released: bool,
) -> FcResult:
    uncertainty = _uncertainty(candidate, context, result.diagnostics)
    numeric = [part for part in (uncertainty.numerical_peak_window_v, uncertainty.baseline_model_sensitivity_v,
                                uncertainty.filter_midpoint_sensitivity_v)
               if part is not None]
    numeric_range = max(numeric, default=None)
    diagnostics = replace(result.diagnostics, uncertainty=uncertainty)
    if numeric_range is not None and numeric_range > context.config.numerical_uncertainty_warning_v:
        flag = QCFlag("UNCERTAINTY_HIGH", "Measured fit and preprocessing changes move the midpoint beyond tolerance",
                      value=numeric_range, unit="V")
        result = replace(result, qc_flags=(*result.qc_flags, flag), status=FcStatus.FC_QUALITY_LOW if released else result.status)
        diagnostics = replace(diagnostics, gate_reasons=(*diagnostics.gate_reasons, flag.code))
        released = False
    rmses = [peak.peak_fit.rmse for peak in (candidate.anodic, candidate.cathodic)
             if peak.peak_fit is not None and peak.peak_fit.rmse is not None]
    cross = candidate.cross_validation
    _, stable = stability_evidence(candidate.cycle_evidence, context, cross)
    scores = candidate.scores
    confidence = None if candidate.identity_score is None or candidate.reference_quality_score is None else min(
        candidate.identity_score, candidate.reference_quality_score,
    )
    branches = tuple(branch for branch in (cross.scan_rate.anodic, cross.scan_rate.cathodic) if branch is not None)
    r2 = [branch.diffusion.r_squared for branch in branches if branch.diffusion is not None and branch.diffusion.r_squared is not None]
    exponents = [branch.exponent for branch in branches if branch.exponent is not None]
    result = replace(
        result, e_pa_raw_v=candidate.anodic.potential_raw_v, e_pc_raw_v=candidate.cathodic.potential_raw_v,
        e_pa_corr_v=candidate.anodic.potential_corr_v, e_pc_corr_v=candidate.cathodic.potential_corr_v,
        e_half_raw_v=candidate.e_mid_raw_v, e_half_corr_v=candidate.e_mid_corr_v,
        e_half_v=candidate.e_mid_corr_v if released else None, e_mid_candidate_v=candidate.e_mid_candidate_v,
        delta_ep_raw_v=candidate.delta_ep_raw_v, delta_ep_corr_v=candidate.delta_ep_corr_v, delta_e_ir_v=candidate.delta_e_ir_v,
        i_pa_ma=candidate.anodic.corrected_current_ma, i_pc_ma=candidate.cathodic.corrected_current_ma,
        ipc_ipa_ratio=candidate.ipc_ipa_ratio, peak_half_width_v=(candidate.anodic.half_peak_width_v, candidate.cathodic.half_peak_width_v),
        identity_score=candidate.identity_score, reference_quality_score=candidate.reference_quality_score,
        confidence_score=confidence, score_breakdown=scores, uncertainty_v=numeric_range,
        peak_fit_rmse=max(rmses, default=None), potential_resolution_v=uncertainty.sampling_resolution_v,
        evidence_coverage=EvidenceCoverage(scores.identity.coverage, scores.reference_quality.coverage,
                                           candidate.blank_evidence.state is EvidenceState.SUPPORTED,
                                           (context.spike.reference_drift_bound_v is not None
                                            or context.blank.reference_alignment is not None), stable,
                                           cross.concentration.state is EvidenceState.SUPPORTED,
                                           cross.scan_rate.state is EvidenceState.SUPPORTED,
                                           cross.independent_repeats.state is EvidenceState.SUPPORTED,
                                           cross.swv.state is EvidenceState.SUPPORTED),
        evidence_level=max(result.evidence_level, candidate.evidence_level),
        concentration_fit_results=None if cross.concentration.state is EvidenceState.NOT_PROVIDED else cross.concentration,
        scan_rate_fit_results=None if cross.scan_rate.state is EvidenceState.NOT_PROVIDED else cross.scan_rate,
        swv_comparison=None if cross.swv.state is EvidenceState.NOT_PROVIDED else cross.swv,
        randles_sevcik_r2=min(r2) if len(r2) == 2 else None,
        scan_rate_exponent=sum(exponents) / len(exponents) if len(exponents) == 2 else None,
        diagnostics=diagnostics,
    )
    lithium, uncertainty_li = lithium_reference_midpoint(result)
    if released and lithium is None:
        result = replace(result, qc_flags=(*result.qc_flags, QCFlag(
            "FC_LI_CALIBRATION_UNAVAILABLE", "Same-reference Fc midpoint is qualified; Li conversion requires a matching calibration",
            Severity.INFO,
        )))
    return replace(result, e_li_vs_fc_v=lithium, li_referenced_calibration_uncertainty_v=uncertainty_li)


def analyze_fc_peaks(cv_input: CVInput, config: FcConfig | None = None) -> FcResult:
    """Find Fc-like pairs and require both attribution and reference evidence."""
    config = FcConfig() if config is None else config
    spike, startup = primary_trace(cv_input, config)
    if spike is None:
        diagnostics = FcDiagnostics(
            None, None, None, None, (), (), (), (), (), (), BlankComparison(False, False, (), (), None, None, ()),
            tuple(flag.message for flag in startup), None, cv_input.reference_calibration, None, False, None,
        )
        return FcResult(sample_id=cv_input.sample_id, formulation_id=cv_input.formulation_id, status=FcStatus.INVALID_DATA,
                        qc_flags=startup, diagnostics=diagnostics, analysis_config=config, evidence_level=0)

    primary = prepare_cv(spike, config, "spiked", desired_cycle=config.cycle_index)
    blank_data = None
    if cv_input.blank_cv is not None:
        blank_data = prepare_cv(cv_input.blank_cv, config, "blank", desired_cycle=primary.selection.cycle_index,
                                fallback=True)
    comparison = compare_blank(cv_input, spike, primary, blank_data, config)
    aligned, comparison = differences(primary, blank_data, comparison, config)
    native = detect_candidates(primary.curves, config)
    raw_peaks = exported_axis_candidates(primary.curves, native, config)
    blank_curves = () if blank_data is None else blank_data.curves
    blank = detect_candidates(blank_curves, config)
    comparison = check_difference_artifacts(aligned, blank, comparison, config)
    differential = detect_candidates(tuple(item.curve for item in aligned), config)
    offset = comparison.reference_alignment
    candidates = merge_spike_candidates(
        native, differential, blank, eligible=comparison.eligible,
        blank_offset=0.0 if offset is None else offset.offset_blank_to_sample_v, config=config,
    )
    experiments = prepare_experiments(
        cv_input, spike, primary, native, blank_data, comparison.eligible,
        0.0 if offset is None else offset.offset_blank_to_sample_v, config,
    )
    concentration_supplied = bool(cv_input.concentration_series) or any(
        item is not spike and item.fc_concentration_mm is not None
        and not same_level(item.fc_concentration_mm, spike.fc_concentration_mm, config.level_match_relative_tolerance)
        for item in cv_input.traces
    )
    groups, profiles, assisted = build_profiles(experiments, config) if concentration_supplied else ((), (), ())
    candidates = merge_concentration_peaks(candidates, assisted, config)
    swv = prepare_swv(cv_input, spike, config)
    neighbors = _neighboring_peaks(primary, spike.trace_id, config)
    original_temp = spike.trace.metadata.temperature_k
    temperature = config.default_temperature_k if original_temp is None else original_temp
    context = PairContext(
        cv_input, spike, primary, comparison, blank, differential, aligned, neighbors, temperature, config,
        experiments, groups, profiles, concentration_supplied, swv,
    )
    pairs = make_pairs(candidates, context)
    flags = list(dict.fromkeys((*startup, *primary.qc_flags, *comparison.qc_flags)))
    if original_temp is None:
        flags.append(QCFlag("FC_TEMPERATURE_ASSUMED", "Temperature-dependent fingerprints use the configured fallback", Severity.INFO,
                            value=temperature, unit="K"))
    status = FcStatus.INVALID_DATA
    gates = ()
    best = pairs[0] if pairs else None
    if primary.curves and primary.selection.cycle_index is not None:
        status = FcStatus.NO_FC_FOUND
        if best is None:
            flags.append(QCFlag("NO_FC_FOUND", "No temporally and electrochemically compatible peak pair was found"))
            if concentration_supplied and not profiles:
                flags.append(QCFlag("INSUFFICIENT_CONCENTRATION_EVIDENCE", "Comparable dose coverage could not be established"))
        else:
            flags.extend(best.qc_flags)
            identity = _identity_gates(best, config)
            reference = _reference_gates(best, context, tuple(flags))
            if _is_ambiguous(pairs, config):
                status = FcStatus.MULTI_PEAK_AMBIGUOUS
                gates = (*identity, *reference, "Multiple independently plausible peak pairs remain")
                flags.append(QCFlag("MULTI_PEAK_AMBIGUOUS", "Distinct peak pairs cannot be separated within the identity-score margin"))
            elif identity:
                gates = (*identity, *reference)
                if all(
                    candidate.cross_validation.concentration.state is EvidenceState.CONTRADICTED
                    or comparison.eligible and candidate.blank_evidence.state is EvidenceState.CONTRADICTED
                    and candidate.cross_validation.concentration.state is not EvidenceState.SUPPORTED
                    for candidate in pairs
                ) and not any(flag.code == "FC_MATRIX_INTERACTION_POSSIBLE" for flag in flags):
                    status = FcStatus.NO_FC_FOUND
                    flags.append(QCFlag("NO_FC_FOUND", "Measured addition evidence shows no qualified two-sided Fc response"))
                else:
                    status = FcStatus.IDENTITY_UNCERTAIN
                    flags.append(QCFlag("IDENTITY_UNCERTAIN", "Candidate pair is retained without qualified chemical attribution"))
            elif reference:
                status, gates = FcStatus.FC_QUALITY_LOW, reference
                flags.append(QCFlag("FC_QUALITY_LOW", "Peak pair may be attributable to Fc, but does not meet reference requirements"))
            else:
                status = FcStatus.PASS
    diagnostics = FcDiagnostics(
        primary.prepared, None if blank_data is None else blank_data.prepared, primary.selection,
        None if blank_data is None else blank_data.selection, primary.curves, blank_curves, aligned,
        native, blank, differential, comparison, tuple(dict.fromkeys(gates)),
        spike.trace.metadata.reference_electrode, cv_input.reference_calibration, temperature, original_temp is None, None,
        raw_axis_peaks=raw_peaks,
        cross_experiment=CrossExperimentDiagnostics(tuple(item.admission for item in experiments), profiles, assisted, swv),
    )
    result = FcResult(
        sample_id=cv_input.sample_id, formulation_id=cv_input.formulation_id, status=status,
        qc_flags=tuple(dict.fromkeys(flags)), diagnostics=diagnostics, analysis_config=config,
        evidence_level=int(comparison.eligible), top_candidates=pairs[:3], all_candidates=pairs,
    )
    logger.debug("Fc %s: %s with %d candidate pairs", cv_input.sample_id, status.value, len(pairs))
    return result if best is None else _pack_candidate(result, best, context, released=status is FcStatus.PASS)

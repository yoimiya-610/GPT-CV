"""Basic Fc workflow with separate attribution and reference-quality gates."""

from __future__ import annotations

import logging
from dataclasses import replace
from math import isclose

from electrochem.core import CVInput, QCFlag, Severity

from .blank import check_difference_artifacts, compare_blank, differences
from .config import FcConfig
from .cycles import PreparedCV, prepare_cv, primary_trace, window_curves
from .models import (
    BlankComparison, EvidenceCoverage, EvidenceState, FcDiagnostics, FcResult, FcStatus, FcUncertainty, PeakPairCandidate,
)
from .pairs import PairContext, make_pairs, stability_evidence
from .peaks import detect_candidates, exported_axis_candidates, merge_spike_candidates

logger = logging.getLogger(__name__)


def _neighboring_peaks(cv: PreparedCV, trace_id: str, config: FcConfig):
    if cv.selected is None:
        return {}
    results = {}
    for window in cv.windows:
        if (not window.complete or abs(window.cycle_index - cv.selected.cycle_index) != 1
                or cv.selected.anodic.acquisition_run != window.anodic.acquisition_run):
            continue
        curves, flags = window_curves(cv.prepared, window, "spiked", trace_id, config)
        if not any(flag.severity is Severity.ERROR for flag in (*flags, *window.anodic.qc_flags, *window.cathodic.qc_flags)):
            results[window.cycle_index] = detect_candidates(curves, config)
    return results


def _uncertainty(candidate: PeakPairCandidate, context: PairContext) -> FcUncertainty:
    peaks = (candidate.anodic, candidate.cathodic)
    local = [value for peak in peaks for value in (
        peak.peak_window_sensitivity_v, None if peak.peak_fit is None else peak.peak_fit.numerical_standard_error_v,
    ) if value is not None]
    model = [peak.baseline.peak_position_sensitivity_v for peak in peaks if peak.baseline.peak_position_sensitivity_v is not None]
    resolution = [peak.peak_fit.resolution_v for peak in peaks if peak.peak_fit is not None and peak.peak_fit.resolution_v is not None]
    unresolved = ["experimental_repeatability", "anodic_cathodic_error_covariance", "ru_uncertainty_propagation"]
    if not model:
        unresolved.append("baseline_model_variation")
    if context.spike.reference_drift_bound_v is None:
        unresolved.append("independent_reference_drift")
    return FcUncertainty(
        max(local, default=None), max(model, default=None), max(resolution, default=None),
        candidate.cycle_evidence.midpoint_span_v, context.spike.reference_drift_bound_v, tuple(unresolved),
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
    if (candidate.scores.identity.coverage < config.minimum_identity_coverage
            and not isclose(candidate.scores.identity.coverage, config.minimum_identity_coverage, abs_tol=1e-12)):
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
    }
    reasons.extend(flag.code for flag in flags if flag.severity is Severity.ERROR or flag.code in blocked)
    return tuple(dict.fromkeys(reasons))


def _pack_candidate(
    result: FcResult, candidate: PeakPairCandidate, context: PairContext, *,
    released: bool,
) -> FcResult:
    uncertainty = _uncertainty(candidate, context)
    numeric = [part for part in (uncertainty.numerical_peak_window_v, uncertainty.baseline_model_sensitivity_v)
               if part is not None]
    rmses = [peak.peak_fit.rmse for peak in (candidate.anodic, candidate.cathodic)
             if peak.peak_fit is not None and peak.peak_fit.rmse is not None]
    _, stable = stability_evidence(candidate.cycle_evidence, context)
    scores = candidate.scores
    confidence = None if candidate.identity_score is None or candidate.reference_quality_score is None else min(
        candidate.identity_score, candidate.reference_quality_score,
    )
    return replace(
        result, e_pa_raw_v=candidate.anodic.potential_raw_v, e_pc_raw_v=candidate.cathodic.potential_raw_v,
        e_pa_corr_v=candidate.anodic.potential_corr_v, e_pc_corr_v=candidate.cathodic.potential_corr_v,
        e_half_raw_v=candidate.e_mid_raw_v, e_half_corr_v=candidate.e_mid_corr_v,
        e_half_v=candidate.e_mid_corr_v if released else None, e_mid_candidate_v=candidate.e_mid_candidate_v,
        delta_ep_raw_v=candidate.delta_ep_raw_v, delta_ep_corr_v=candidate.delta_ep_corr_v, delta_e_ir_v=candidate.delta_e_ir_v,
        i_pa_ma=candidate.anodic.corrected_current_ma, i_pc_ma=candidate.cathodic.corrected_current_ma,
        ipc_ipa_ratio=candidate.ipc_ipa_ratio, peak_half_width_v=(candidate.anodic.half_peak_width_v, candidate.cathodic.half_peak_width_v),
        identity_score=candidate.identity_score, reference_quality_score=candidate.reference_quality_score,
        confidence_score=confidence, score_breakdown=scores, uncertainty_v=max(numeric, default=None),
        peak_fit_rmse=max(rmses, default=None), potential_resolution_v=uncertainty.sampling_resolution_v,
        evidence_coverage=EvidenceCoverage(scores.identity.coverage, scores.reference_quality.coverage,
                                           candidate.blank_evidence.state is EvidenceState.SUPPORTED,
                                           (context.spike.reference_drift_bound_v is not None
                                            or context.blank.reference_alignment is not None), stable),
        diagnostics=replace(result.diagnostics, uncertainty=uncertainty),
    )


def analyze_fc_peaks(cv_input: CVInput, config: FcConfig | None = None) -> FcResult:
    """Find Fc-like pairs, releasing a midpoint only after the basic Level 1 gates."""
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
    neighbors = _neighboring_peaks(primary, spike.trace_id, config)
    original_temp = spike.trace.metadata.temperature_k
    temperature = config.default_temperature_k if original_temp is None else original_temp
    context = PairContext(cv_input, spike, primary, comparison, blank, differential, aligned, neighbors, temperature, config)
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
                if (comparison.eligible
                        and all(candidate.blank_evidence.state is EvidenceState.CONTRADICTED for candidate in pairs)):
                    status = FcStatus.NO_FC_FOUND
                    flags.append(QCFlag("NO_FC_FOUND", "Eligible blank comparison shows no two-sided Fc addition response"))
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
    )
    result = FcResult(
        sample_id=cv_input.sample_id, formulation_id=cv_input.formulation_id, status=status,
        qc_flags=tuple(dict.fromkeys(flags)), diagnostics=diagnostics, analysis_config=config,
        evidence_level=int(comparison.eligible), top_candidates=pairs[:3], all_candidates=pairs,
    )
    logger.debug("Fc %s: %s with %d candidate pairs", cv_input.sample_id, status.value, len(pairs))
    return result if best is None else _pack_candidate(result, best, context, released=status is FcStatus.PASS)
